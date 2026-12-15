"""Seleção automática de θ por busca na grade.

Para cada realce parametrizável e cada θ da grade, no conjunto seleção-treino:
  vetores → z-score ajustado no próprio seleção-treino → S, R, ρ → F(θ).
Para validar o critério, calcula-se também P@10 das imagens de seleção-validação
contra seleção-treino (busca sequencial exata). θ* = argmax F.
O conjunto de teste nunca é usado aqui.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import criteria as cr
from .enhance import PARAMETRIC, build_enhancers, theta_key, theta_label
from .features import fit_scaler
from .pipeline import Workspace

ProgressFn = Callable[[float, str], None]


@dataclass
class SelectionResult:
    extractor: str
    grid: pd.DataFrame
    chosen: dict[str, dict] = field(default_factory=dict)
    rho0: float = float("nan")
    criterion: dict = field(default_factory=dict)

    def theta(self, method: str) -> dict:
        return dict(self.chosen[method]["theta"])

    def set_manual(self, method: str, params: dict) -> None:
        """Substitui θ* por uma escolha manual (registrada como origem 'manual')."""
        key = theta_key(params)
        rows = self.grid[(self.grid["realce"] == method) & (self.grid["theta"] == key)]
        info = dict(self.chosen.get(method, {}))
        info.update({"theta": dict(params), "origem": "manual"})
        if len(rows):
            r = rows.iloc[0]
            info.update({k: float(r[k]) for k in ("F", "S", "R", "rho", "P10_val")})
        self.chosen[method] = info
        self.grid.loc[self.grid["realce"] == method, "escolhido"] = self.grid["theta"] == key


def _evaluate(V_tr, y_tr, V_va, y_va, metric, n_pairs, seed):
    S = cr.silhouette(V_tr, y_tr, metric, seed=seed)
    R, R_cls = cr.intra_inter_ratio(V_tr, y_tr, metric)
    rho = cr.intrinsic_dim(V_tr, metric, n_pairs, seed)
    p10 = cr.precision_at_k_bruteforce(V_va, y_va, V_tr, y_tr, 10, metric)
    return S, R, R_cls, rho, p10


def run_selection(ws: Workspace, extractors: list[str], enhancers: tuple[str, ...] = PARAMETRIC,
                  criterion: str | None = None, lam: float | None = None, metric: str | None = None,
                  grids: dict[str, list[dict]] | None = None, include_reference: bool = True,
                  progress: ProgressFn | None = None) -> dict[str, SelectionResult]:
    """Roda a busca na grade e devolve um ``SelectionResult`` por extrator."""
    cfg = ws.config
    ccfg = cfg.get("criterio", {})
    criterion = criterion or ccfg.get("nome", "silhueta")
    lam = float(ccfg.get("lambda", 0.0) if lam is None else lam)
    metric = metric or cfg.get("distancia", "l2")
    n_pairs = int(ccfg.get("pares_amostrados_rho", 200_000))
    seed = int(ws.base_info.get("semente", 42))
    enh = build_enhancers(cfg)
    grids = grids or {m: enh[m].param_grid for m in enhancers}

    sel = ws.indices("selecao")
    is_tr = (ws.data["parte"].to_numpy()[sel] == "selecao_treino")
    y_sel = ws.labels(sel)
    y_tr, y_va = y_sel[is_tr], y_sel[~is_tr]
    labels_txt = np.array(ws.classes)

    configs: list[tuple[str, dict]] = [("nenhum", {})]
    if include_reference:
        configs.append(("he", {}))
    for m in enhancers:
        configs += [(m, dict(p)) for p in grids[m]]

    rows = {e: [] for e in extractors}
    total = len(configs)
    for c, (method, params) in enumerate(configs):
        def sub(f, msg, c=c):
            if progress:
                progress((c + f) / total, f"[{c + 1}/{total}] {msg}")

        feats = ws.features(method, params, extractors, "selecao", progress=sub)
        for e in extractors:
            X = feats[e]
            scaler = fit_scaler(X[is_tr])
            V_tr, V_va = scaler.transform(X[is_tr]), scaler.transform(X[~is_tr])
            S, R, R_cls, rho, p10 = _evaluate(V_tr, y_tr, V_va, y_va, metric, n_pairs, seed)
            rows[e].append({
                "extrator": e, "realce": method, "theta": theta_key(params),
                "theta_json": json.dumps(params, sort_keys=True), "rotulo": theta_label(method, params),
                "S": S, "R": R, "rho": rho, "P10_val": p10,
                "R_por_classe": json.dumps({labels_txt[k]: v for k, v in R_cls.items()}),
                "referencia": method not in enhancers,
            })
        sub(1.0, f"{theta_label(method, params)} avaliado")

    results = {}
    for e in extractors:
        grid = pd.DataFrame(rows[e])
        rho0 = float(grid.loc[grid["realce"] == "nenhum", "rho"].iloc[0])
        sep = [cr.separation_score(criterion, s, r) for s, r in zip(grid["S"], grid["R"])]
        grid["rho0"] = rho0
        grid["F"] = [cr.criterion_F(s, rho, rho0, lam) for s, rho in zip(sep, grid["rho"])]
        grid["escolhido"] = False
        chosen = {}
        for m in enhancers:
            g = grid[grid["realce"] == m]
            best = g["F"].idxmax()
            grid.loc[best, "escolhido"] = True
            if g["F"].nunique() > 1 and g["P10_val"].nunique() > 1:
                rho_s, p_s = sps.spearmanr(g["F"], g["P10_val"])
            else:
                rho_s, p_s = float("nan"), float("nan")
            r = grid.loc[best]
            chosen[m] = {
                "theta": json.loads(r["theta_json"]),
                "F": float(r["F"]), "S": float(r["S"]), "R": float(r["R"]),
                "rho": float(r["rho"]), "rho0": rho0, "P10_val": float(r["P10_val"]),
                "spearman_F_P10": float(rho_s), "spearman_p": float(p_s),
                "origem": "automatica",
                "grade_busca": _grid_spec(m, grids[m]),
            }
        results[e] = SelectionResult(e, grid, chosen, rho0,
                                     {"nome": criterion, "lambda": lam, "pares_amostrados_rho": n_pairs,
                                      "distancia": metric})
    if progress:
        progress(1.0, "Seleção concluída")
    return results


def _grid_spec(method: str, grid: list[dict]) -> dict:
    keys = sorted({k for p in grid for k in p})
    return {k: sorted({p[k] for p in grid if k in p}) for k in keys}


def selection_table(results: dict[str, SelectionResult]) -> pd.DataFrame:
    return pd.concat([r.grid for r in results.values()], ignore_index=True)


def thetas_json(results: dict[str, SelectionResult]) -> dict:
    return {e: {"criterio": r.criterion, "rho0": r.rho0, "realces": r.chosen} for e, r in results.items()}


def save_selection(results: dict[str, SelectionResult], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selection_table(results).to_csv(out / "selection_grid.csv", index=False)
    (out / "theta.json").write_text(json.dumps(thetas_json(results), indent=2, ensure_ascii=False),
                                    encoding="utf-8")
