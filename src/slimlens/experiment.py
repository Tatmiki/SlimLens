"""Modo experimento: todas as condições (C0..C5) × extratores, com estatística.

Saídas em ``runs/<data>/``:
  config.json, split.csv, selection_grid.csv, theta.json
  features/<cond>_<extrator>_<protocolo>.npz   vetores normalizados (índice e consultas)
  benchmark/<cond>_<extrator>[_B].csv          uma linha por consulta (k-NN)
  benchmark/range_<cond>_<extrator>[_B].csv    range queries por percentil
  benchmark/summary.csv, range_summary.csv
  benchmark/stats_*.csv                        Friedman, Wilcoxon (Holm), Spearman, H5
  figures/*.png                                P×R, P@k, boxplots de AP, custo, seleção
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import plots
from . import stats as st
from .benchmark import build_bundle, mean_curves, run_knn_benchmark, run_range_benchmark, summarize
from .dataset import save_split
from .pipeline import Condition, Workspace, standard_conditions
from .selection import SelectionResult, run_selection, save_selection

ProgressFn = Callable[[float, str], None]


def new_run_dir(root: str | Path = "runs") -> Path:
    root = Path(root)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    d = root / stamp
    i = 2
    while d.exists():
        d = root / f"{stamp}_{i}"
        i += 1
    d.mkdir(parents=True)
    return d


@dataclass
class ExperimentResult:
    run_dir: Path
    per_query: pd.DataFrame
    range_df: pd.DataFrame
    summary: pd.DataFrame
    range_summary: pd.DataFrame
    curves: dict = field(default_factory=dict)  # {(protocolo, extrator): {cond: {"pr_11", "precision_at_k", "label"}}}
    stats: dict = field(default_factory=dict)
    selection: dict | None = None


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def run_benchmarks(ws: Workspace, extractors: list[str], chosen: dict[str, dict[str, dict]],
                   protocols: tuple[str, ...] = ("A",), conditions: list[str] | None = None,
                   run_dir: Path | None = None, meta: dict | None = None, ranges: bool = True,
                   save_features: bool = True, index_kind: str = "slimtree",
                   meta_by_extractor: dict[str, dict] | None = None,
                   progress: ProgressFn | None = None) -> ExperimentResult:
    """Roda o benchmark para cada (protocolo, extrator, condição).

    ``chosen``: {extrator: {realce: {"theta": ..., "origem": ...}}} (θ* de cada realce).
    ``conditions``: subconjunto de códigos (ex.: ["C0", "C3"]); padrão = todas.
    ``meta``: colunas extras gravadas em todos os CSVs (ex.: perfil, theta_transferido);
    ``meta_by_extractor`` sobrepõe essas colunas para extratores específicos.
    """
    meta = {"perfil": "", "theta_transferido": False, **(meta or {})}
    plan: list[tuple[str, str, Condition]] = []
    for p in protocols:
        for e in extractors:
            for c in standard_conditions(ws.config, chosen.get(e)):
                if conditions is None or c.code in conditions:
                    plan.append((p, e, c))
    per_query, ranges_out, bundles_info, curves = [], [], {}, {}
    if run_dir is not None:
        (run_dir / "benchmark").mkdir(parents=True, exist_ok=True)
        if save_features:
            (run_dir / "features").mkdir(parents=True, exist_ok=True)
    total = len(plan)
    for t, (p, e, cond) in enumerate(plan):
        def sub(a, b, t=t):
            return (lambda f, m: progress((t + a + (b - a) * f) / total, f"[{t + 1}/{total}] {m}")) if progress else None

        b = build_bundle(ws, cond, e, protocol=p, index_kind=index_kind, progress=sub(0.0, 0.5))
        df, cv = run_knn_benchmark(b, ws, progress=sub(0.5, 0.85))
        row_meta = {**meta, **(meta_by_extractor or {}).get(e, {})}
        for k, v in row_meta.items():
            df[k] = v
        per_query.append(df)
        curves.setdefault((p, e), {})[cond.code] = {**mean_curves(cv, len(ws.classes)), "label": cond.label}
        if ranges:
            rdf = run_range_benchmark(b, ws, progress=sub(0.85, 1.0))
            for k, v in row_meta.items():
                rdf[k] = v
            ranges_out.append(rdf)
        bundles_info[(p, e, cond.code)] = b
        if run_dir is not None:
            suffix = "" if p == "A" else f"_{p}"
            df.to_csv(run_dir / "benchmark" / f"{cond.code}_{e}{suffix}.csv", index=False)
            if ranges:
                rdf.to_csv(run_dir / "benchmark" / f"range_{cond.code}_{e}{suffix}.csv", index=False)
            if save_features:
                np.savez_compressed(run_dir / "features" / f"{cond.code}_{e}_{p}.npz",
                                    index_ids=b.index_ids, index_vectors=b.index_vectors,
                                    query_ids=b.query_ids, query_vectors=b.query_vectors,
                                    scaler_mean=b.scaler.mean_, scaler_scale=b.scaler.scale_)
        b.index.close()
        b.index = None  # libera a árvore; mantemos só as estatísticas

    pq = pd.concat(per_query, ignore_index=True)
    rg = pd.concat(ranges_out, ignore_index=True) if ranges_out else pd.DataFrame()
    summaries, stats_by_p = [], {}
    for p in protocols:
        sub_bundles = {f"{c}_{e}": v for (pp, e, c), v in bundles_info.items() if pp == p}
        s = summarize(pq[pq["protocolo"] == p], sub_bundles)
        summaries.append(s)
        stats_by_p[p] = st.analyze(pq[pq["protocolo"] == p], s)
    summary = pd.concat(summaries, ignore_index=True)
    if len(rg):
        range_summary = (rg.groupby(["protocolo", "extrator", "condicao", "percentil"])
                         .agg(raio=("raio", "first"), n_resultados=("n_resultados", "mean"),
                              precisao=("precisao", "mean"), revocacao=("revocacao", "mean"),
                              calculos_distancia=("calculos_distancia", "mean"),
                              leituras_pagina=("leituras_pagina", "mean"), tempo_medio_s=("tempo_s", "mean"))
                         .reset_index())
    else:
        range_summary = pd.DataFrame()
    res = ExperimentResult(run_dir or Path("."), pq, rg, summary, range_summary, curves, stats_by_p)
    if run_dir is not None:
        write_outputs(res, ws)
    return res


def write_outputs(res: ExperimentResult, ws: Workspace) -> None:
    d = res.run_dir
    (d / "benchmark").mkdir(parents=True, exist_ok=True)
    (d / "figures").mkdir(parents=True, exist_ok=True)
    res.summary.to_csv(d / "benchmark" / "summary.csv", index=False)
    if len(res.range_summary):
        res.range_summary.to_csv(d / "benchmark" / "range_summary.csv", index=False)
    for p, s in res.stats.items():
        suffix = "" if p == "A" else f"_{p}"
        for key in ("friedman", "wilcoxon", "rho_custo", "h5"):
            if isinstance(s.get(key), pd.DataFrame) and len(s[key]):
                s[key].to_csv(d / "benchmark" / f"stats_{key}{suffix}.csv", index=False)
        for (e, value), M in s.get("nemenyi", {}).items():
            M.to_csv(d / "benchmark" / f"stats_nemenyi_{e}_{value}{suffix}.csv")
        ranks = [{"extrator": e, "medida": v, "condicao": c, "rank_medio": r}
                 for (e, v), ser in s.get("ranks", {}).items() for c, r in ser.items()]
        if ranks:
            pd.DataFrame(ranks).to_csv(d / "benchmark" / f"stats_ranks{suffix}.csv", index=False)
    for (p, e), cv in res.curves.items():
        suffix = "" if p == "A" else f"_{p}"
        plots.save(plots.fig_pr_curves(cv, f"Curva P×R (macro) · {e} · protocolo {p}"),
                   d / "figures" / f"pr_{e}{suffix}.png")
        plots.save(plots.fig_precision_at_k(cv, f"P@k (macro) · {e} · protocolo {p}"),
                   d / "figures" / f"pk_{e}{suffix}.png")
        pq = res.per_query[res.per_query["protocolo"] == p]
        plots.save(plots.fig_ap_boxplot(pq, e), d / "figures" / f"ap_box_{e}{suffix}.png")
        sm = res.summary[res.summary["protocolo"] == p]
        plots.save(plots.fig_distance_counts(sm, e), d / "figures" / f"dist_{e}{suffix}.png")
        s = res.stats.get(p, {})
        if (e, "AP") in s.get("nemenyi", {}):
            try:
                fig = st.critical_difference_figure(s["ranks"][(e, "AP")], s["nemenyi"][(e, "AP")],
                                                    f"Diferença crítica (AP) · {e}")
                plots.save(fig, d / "figures" / f"cd_{e}{suffix}.png")
            except Exception:  # pragma: no cover - versão antiga do scikit-posthocs
                pass
        rows = [{"condicao": c, "nivel_revocacao": float(r), "precisao": float(v)}
                for c, cc in cv.items() for r, v in zip(np.linspace(0, 1, 11), cc["pr_11"])]
        pd.DataFrame(rows).to_csv(d / "benchmark" / f"pr_curve_{e}{suffix}.csv", index=False)


def write_run_header(ws: Workspace, run_dir: Path, extractors: list[str], protocols, extra: dict | None = None):
    cfg = {"config": ws.config, "base": ws.base_info, "extratores": extractors, "protocolos": list(protocols),
           "criado_em": datetime.now().astimezone().isoformat(timespec="seconds"), **(extra or {})}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=_json_default),
                                         encoding="utf-8")
    save_split(ws.data, run_dir / "split.csv")


def run_experiment(ws: Workspace, extractors: list[str] | None = None, protocols: tuple[str, ...] = ("A",),
                   selection: dict[str, SelectionResult] | None = None,
                   chosen: dict[str, dict[str, dict]] | None = None, runs_root: str | Path = "runs",
                   meta: dict | None = None, ranges: bool = True, progress: ProgressFn | None = None
                   ) -> ExperimentResult:
    """Seleção (se necessário) + benchmark de todas as condições + estatística + figuras."""
    extractors = extractors or ws.config.get("extratores_ativos", ["haralick", "lbp"])
    run_dir = new_run_dir(runs_root)
    write_run_header(ws, run_dir, extractors, protocols, {"meta": meta or {}})

    def sub(a, b):
        return (lambda f, m: progress(a + (b - a) * f, m)) if progress else None

    if chosen is None:
        if selection is None:
            selection = run_selection(ws, extractors, progress=sub(0.0, 0.5))
        chosen = {e: r.chosen for e, r in selection.items()}
    if selection is not None:
        save_selection(selection, run_dir)
        (run_dir / "figures").mkdir(exist_ok=True)
        for e, r in selection.items():
            for m in r.chosen:
                plots.save(plots.fig_selection_scatter(r.grid, m), run_dir / "figures" / f"selecao_{m}_{e}.png")
        val = st.criterion_validation(pd.concat([r.grid for r in selection.values()]))
        val.to_csv(run_dir / "criterio_spearman.csv", index=False)
    else:
        (run_dir / "theta.json").write_text(json.dumps(chosen, indent=2, ensure_ascii=False), encoding="utf-8")
    res = run_benchmarks(ws, extractors, chosen, protocols, run_dir=run_dir, meta=meta, ranges=ranges,
                         progress=sub(0.5 if selection is not None else 0.0, 1.0))
    res.selection = selection
    if progress:
        progress(1.0, f"Experimento salvo em {run_dir}")
    return res
