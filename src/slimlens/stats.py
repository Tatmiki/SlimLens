"""Testes estatísticos sobre as observações pareadas por consulta.

- Friedman entre as condições; se significativo, pós-teste de Nemenyi.
- Wilcoxon pareado para as comparações principais (C3×C2, C3×C0, C5×C4),
  com correção de Holm e tamanho de efeito r = Z/√N.
- Spearman entre F(θ) e P@10 (validação do critério) e entre Δρ e Δ(cálculos).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

MAIN_COMPARISONS = (("C3", "C2"), ("C3", "C0"), ("C5", "C4"))


def paired_matrix(per_query: pd.DataFrame, value: str, extractor: str) -> pd.DataFrame:
    """Matriz consultas × condições (só consultas presentes em todas as condições)."""
    g = per_query[per_query["extrator"] == extractor]
    M = g.pivot_table(index="query_id", columns="condicao", values=value, aggfunc="first")
    return M.dropna(axis=0, how="any").reindex(sorted(M.columns), axis=1)


def friedman(M: pd.DataFrame) -> dict:
    if M.shape[1] < 3 or M.shape[0] < 2:
        return {"estatistica": np.nan, "p": np.nan, "n": int(M.shape[0]), "k": int(M.shape[1])}
    try:
        stat, p = sps.friedmanchisquare(*[M[c].to_numpy() for c in M.columns])
    except ValueError:
        stat, p = np.nan, np.nan
    return {"estatistica": float(stat), "p": float(p), "n": int(M.shape[0]), "k": int(M.shape[1])}


def nemenyi(M: pd.DataFrame) -> pd.DataFrame:
    import scikit_posthocs as sp

    return sp.posthoc_nemenyi_friedman(M.to_numpy()).set_axis(M.columns, axis=0).set_axis(M.columns, axis=1)


def mean_ranks(M: pd.DataFrame, higher_is_better: bool = True) -> pd.Series:
    data = -M if higher_is_better else M
    return data.rank(axis=1).mean().sort_values()


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok) == 0:
        return out.tolist()
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon pareado bilateral; r = Z/√N (N = pares com diferença ≠ 0)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[d != 0]
    out = {"n": int(len(d)), "n_nao_nulos": int(len(nz)), "mediana_diferenca": float(np.median(d)) if len(d) else np.nan,
           "media_diferenca": float(np.mean(d)) if len(d) else np.nan}
    if len(nz) < 2:
        out.update({"estatistica": np.nan, "p": np.nan, "z": np.nan, "r": np.nan})
        return out
    res = sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    p = float(res.pvalue)
    z = float(sps.norm.isf(p / 2)) * np.sign(np.median(nz) if np.median(nz) != 0 else nz.mean())
    out.update({"estatistica": float(res.statistic), "p": p, "z": z, "r": z / np.sqrt(len(nz))})
    return out


def compare_conditions(per_query: pd.DataFrame, value: str, extractor: str,
                       comparisons=MAIN_COMPARISONS) -> pd.DataFrame:
    M = paired_matrix(per_query, value, extractor)
    rows = []
    for a, b in comparisons:
        if a in M and b in M:
            r = wilcoxon(M[a].to_numpy(), M[b].to_numpy())
            rows.append({"extrator": extractor, "medida": value, "comparacao": f"{a} × {b}",
                         "media_a": float(M[a].mean()), "media_b": float(M[b].mean()), **r})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p"].tolist())
    return df


def analyze(per_query: pd.DataFrame, summary: pd.DataFrame | None = None, alpha: float = 0.05) -> dict:
    """Roda todos os testes do plano para cada extrator. Devolve tabelas e textos."""
    out = {"friedman": [], "wilcoxon": [], "nemenyi": {}, "ranks": {}, "rho_custo": [], "h5": []}
    for e in sorted(per_query["extrator"].unique()):
        for value, better in (("AP", True), ("calculos_distancia", False)):
            M = paired_matrix(per_query, value, e)
            fr = friedman(M)
            out["friedman"].append({"extrator": e, "medida": value, **fr, "significativo": bool(fr["p"] < alpha)
                                    if np.isfinite(fr["p"]) else False})
            out["ranks"][(e, value)] = mean_ranks(M, higher_is_better=better)
            if np.isfinite(fr["p"]) and fr["p"] < alpha:
                try:
                    out["nemenyi"][(e, value)] = nemenyi(M)
                except Exception:  # pragma: no cover - scikit-posthocs ausente
                    pass
            w = compare_conditions(per_query, value, e)
            if len(w):
                out["wilcoxon"].append(w)
        if summary is not None and "rho_indice" in summary:
            s = summary[(summary["extrator"] == e) & (summary["classe"] == "macro")].set_index("condicao")
            if "C0" in s.index and len(s) >= 3:
                d_rho = s["rho_indice"] - s.loc["C0", "rho_indice"]
                d_cost = s["calculos_distancia"] - s.loc["C0", "calculos_distancia"]
                mask = s.index != "C0"
                if mask.sum() >= 3:
                    rs, ps = sps.spearmanr(d_rho[mask], d_cost[mask])
                else:
                    rs, ps = np.nan, np.nan
                out["rho_custo"].append({"extrator": e, "spearman": float(rs), "p": float(ps),
                                         "n_condicoes": int(mask.sum())})
    # H5: efeito do realce (|ΔAP| em relação a C0) menor no LBP que no Haralick
    exts = set(per_query["extrator"].unique())
    if {"haralick", "lbp"} <= exts:
        for c in sorted(set(per_query["condicao"]) - {"C0"}):
            deltas = {}
            for e in ("haralick", "lbp"):
                M = paired_matrix(per_query, "AP", e)
                if c in M and "C0" in M:
                    deltas[e] = (M[c] - M["C0"]).abs()
            if len(deltas) == 2:
                common = deltas["haralick"].index.intersection(deltas["lbp"].index)
                r = wilcoxon(deltas["haralick"].loc[common].to_numpy(), deltas["lbp"].loc[common].to_numpy())
                out["h5"].append({"condicao": c, "abs_delta_AP_haralick": float(deltas["haralick"].mean()),
                                  "abs_delta_AP_lbp": float(deltas["lbp"].mean()), **r})
    out["friedman"] = pd.DataFrame(out["friedman"])
    out["wilcoxon"] = pd.concat(out["wilcoxon"], ignore_index=True) if out["wilcoxon"] else pd.DataFrame()
    out["rho_custo"] = pd.DataFrame(out["rho_custo"])
    out["h5"] = pd.DataFrame(out["h5"])
    return out


def criterion_validation(selection_grid: pd.DataFrame) -> pd.DataFrame:
    """H4: Spearman entre F(θ) e P@10 na seleção-validação, por extrator e realce."""
    rows = []
    g = selection_grid[~selection_grid.get("referencia", False).astype(bool)]
    for (e, m), sub in g.groupby(["extrator", "realce"]):
        if sub["F"].nunique() > 1 and sub["P10_val"].nunique() > 1:
            r, p = sps.spearmanr(sub["F"], sub["P10_val"])
        else:
            r, p = np.nan, np.nan
        rows.append({"extrator": e, "realce": m, "n_theta": len(sub), "spearman": float(r), "p": float(p)})
    return pd.DataFrame(rows)


def critical_difference_figure(ranks: pd.Series, sig_matrix: pd.DataFrame, title: str = ""):
    """Diagrama de diferença crítica (scikit-posthocs)."""
    import matplotlib.pyplot as plt
    import scikit_posthocs as sp

    fig, ax = plt.subplots(figsize=(7, 2.4))
    sp.critical_difference_diagram(ranks, sig_matrix, ax=ax)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig
