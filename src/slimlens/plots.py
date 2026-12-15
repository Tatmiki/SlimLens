"""Figuras (matplotlib) usadas pela interface e pelo relatório.

Cada condição tem cor e marcador fixos (a cor segue a condição, nunca a
posição), de modo que C3 tem a mesma cor em todas as figuras.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .retrieval_metrics import RECALL_LEVELS  # noqa: E402

# Paleta categórica validada (ordem fixa) e marcadores como codificação secundária.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COND_STYLE = {
    "C0": (SERIES[0], "o"), "C1": (SERIES[1], "s"), "C2": (SERIES[2], "^"),
    "C3": (SERIES[3], "D"), "C4": (SERIES[4], "v"), "C5": (SERIES[5], "P"),
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"


def _style(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    if title:
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=9)


def cond_color(code: str) -> str:
    return COND_STYLE.get(code, (NEUTRAL, "o"))[0]


def fig_pr_curves(curves: dict[str, dict], title: str = "Curva P×R (macro)"):
    """``curves``: {código da condição: {"pr_11": array(11), "label": str}}."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for code in sorted(curves):
        c, m = COND_STYLE.get(code, (NEUTRAL, "o"))
        ax.plot(RECALL_LEVELS, curves[code]["pr_11"], color=c, marker=m, markersize=5, linewidth=2,
                label=curves[code].get("label", code))
    _style(ax, "Revocação", "Precisão interpolada", title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_precision_at_k(curves: dict[str, dict], title: str = "P@k (macro)"):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for code in sorted(curves):
        c, m = COND_STYLE.get(code, (NEUTRAL, "o"))
        y = curves[code]["precision_at_k"]
        k = np.arange(1, len(y) + 1)
        ax.plot(k, y, color=c, linewidth=2, marker=m, markersize=5, markevery=sorted({i for i in (4, 9, 19, len(y) - 1) if 0 <= i < len(y)}),
                label=curves[code].get("label", code))
    _style(ax, "k", "Precisão média", title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_ap_boxplot(per_query: pd.DataFrame, extractor: str, title: str | None = None):
    g = per_query[per_query["extrator"] == extractor]
    codes = sorted(g["condicao"].unique())
    data = [g.loc[g["condicao"] == c, "AP"].to_numpy() for c in codes]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                    medianprops={"color": TEXT, "linewidth": 1.5})
    for patch, c in zip(bp["boxes"], codes):
        patch.set_facecolor(cond_color(c))
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    for i, d in enumerate(data, start=1):
        ax.scatter([i], [d.mean()], color="white", edgecolor=TEXT, zorder=3, s=30, marker="o")
    ax.set_xticks(range(1, len(codes) + 1), codes)
    _style(ax, "Condição", "AP por consulta", title or f"Distribuição de AP · {extractor}")
    ax.text(0.99, 0.01, "○ média", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    return fig


def fig_distance_counts(summary: pd.DataFrame, extractor: str, title: str | None = None):
    s = summary[(summary["extrator"] == extractor) & (summary["classe"] == "macro")].sort_values("condicao")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    x = np.arange(len(s))
    bars = ax.bar(x, s["calculos_distancia"], color=[cond_color(c) for c in s["condicao"]], width=0.6,
                  edgecolor="white", linewidth=2)
    for b, v in zip(bars, s["calculos_distancia"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}".replace(",", "."), ha="center", va="bottom",
                fontsize=8, color=TEXT)
    if "busca_sequencial_calculos" in s:
        seq = float(s["busca_sequencial_calculos"].max())
        ax.axhline(seq, color=TEXT_2, linestyle="--", linewidth=1)
        ax.text(len(s) - 0.5, seq, " busca sequencial", va="bottom", ha="right", fontsize=8, color=TEXT_2)
    ax.set_xticks(x, s["condicao"])
    _style(ax, "Condição", "Cálculos de distância por consulta", title or f"Custo do k-NN · {extractor}")
    fig.tight_layout()
    return fig


def fig_selection_scatter(grid: pd.DataFrame, method: str, title: str | None = None):
    """F(θ) × P@10 na seleção-validação, um ponto por θ (θ* destacado)."""
    g = grid[grid["realce"] == method]
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    color = SERIES[2] if method == "clahe" else SERIES[4]
    ax.scatter(g["F"], g["P10_val"], s=46, color=color, edgecolor="white", linewidth=1.5, zorder=3)
    best = g[g["escolhido"]]
    ax.scatter(best["F"], best["P10_val"], s=150, facecolor="none", edgecolor=TEXT, linewidth=1.5, zorder=4)
    for _, r in g.iterrows():
        ax.annotate(_short_theta(r["theta"]),
                    (r["F"], r["P10_val"]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=TEXT_2)
    _style(ax, "F(θ) na seleção-treino", "P@10 na seleção-validação",
           title or f"{method.upper()}: critério × eficácia (○ = θ*)")
    fig.tight_layout()
    return fig


def _short_theta(key: str) -> str:
    from .enhance import theta_from_key

    t = theta_from_key(key)
    if "clip" in t:
        return f"{t['clip']:g} · {t['grade']}×{t['grade']}"
    if "gamma" in t:
        return f"γ {t['gamma']:g}".replace(".", ",")
    return key


def fig_histograms(images: list[np.ndarray], labels: list[str], title: str = ""):
    """Histogramas de níveis de cinza (um painel por imagem)."""
    from .features import luminance

    fig, axes = plt.subplots(1, len(images), figsize=(2.4 * len(images), 1.9), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, img, lab in zip(axes, images, labels):
        h, _ = np.histogram(luminance(img), bins=64, range=(0, 256))
        ax.bar(np.arange(64) * 4, h, width=4, color=SERIES[0], linewidth=0)
        _style(ax, "", "", lab)
        ax.set_yticks([])
        ax.title.set_fontsize(8)
    if title:
        fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig


def save(fig, path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
