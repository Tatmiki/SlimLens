"""Critérios calculados no espaço de características (vetores já normalizados).

S(θ)  silhueta média
R(θ)  razão intra/interclasse (média intra ÷ média inter; menor é melhor)
ρ(θ)  dimensionalidade intrínseca, ρ = μ² / (2σ²) das distâncias entre pares
F(θ)  = S(θ) − λ · max(0, ρ(θ) − ρ0)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances, silhouette_score

SKLEARN_METRIC = {"l2": "euclidean", "l1": "manhattan"}


def _metric(m: str) -> str:
    return SKLEARN_METRIC.get(m, m)


def silhouette(V: np.ndarray, labels: np.ndarray, metric: str = "l2", sample_size: int | None = None,
               seed: int = 0) -> float:
    """Silhueta média. Para conjuntos grandes (> 10 000), usa amostra de 10 000."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    if sample_size is None and len(V) > 10_000:
        sample_size = 10_000
    return float(silhouette_score(V, labels, metric=_metric(metric), sample_size=sample_size, random_state=seed))


def intra_inter_ratio(V: np.ndarray, labels: np.ndarray, metric: str = "l2", block: int = 1024
                      ) -> tuple[float, dict]:
    """Razão R = média das distâncias intraclasse ÷ média das distâncias interclasse.

    Devolve (R global, {classe: R da classe}). Para a classe c: média das
    distâncias entre pares dentro de c ÷ média das distâncias entre c e as demais.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    n = len(V)
    intra_sum = {c: 0.0 for c in classes}
    intra_cnt = {c: 0 for c in classes}
    inter_sum = {c: 0.0 for c in classes}
    inter_cnt = {c: 0 for c in classes}
    for s in range(0, n, block):
        D = pairwise_distances(V[s:s + block], V, metric=_metric(metric))
        lab_rows = labels[s:s + block]
        for c in classes:
            rows = lab_rows == c
            if not rows.any():
                continue
            Dc = D[rows]
            same = labels == c
            intra_sum[c] += Dc[:, same].sum()  # inclui a diagonal (zeros)
            intra_cnt[c] += int(rows.sum()) * int(same.sum())
            inter_sum[c] += Dc[:, ~same].sum()
            inter_cnt[c] += int(rows.sum()) * int((~same).sum())
    per_class = {}
    for c in classes:
        n_c = int((labels == c).sum())
        pairs = intra_cnt[c] - n_c  # descarta a diagonal
        intra = intra_sum[c] / pairs if pairs > 0 else np.nan
        inter = inter_sum[c] / inter_cnt[c] if inter_cnt[c] > 0 else np.nan
        per_class[c] = float(intra / inter) if inter and np.isfinite(inter) else float("nan")
    tot_intra = sum(intra_sum.values()) / max(1, sum(intra_cnt.values()) - n)
    tot_inter = sum(inter_sum.values()) / max(1, sum(inter_cnt.values()))
    return float(tot_intra / tot_inter) if tot_inter > 0 else float("nan"), per_class


def sample_pair_distances(V: np.ndarray, metric: str = "l2", n_pairs: int = 200_000, seed: int = 0) -> np.ndarray:
    """Distâncias de ``n_pairs`` pares aleatórios (i ≠ j). Se o total de pares
    for menor, usa todos."""
    n = len(V)
    total = n * (n - 1) // 2
    if total <= n_pairs:
        i, j = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, size=n_pairs)
        j = rng.integers(0, n - 1, size=n_pairs)
        j = j + (j >= i)  # garante j ≠ i
    diff = V[i] - V[j]
    if metric in ("l1", "manhattan"):
        return np.abs(diff).sum(axis=1)
    return np.sqrt((diff * diff).sum(axis=1))


def intrinsic_dim(V: np.ndarray, metric: str = "l2", n_pairs: int = 200_000, seed: int = 0) -> float:
    """ρ = μ² / (2σ²) da distribuição de distâncias entre pares (Chávez et al., 2001)."""
    d = sample_pair_distances(V, metric, n_pairs, seed)
    var = d.var()
    return float(d.mean() ** 2 / (2 * var)) if var > 0 else float("inf")


def intrinsic_dim_naive(V: np.ndarray, metric: str = "l2") -> float:
    """Versão ingênua (todos os pares) para testes."""
    D = pairwise_distances(V, metric=_metric(metric))
    d = D[np.triu_indices(len(V), k=1)]
    return float(d.mean() ** 2 / (2 * d.var()))


def criterion_F(S: float, rho: float, rho0: float, lam: float = 0.0) -> float:
    return float(S - lam * max(0.0, rho - rho0))


def separation_score(name: str, S: float, R: float) -> float:
    """Termo de separação do critério: silhueta, ou 1 − R para a razão intra/inter."""
    if name in ("silhueta", "silhouette"):
        return S
    if name in ("razao", "razao_intra_inter", "ratio"):
        return 1.0 - R
    raise ValueError(f"critério desconhecido: {name}")


def precision_at_k_bruteforce(Vq: np.ndarray, yq: np.ndarray, Vi: np.ndarray, yi: np.ndarray, k: int = 10,
                              metric: str = "l2", exclude_self: bool = False) -> float:
    """P@k média de consultas ``Vq`` contra o conjunto ``Vi`` (busca sequencial exata)."""
    D = pairwise_distances(Vq, Vi, metric=_metric(metric))
    if exclude_self:
        np.fill_diagonal(D, np.inf)
    kk = min(k, Vi.shape[0])
    nn = np.argpartition(D, kk - 1, axis=1)[:, :kk]
    return float((yi[nn] == np.asarray(yq)[:, None]).mean())
