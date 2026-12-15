"""Métricas de eficácia de recuperação.

Relevante = mesma classe da consulta. ``rel`` é um vetor booleano com a
relevância de cada posição do ranking (posição 0 = vizinho mais próximo).
"""

from __future__ import annotations

import numpy as np

RECALL_LEVELS = np.linspace(0.0, 1.0, 11)


def precision_at_k(rel: np.ndarray, k: int) -> float:
    rel = np.asarray(rel, dtype=bool)[:k]
    return float(rel.sum() / k) if k > 0 else 0.0


def recall_at_k(rel: np.ndarray, k: int, n_relevant: int) -> float:
    rel = np.asarray(rel, dtype=bool)[:k]
    return float(rel.sum() / n_relevant) if n_relevant > 0 else 0.0


def average_precision(rel: np.ndarray, k_max: int = 50) -> float:
    """Média das precisões nas posições em que aparece uma imagem relevante (até k_max).

    Se nenhuma relevante aparece no top-k_max, AP = 0.
    """
    rel = np.asarray(rel, dtype=bool)[:k_max]
    hits = np.flatnonzero(rel)
    if len(hits) == 0:
        return 0.0
    prec = np.cumsum(rel)[hits] / (hits + 1)
    return float(prec.mean())


def precision_curve(rel: np.ndarray, k_max: int = 50) -> np.ndarray:
    """P@k para k = 1..k_max."""
    rel = np.asarray(rel, dtype=bool)[:k_max]
    k = np.arange(1, len(rel) + 1)
    out = np.cumsum(rel) / k
    if len(out) < k_max:  # ranking curto: posições ausentes contam como não relevantes
        pad_k = np.arange(len(out) + 1, k_max + 1)
        out = np.concatenate([out, rel.sum() / pad_k])
    return out


def interpolated_pr(rel: np.ndarray, n_relevant: int, levels: np.ndarray = RECALL_LEVELS) -> np.ndarray:
    """Precisão interpolada nos níveis de revocação (padrão: 11 níveis, 0,0 … 1,0).

    p_interp(r) = max{ P(k) : R(k) ≥ r }. Para o nível 0, usa-se a precisão
    máxima do ranking. Níveis não alcançados recebem 0.
    """
    rel = np.asarray(rel, dtype=bool)
    if n_relevant <= 0 or len(rel) == 0:
        return np.zeros(len(levels))
    k = np.arange(1, len(rel) + 1)
    hits = np.cumsum(rel)
    prec = hits / k
    rec = hits / n_relevant
    # máximo acumulado da direita para a esquerda
    prec_max = np.maximum.accumulate(prec[::-1])[::-1]
    out = np.zeros(len(levels))
    for t, r in enumerate(levels):
        pos = np.searchsorted(rec, r - 1e-12, side="left")
        if pos < len(rec):
            out[t] = prec_max[pos]
    return out


def relevance_matrix(result_ids: np.ndarray, id_labels: dict | np.ndarray, query_labels: np.ndarray) -> np.ndarray:
    """Converte ids retornados (n, k; -1 = vazio) em relevância booleana."""
    result_ids = np.asarray(result_ids)
    lab = np.asarray(id_labels)
    valid = result_ids >= 0
    labels = np.where(valid, lab[np.where(valid, result_ids, 0)], -1)
    return (labels == np.asarray(query_labels)[:, None]) & valid
