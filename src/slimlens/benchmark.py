"""Benchmark: constrói o índice de uma condição e roda as consultas do teste.

Protocolo A (principal): a árvore contém as imagens de seleção; as consultas
são as imagens de teste.
Protocolo B: a árvore contém todas as imagens; cada imagem de teste é
consultada e ela própria é removida da resposta.

Em ambos, o z-score é ajustado só na seleção (o teste nunca entra na
normalização).

Eficácia por consulta: P@k, R@k, AP (até k_max) a partir das respostas da
Slim-Tree. A curva P×R (11 níveis) usa o ranking completo da busca sequencial
exata (a Slim-Tree devolve os mesmos vizinhos, o que é conferido por consulta
na coluna ``exato``). Custo por consulta: cálculos de distância, leituras de
página e tempo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from . import criteria as cr
from . import retrieval_metrics as rm
from .features import fit_scaler
from .index import make_index
from .pipeline import Condition, Workspace

SCIPY_METRIC = {"l2": "euclidean", "l1": "cityblock"}

ProgressFn = Callable[[float, str], None]


@dataclass
class IndexBundle:
    condition: Condition
    extractor: str
    protocol: str
    metric: str
    index: object
    scaler: StandardScaler
    index_ids: np.ndarray
    index_vectors: np.ndarray
    query_ids: np.ndarray
    query_vectors: np.ndarray
    rho: float
    build: dict = field(default_factory=dict)
    pair_sample: np.ndarray | None = None

    @property
    def name(self) -> str:
        return f"{self.condition.code}_{self.extractor}"

    def radius_for_percentile(self, pct: float) -> float:
        return float(np.percentile(self.pair_sample, pct))

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return self.scaler.transform(np.atleast_2d(raw))


def build_bundle(ws: Workspace, cond: Condition, extractor: str, protocol: str = "A", metric: str | None = None,
                 page_size: int | str | None = None, storage: str | None = None, index_kind: str = "slimtree",
                 progress: ProgressFn | None = None) -> IndexBundle:
    cfg = ws.config
    metric = metric or cfg.get("distancia", "l2")
    icfg = cfg.get("indice", {})
    page_size = page_size or icfg.get("page_size", "auto")
    storage = storage or icfg.get("storage", "memory")
    n_pairs = int(cfg.get("criterio", {}).get("pares_amostrados_rho", 200_000))

    def sub(a, b):
        return (lambda f, m: progress(a + (b - a) * f, m)) if progress else None

    sel = ws.indices("selecao")
    test = ws.indices("teste")
    X_sel = ws.features(cond.method, cond.params, [extractor], "selecao", progress=sub(0.0, 0.45))[extractor]
    X_test = ws.features(cond.method, cond.params, [extractor], "teste", progress=sub(0.45, 0.9))[extractor]
    scaler = fit_scaler(X_sel)
    V_sel, V_test = scaler.transform(X_sel), scaler.transform(X_test)
    if protocol.upper() == "A":
        idx_ids, idx_vec = sel, V_sel
    elif protocol.upper() == "B":
        idx_ids, idx_vec = np.concatenate([sel, test]), np.vstack([V_sel, V_test])
    else:
        raise ValueError("protocolo deve ser 'A' ou 'B'")
    if progress:
        progress(0.92, f"Construindo índice {cond.code} · {extractor}")
    index = make_index(idx_vec.shape[1], metric, index_kind, page_size=page_size, storage=storage)
    t0 = time.perf_counter()
    index.build(idx_vec, idx_ids.astype(np.int32))
    wall = time.perf_counter() - t0
    build = index.stats()
    build["build_wall_seconds"] = wall
    pair_sample = cr.sample_pair_distances(idx_vec, metric, n_pairs, seed=int(ws.base_info.get("semente", 42)))
    var = pair_sample.var()
    rho = float(pair_sample.mean() ** 2 / (2 * var)) if var > 0 else float("inf")
    index.reset_stats()
    if progress:
        progress(1.0, "Índice pronto")
    return IndexBundle(cond, extractor, protocol.upper(), metric, index, scaler, idx_ids, idx_vec, test, V_test,
                       rho, build, pair_sample)


def _relevant_counts(index_labels: np.ndarray, query_labels: np.ndarray, exclude_self: bool) -> np.ndarray:
    counts = np.bincount(index_labels, minlength=max(index_labels.max(), query_labels.max()) + 1)
    n_rel = counts[query_labels].astype(np.int64)
    return n_rel - 1 if exclude_self else n_rel


def run_knn_benchmark(bundle: IndexBundle, ws: Workspace, k_max: int | None = None,
                      k_list: tuple[int, ...] | None = None, pr_curves: bool = True, block: int = 512,
                      progress: ProgressFn | None = None) -> tuple[pd.DataFrame, dict]:
    """k-NN de todas as consultas de teste. Devolve (linhas por consulta, curvas)."""
    bcfg = ws.config.get("benchmark", {})
    k_max = int(k_max or bcfg.get("k_max", 50))
    k_list = tuple(k_list or bcfg.get("k_destaque", (5, 10, 20)))
    exclude_self = bundle.protocol == "B"
    y = ws.y
    qy = y[bundle.query_ids]
    iy = y[bundle.index_ids]
    n_rel = _relevant_counts(iy, qy, exclude_self)

    k_query = k_max + 1 if exclude_self else k_max
    bundle.index.reset_stats()
    res = bundle.index.knn_batch(bundle.query_vectors, k_query)
    ids, dists = np.asarray(res["ids"]), np.asarray(res["dists"])
    if exclude_self:
        keep = ids != bundle.query_ids[:, None]
        # mantém as k_max primeiras posições que não são a própria consulta
        order = np.argsort(~keep, axis=1, kind="stable")
        ids = np.take_along_axis(ids, order, 1)[:, :k_max]
        dists = np.take_along_axis(dists, order, 1)[:, :k_max]
    rel = rm.relevance_matrix(ids, y, qy)

    n_q = len(qy)
    ap = np.array([rm.average_precision(rel[i], k_max) for i in range(n_q)])
    pcurve = np.vstack([rm.precision_curve(rel[i], k_max) for i in range(n_q)])

    # ranking completo (busca sequencial) para P×R e conferência de exatidão
    exact = np.zeros(n_q, dtype=bool)
    pr = np.zeros((n_q, len(rm.RECALL_LEVELS)))
    # cdist (fórmula direta) e não pairwise_distances: a forma ‖a‖² + ‖b‖² − 2ab do scikit-learn
    # erra até ~1e-6 em distâncias nulas, o que marcaria como "inexatas" consultas com duplicatas.
    sp_metric = SCIPY_METRIC.get(bundle.metric, bundle.metric)
    for s in range(0, n_q, block):
        D = cdist(bundle.query_vectors[s:s + block], bundle.index_vectors, metric=sp_metric)
        if exclude_self:
            self_mask = bundle.index_ids[None, :] == bundle.query_ids[s:s + block, None]
            D[self_mask] = np.inf
        part = np.sort(D, axis=1)[:, :k_max]
        if part.shape[1] < k_max:  # índice menor que k_max: completa como a árvore (inf)
            part = np.hstack([part, np.full((len(part), k_max - part.shape[1]), np.inf)])
        tree_d = dists[s:s + block]
        exact[s:s + block] = np.all(np.isclose(part, tree_d, rtol=1e-9, atol=1e-9) | (np.isinf(part) & np.isinf(tree_d)),
                                    axis=1)
        if pr_curves:
            order = np.argsort(D, axis=1, kind="stable")
            rel_full = iy[order] == qy[s:s + block, None]
            if exclude_self:
                rel_full = rel_full[:, :-1]
            for j in range(len(order)):
                pr[s + j] = rm.interpolated_pr(rel_full[j], int(n_rel[s + j]))
        if progress:
            progress(min(1.0, (s + block) / n_q), f"Avaliando {bundle.name} ({min(n_q, s + block)}/{n_q})")

    df = pd.DataFrame({
        "query_id": bundle.query_ids,
        "rel_path": ws.data["rel_path"].to_numpy()[bundle.query_ids],
        "classe": np.array(ws.classes)[qy],
        "condicao": bundle.condition.code,
        "realce": bundle.condition.method,
        "theta": bundle.condition.theta,
        "origem_theta": bundle.condition.origem,
        "extrator": bundle.extractor,
        "protocolo": bundle.protocol,
        "k_max": k_max,
        "AP": ap,
    })
    for k in k_list:
        df[f"P@{k}"] = pcurve[:, k - 1]
        df[f"R@{k}"] = rel[:, :k].sum(axis=1) / np.maximum(n_rel, 1)
    df["n_relevantes_indice"] = n_rel
    df["calculos_distancia"] = np.asarray(res["distance_count"])
    df["leituras_pagina"] = np.asarray(res["page_reads"])
    df["tempo_s"] = np.asarray(res["seconds"])
    df["exato"] = exact
    curves = {"precision_at_k": pcurve, "pr_11": pr, "labels": qy}
    return df, curves


def run_range_benchmark(bundle: IndexBundle, ws: Workspace, percentiles: tuple[float, ...] | None = None,
                        progress: ProgressFn | None = None) -> pd.DataFrame:
    """Range query de todas as consultas de teste para cada raio (percentis)."""
    percentiles = tuple(percentiles or ws.config.get("benchmark", {}).get("percentis_raio", (1, 5, 10)))
    exclude_self = bundle.protocol == "B"
    y = ws.y
    qy = y[bundle.query_ids]
    iy = y[bundle.index_ids]
    n_rel = _relevant_counts(iy, qy, exclude_self)
    frames = []
    for t, pct in enumerate(percentiles):
        radius = bundle.radius_for_percentile(pct)
        bundle.index.reset_stats()
        res = bundle.index.range_batch(bundle.query_vectors, radius)
        n_res, n_hit = [], []
        for i, rid in enumerate(res["ids"]):
            rid = np.asarray(rid)
            if exclude_self:
                rid = rid[rid != bundle.query_ids[i]]
            n_res.append(len(rid))
            n_hit.append(int((y[rid] == qy[i]).sum()) if len(rid) else 0)
        n_res, n_hit = np.array(n_res), np.array(n_hit)
        frames.append(pd.DataFrame({
            "query_id": bundle.query_ids, "classe": np.array(ws.classes)[qy],
            "condicao": bundle.condition.code, "extrator": bundle.extractor, "protocolo": bundle.protocol,
            "percentil": pct, "raio": radius, "n_resultados": n_res,
            "precisao": np.where(n_res > 0, n_hit / np.maximum(n_res, 1), np.nan),
            "revocacao": n_hit / np.maximum(n_rel, 1),
            "calculos_distancia": np.asarray(res["distance_count"]),
            "leituras_pagina": np.asarray(res["page_reads"]),
            "tempo_s": np.asarray(res["seconds"]),
        }))
        if progress:
            progress((t + 1) / len(percentiles), f"Range {bundle.name}: percentil {pct}")
    return pd.concat(frames, ignore_index=True)


def summarize(per_query: pd.DataFrame, bundles: dict[str, IndexBundle] | None = None,
              k_list: tuple[int, ...] = (5, 10, 20), by_class: bool = True) -> pd.DataFrame:
    """Médias por condição e extrator (macro = média entre classes) e, opcionalmente, por classe."""
    keys = ["condicao", "extrator", "protocolo"]
    metrics = ["AP"] + [f"P@{k}" for k in k_list if f"P@{k}" in per_query] + \
              [f"R@{k}" for k in k_list if f"R@{k}" in per_query] + ["calculos_distancia", "leituras_pagina"]
    rows = []
    for key, g in per_query.groupby(keys, sort=False):
        meta = {k: v for k, v in zip(keys, key)}
        first = g.iloc[0]
        meta.update({"realce": first["realce"], "theta": first["theta"], "origem_theta": first["origem_theta"]})
        for extra in ("perfil", "theta_transferido"):
            if extra in g:
                meta[extra] = first[extra]
        by_cls = g.groupby("classe")[metrics].mean()
        macro = by_cls.mean()
        row = dict(meta, classe="macro", n_consultas=len(g))
        row.update({("mAP" if m == "AP" else m): macro[m] for m in metrics})
        row["tempo_medio_s"] = g["tempo_s"].mean()
        row["tempo_mediano_s"] = g["tempo_s"].median()
        row["exato_frac"] = g["exato"].mean()
        if bundles is not None:
            b = bundles.get(f"{key[0]}_{key[1]}")
            if b is not None:
                row.update({"rho_indice": b.rho, "n_indice": len(b.index_ids),
                            "busca_sequencial_calculos": len(b.index_ids),
                            "altura": b.build.get("height"), "nos": b.build.get("nodes"),
                            "page_size": b.build.get("page_size"),
                            "tempo_construcao_s": b.build.get("build_wall_seconds"),
                            "calculos_construcao": b.build.get("build_distance_count")})
        rows.append(row)
        if by_class:
            for cls, r in by_cls.iterrows():
                crow = dict(meta, classe=cls, n_consultas=int((g["classe"] == cls).sum()))
                crow.update({("mAP" if m == "AP" else m): r[m] for m in metrics})
                rows.append(crow)
    return pd.DataFrame(rows)


def mean_curves(curves: dict, n_classes: int) -> dict:
    """Curvas médias macro (média entre classes das médias por classe)."""
    lab = curves["labels"]
    out = {}
    for key in ("precision_at_k", "pr_11"):
        M = curves[key]
        per_cls = [M[lab == c].mean(axis=0) for c in range(n_classes) if (lab == c).any()]
        out[key] = np.mean(per_cls, axis=0)
    return out
