"""Wrapper Python sobre o módulo C++ ``_slimtree`` (Slim-Tree da Arboretum).

``SlimTreeIndex`` constrói a árvore e expõe k-NN e range (unitários e em lote),
com contadores de cálculos de distância e de leituras de página.
``SequentialIndex`` tem a mesma interface em NumPy: é a referência exata
(busca sequencial: cálculos de distância = tamanho do índice).
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from ._slimtree import SlimTree as _CSlimTree

    HAVE_SLIMTREE = True
    _IMPORT_ERROR = None
except ImportError as exc:  # módulo ainda não compilado
    _CSlimTree = None
    HAVE_SLIMTREE = False
    _IMPORT_ERROR = exc


def auto_page_size(dim: int, min_entries: int = 6, base: int = 4096) -> int:
    """Menor potência de 2 (≥ ``base``) em que cabem ``min_entries`` objetos por nó."""
    obj = 4 + 8 * dim + 32  # id + vetor + sobrecarga da entrada no nó
    size = base
    while size < obj * min_entries + 64:
        size *= 2
    return size


def _distances(X: np.ndarray, q: np.ndarray, metric: str) -> np.ndarray:
    diff = X - q
    if metric == "l1":
        return np.abs(diff).sum(axis=1)
    return np.sqrt(np.einsum("ij,ij->i", diff, diff))


class SlimTreeIndex:
    def __init__(self, dim: int, metric: str = "l2", page_size: int | str = "auto",
                 storage: str = "memory", path: str | Path | None = None):
        if not HAVE_SLIMTREE:
            raise ImportError(
                "Módulo _slimtree não compilado. Rode `pip install -e .` (requer python3-dev, "
                f"CMake e g++). Erro original: {_IMPORT_ERROR}")
        self.dim = int(dim)
        self.metric = metric
        self.page_size = auto_page_size(dim) if page_size in (None, "auto") else int(page_size)
        self.storage = storage
        self._tmpdir = None
        if storage == "disk" and path is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="slimlens_")
            path = os.path.join(self._tmpdir.name, "slimtree.dat")
        self.path = str(path) if path else ""
        self._tree = _CSlimTree(self.dim, self.page_size, metric, storage, self.path)
        self.n = 0

    def build(self, vectors: np.ndarray, ids: np.ndarray) -> "SlimTreeIndex":
        X = np.ascontiguousarray(vectors, dtype=np.float64)
        self._tree.add(X, np.ascontiguousarray(ids, dtype=np.int32))
        self.n += len(X)
        return self

    def knn(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self._tree.knn(np.ascontiguousarray(query, dtype=np.float64), int(k))

    def range(self, query: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
        return self._tree.range(np.ascontiguousarray(query, dtype=np.float64), float(radius))

    def knn_batch(self, queries: np.ndarray, k: int) -> dict:
        return self._tree.knn_batch(np.ascontiguousarray(queries, dtype=np.float64), int(k))

    def range_batch(self, queries: np.ndarray, radius: float) -> dict:
        return self._tree.range_batch(np.ascontiguousarray(queries, dtype=np.float64), float(radius))

    def reset_stats(self) -> None:
        self._tree.reset_stats()

    def stats(self) -> dict:
        return dict(self._tree.stats())

    def __len__(self) -> int:
        return self.n

    def close(self) -> None:
        self._tree = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


class SequentialIndex:
    """Busca sequencial exata em NumPy (referência e plano B sem o módulo C++)."""

    def __init__(self, dim: int, metric: str = "l2", **_):
        self.dim = int(dim)
        self.metric = metric
        self.X = np.zeros((0, dim))
        self.ids = np.zeros(0, dtype=np.int32)
        self._count = 0
        self._build_seconds = 0.0

    def build(self, vectors: np.ndarray, ids: np.ndarray) -> "SequentialIndex":
        t0 = time.perf_counter()
        self.X = np.vstack([self.X, np.asarray(vectors, dtype=np.float64)])
        self.ids = np.concatenate([self.ids, np.asarray(ids, dtype=np.int32)])
        self._build_seconds += time.perf_counter() - t0
        return self

    def _rank(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = _distances(self.X, np.asarray(q, dtype=np.float64), self.metric)
        self._count += len(d)
        return d, np.argsort(d, kind="stable")

    def knn(self, query, k):
        d, order = self._rank(query)
        o = order[:k]
        return self.ids[o], d[o]

    def range(self, query, radius):
        d, order = self._rank(query)
        o = order[d[order] <= radius]
        return self.ids[o], d[o]

    def knn_batch(self, queries, k):
        n = len(queries)
        ids = np.full((n, k), -1, np.int32)
        dists = np.full((n, k), np.inf)
        secs = np.zeros(n)
        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            a, b = self.knn(q, k)
            secs[i] = time.perf_counter() - t0
            ids[i, :len(a)], dists[i, :len(b)] = a, b
        return {"ids": ids, "dists": dists, "distance_count": np.full(n, len(self.X), np.int64),
                "page_reads": np.zeros(n, np.int64), "seconds": secs}

    def range_batch(self, queries, radius):
        res = {"ids": [], "dists": [], "seconds": []}
        for q in queries:
            t0 = time.perf_counter()
            a, b = self.range(q, radius)
            res["seconds"].append(time.perf_counter() - t0)
            res["ids"].append(a)
            res["dists"].append(b)
        n = len(queries)
        res["seconds"] = np.array(res["seconds"])
        res["distance_count"] = np.full(n, len(self.X), np.int64)
        res["page_reads"] = np.zeros(n, np.int64)
        return res

    def reset_stats(self):
        self._count = 0

    def stats(self) -> dict:
        return {"distance_count": self._count, "disk_reads": 0, "height": 1, "nodes": 1,
                "objects": len(self.X), "dim": self.dim, "metric": self.metric, "storage": "numpy",
                "build_seconds": self._build_seconds, "build_distance_count": 0}

    def __len__(self):
        return len(self.X)

    def close(self):
        pass


def make_index(dim: int, metric: str = "l2", kind: str = "slimtree", **kw):
    if kind == "slimtree":
        return SlimTreeIndex(dim, metric, **kw)
    if kind in ("sequencial", "sequential"):
        return SequentialIndex(dim, metric)
    raise ValueError(f"tipo de índice desconhecido: {kind}")
