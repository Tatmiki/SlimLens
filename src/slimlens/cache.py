"""Cache de vetores de características por (realce, θ, extrator, lista de imagens).

Cada entrada é uma matriz ``.npy`` (uma linha por imagem, na ordem da lista).
A chave inclui o hash da lista de imagens e o hash da configuração que altera
os vetores (tamanho, realce na luminância, parâmetros do extrator).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np


def hash_items(items) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(str(it).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", s)


class FeatureCache:
    def __init__(self, root: str | Path | None = "cache"):
        self.root = Path(root) if root else None

    @property
    def enabled(self) -> bool:
        return self.root is not None

    def path(self, method: str, theta: str, extractor: str, list_hash: str, extra: dict) -> Path | None:
        if self.root is None:
            return None
        cfg_hash = hashlib.sha1(json.dumps(extra, sort_keys=True, default=str).encode()).hexdigest()[:10]
        name = f"{_safe(method)}__{_safe(theta)}__{_safe(extractor)}__{cfg_hash}.npy"
        return self.root / list_hash[:16] / name

    def get(self, *key) -> np.ndarray | None:
        p = self.path(*key)
        if p is None or not p.exists():
            return None
        try:
            return np.load(p)
        except (OSError, ValueError):
            return None

    def put(self, arr: np.ndarray, *key) -> None:
        p = self.path(*key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + f".tmp{os.getpid()}.npy")
        np.save(tmp, arr)
        os.replace(tmp, p)

    def clear(self) -> None:
        import shutil

        if self.root is not None and self.root.exists():
            shutil.rmtree(self.root)
