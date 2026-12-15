"""Área de trabalho: base dividida + realce + extração (com cache e paralelismo).

``Workspace`` concentra o que a seleção, o benchmark, o modo experimento e a
interface precisam: os índices de cada parte da divisão, as imagens
pré-processadas e os vetores de características por (realce, θ, extrator).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import dataset as ds
from .cache import FeatureCache, hash_items
from .enhance import build_enhancers, enhance, theta_key, theta_label
from .features import EXTRACTORS, extract, extractor_config

ProgressFn = Callable[[float, str], None]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.json"


def load_config(path: str | Path | None = None) -> dict:
    """Lê a configuração JSON (ou a padrão embutida, se o arquivo não existir)."""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return copy.deepcopy(_FALLBACK_CONFIG)


_FALLBACK_CONFIG = {
    "imagem": {"tamanho": [256, 256], "interpolacao": "area"},
    "base": {"subconjunto_balanceado": 1000, "deduplicacao": True, "hamming_max": 2, "semente": 42},
    "divisao": {"selecao": 0.6, "selecao_valid": 0.25},
    "realces": {
        "clahe": {"grade_busca": {"clip": [1.0, 2.0, 3.0, 4.0], "grade": [4, 8, 16]},
                  "padrao": {"clip": 2.0, "grade": 8}},
        "gama": {"grade_busca": {"gamma": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0]},
                 "padrao": {"gamma": 0.8}},
    },
    "extratores": {
        "haralick": {"niveis": 64, "direcoes": [0, 45, 90, 135], "distancia_glcm": 1},
        "lbp": {"P": 8, "R": 1, "metodo": "nri_uniform"},
        "histograma": {"bins": 64},
        "hsv": {"bins": [8, 4, 4]},
    },
    "extratores_ativos": ["haralick", "lbp"],
    "distancia": "l2",
    "criterio": {"nome": "silhueta", "lambda": 0.0, "pares_amostrados_rho": 200000},
    "indice": {"page_size": "auto", "storage": "memory"},
    "benchmark": {"k_max": 50, "k_destaque": [5, 10, 20], "percentis_raio": [1, 5, 10], "protocolo": "A"},
    "realce_luminancia": "auto",
    "n_jobs": -1,
}


# ---------------------------------------------------------------------------
# Condições experimentais
# ---------------------------------------------------------------------------
@dataclass
class Condition:
    code: str
    method: str
    params: dict = field(default_factory=dict)
    origem: str = "padrao"  # padrao | automatica | manual | perfil
    kind: str = ""  # descrição curta: "sem realce", "padrão", "selecionado"

    @property
    def label(self) -> str:
        base = theta_label(self.method, self.params)
        return f"{self.code} · {base}" + (f" [{self.kind}]" if self.kind else "")

    @property
    def theta(self) -> str:
        return theta_key(self.params)

    def to_dict(self) -> dict:
        return {"codigo": self.code, "realce": self.method, "theta": self.params,
                "origem": self.origem, "tipo": self.kind}


def standard_conditions(config: dict, chosen: dict[str, dict] | None = None) -> list[Condition]:
    """C0..C5 do plano. ``chosen`` = {realce: {"theta": {...}, "origem": ...}}.

    C3 e C5 só entram se houver θ escolhido para CLAHE e gama, respectivamente.
    """
    enh = build_enhancers(config)
    chosen = chosen or {}
    conds = [
        Condition("C0", "nenhum", {}, "padrao", "sem realce"),
        Condition("C1", "he", {}, "padrao", ""),
        Condition("C2", "clahe", dict(enh["clahe"].default_params), "padrao", "padrão"),
    ]
    if "clahe" in chosen:
        conds.append(Condition("C3", "clahe", dict(chosen["clahe"]["theta"]),
                               chosen["clahe"].get("origem", "automatica"), "selecionado"))
    conds.append(Condition("C4", "gama", dict(enh["gama"].default_params), "padrao", "padrão"))
    if "gama" in chosen:
        conds.append(Condition("C5", "gama", dict(chosen["gama"]["theta"]),
                               chosen["gama"].get("origem", "automatica"), "selecionado"))
    return conds


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
def _feat_chunk_arr(imgs, method, params, extractors, cfg, lum):
    enh = build_enhancers(cfg)
    out = {e: [] for e in extractors}
    for img in imgs:
        f = extract(enhance(img, method, params, luminance=lum, enhancers=enh), extractors, cfg)
        for e in extractors:
            out[e].append(f[e])
    return {e: np.vstack(v) for e, v in out.items()}


def _feat_chunk_paths(paths, size, color, method, params, extractors, cfg, lum):
    imgs = [ds.prepare_image(p, size, color) for p in paths]
    return _feat_chunk_arr(imgs, method, params, extractors, cfg, lum)


def _load_chunk(paths, size, color):
    return np.stack([ds.prepare_image(p, size, color) for p in paths])


class Workspace:
    """Base dividida pronta para realce/extração."""

    def __init__(self, root: str | Path, data: pd.DataFrame, config: dict, *, base_info: dict,
                 color: bool = False, luminance: bool = True, cache_dir: str | Path | None = "cache",
                 n_jobs: int | None = None, memory_budget_gb: float = 2.5):
        self.root = Path(root).expanduser()
        self.data = data.reset_index(drop=True)
        self.config = config
        self.base_info = base_info
        self.color = bool(color)
        self.luminance = bool(luminance)
        self.cache = FeatureCache(cache_dir)
        self.n_jobs = int(n_jobs if n_jobs is not None else config.get("n_jobs", -1))
        self.size = tuple(int(v) for v in config.get("imagem", {}).get("tamanho", (256, 256)))
        self.classes = sorted(self.data["label"].unique())
        self.class_index = {c: i for i, c in enumerate(self.classes)}
        self.y = self.data["label"].map(self.class_index).to_numpy(np.int64)
        self._mem: dict[tuple, np.ndarray] = {}
        ch = 3 if self.color else 1
        nbytes = len(self.data) * self.size[0] * self.size[1] * ch
        self._store: np.ndarray | None = None
        self._loaded = np.zeros(len(self.data), dtype=bool)
        self._use_store = nbytes <= memory_budget_gb * 1e9

    # -- construção ---------------------------------------------------------
    @classmethod
    def create(cls, root: str | Path, config: dict, *, per_class: int | None = None, dedup: bool | None = None,
               seed: int | None = None, split_df: pd.DataFrame | None = None,
               luminance: bool | str | None = None, cache_dir: str | Path | None = "cache",
               n_jobs: int | None = None, progress: ProgressFn | None = None) -> "Workspace":
        """Varre a base e monta a divisão (nova, ou a de ``split_df`` de um perfil)."""
        root = Path(root).expanduser()
        bcfg = config.get("base", {})
        dcfg = config.get("divisao", {})
        per_class = bcfg.get("subconjunto_balanceado") if per_class is None else per_class
        dedup = bcfg.get("deduplicacao", True) if dedup is None else dedup
        seed = int(bcfg.get("semente", 42) if seed is None else seed)
        n_jobs = int(config.get("n_jobs", -1) if n_jobs is None else n_jobs)

        scanned = ds.scan_folder(root)
        if split_df is not None:
            data = ds.apply_split(scanned, split_df)
        else:
            data = ds.prepare_dataset(root, per_class=per_class or None, dedup=dedup,
                                      hamming_max=int(bcfg.get("hamming_max", 2)), seed=seed,
                                      selection=float(dcfg.get("selecao", 0.6)),
                                      selection_valid=float(dcfg.get("selecao_valid", 0.25)),
                                      n_jobs=n_jobs, scanned=scanned, progress=progress)
        color = ds.detect_color_dataset(root, scanned)
        lum_cfg = config.get("realce_luminancia", "auto") if luminance is None else luminance
        lum = True if lum_cfg == "auto" else bool(lum_cfg)
        size = config.get("imagem", {}).get("tamanho", [256, 256])
        base_info = {
            "caminho": str(root),
            "classes": sorted(scanned["label"].unique().tolist()),
            "n_imagens_base": int(len(scanned)),
            "n_imagens": int(len(data)),
            "hash_lista_arquivos": ds.file_list_hash(scanned),
            "redimensionamento": [int(size[0]), int(size[1])],
            "subconjunto_balanceado": int(per_class) if per_class else None,
            "deduplicacao": bool(dedup),
            "semente": seed,
            "selecao": float(dcfg.get("selecao", 0.6)),
            "selecao_valid": float(dcfg.get("selecao_valid", 0.25)),
            "divisao_do_perfil": split_df is not None,
            "colorida": bool(color),
            "realce_luminancia": bool(lum),
        }
        return cls(root, data, config, base_info=base_info, color=color, luminance=lum,
                   cache_dir=cache_dir, n_jobs=n_jobs)

    # -- partes --------------------------------------------------------------
    def indices(self, part: str) -> np.ndarray:
        p = self.data["parte"]
        if part in ds.PARTS:
            mask = p == part
        elif part == "selecao":
            mask = p.isin(["selecao_treino", "selecao_valid"])
        elif part == "todas":
            mask = pd.Series(True, index=p.index)
        else:
            raise ValueError(f"parte desconhecida: {part}")
        return np.flatnonzero(mask.to_numpy())

    def split_summary(self) -> pd.DataFrame:
        t = pd.crosstab(self.data["label"], self.data["parte"])
        t = t.reindex(columns=[c for c in ds.PARTS if c in t.columns])
        t["total"] = t.sum(axis=1)
        t.loc["total"] = t.sum(axis=0)
        return t

    def path(self, i: int) -> Path:
        return self.root / self.data["rel_path"].iloc[int(i)]

    # -- imagens -------------------------------------------------------------
    def _alloc_store(self):
        if self._store is None:
            shape = (len(self.data), self.size[1], self.size[0]) + ((3,) if self.color else ())
            self._store = np.zeros(shape, dtype=np.uint8)

    def ensure_loaded(self, idx: np.ndarray, progress: ProgressFn | None = None) -> None:
        if not self._use_store:
            return
        from joblib import Parallel, delayed

        self._alloc_store()
        idx = np.asarray(idx)
        todo = idx[~self._loaded[idx]]
        if len(todo) == 0:
            return
        chunks = np.array_split(todo, max(1, min(len(todo), 64)))
        paths = [str(self.path(i)) for i in todo]
        pos = np.cumsum([0] + [len(c) for c in chunks])
        gen = Parallel(n_jobs=self.n_jobs, return_as="generator")(
            delayed(_load_chunk)(paths[pos[k]:pos[k + 1]], self.size, self.color) for k in range(len(chunks)))
        for k, arr in enumerate(gen):
            self._store[chunks[k]] = arr
            self._loaded[chunks[k]] = True
            if progress:
                progress((k + 1) / len(chunks), f"Lendo imagens ({pos[k + 1]}/{len(todo)})")

    def image(self, i: int) -> np.ndarray:
        """Imagem pré-processada (cinza ou BGR, redimensionada), sem realce."""
        i = int(i)
        if self._use_store and self._loaded[i]:
            return self._store[i]
        return ds.prepare_image(self.path(i), self.size, self.color)

    def enhanced(self, i: int, method: str, params: dict | None) -> np.ndarray:
        return enhance(self.image(i), method, params, luminance=self.luminance,
                       enhancers=build_enhancers(self.config))

    def prepare_external(self, data: bytes) -> np.ndarray:
        """Pré-processa uma imagem enviada pelo usuário (mesmo pipeline da base)."""
        return ds.prepare_array(ds.decode_image(data), self.size, self.color)

    def features_of(self, img: np.ndarray, method: str, params: dict | None, extractors: list[str]) -> dict:
        enh = enhance(img, method, params, luminance=self.luminance, enhancers=build_enhancers(self.config))
        return extract(enh, extractors, self.config)

    # -- características ------------------------------------------------------
    def _extra(self, extractor: str) -> dict:
        return {"size": list(self.size), "color": self.color, "lum": self.luminance,
                "cfg": extractor_config(self.config, extractor), "v": 1}

    def features(self, method: str, params: dict | None, extractors: list[str], part: str | np.ndarray,
                 progress: ProgressFn | None = None) -> dict[str, np.ndarray]:
        """Vetores (não normalizados) de ``part`` para o realce (method, params)."""
        idx = self.indices(part) if isinstance(part, str) else np.asarray(part)
        rel = self.data["rel_path"].to_numpy()[idx]
        sizes = self.data["file_size"].to_numpy()[idx]
        list_hash = hash_items(f"{r}\t{s}" for r, s in zip(rel, sizes))
        th = theta_key(params)
        out: dict[str, np.ndarray] = {}
        missing = []
        for e in extractors:
            mkey = (method, th, e, list_hash)
            if mkey in self._mem:
                out[e] = self._mem[mkey]
                continue
            arr = self.cache.get(method, th, e, list_hash, self._extra(e))
            if arr is not None and arr.shape[0] == len(idx):
                out[e] = self._mem[mkey] = arr
            else:
                missing.append(e)
        if missing:
            comp = self._compute(idx, method, params or {}, missing, progress)
            for e in missing:
                self.cache.put(comp[e], method, th, e, list_hash, self._extra(e))
                out[e] = self._mem[(method, th, e, list_hash)] = comp[e]
        elif progress:
            progress(1.0, "Vetores em cache")
        return {e: out[e] for e in extractors}

    def _compute(self, idx, method, params, extractors, progress):
        from joblib import Parallel, cpu_count, delayed

        n = len(idx)
        workers = cpu_count() if self.n_jobs < 0 else max(1, self.n_jobs)
        n_chunks = max(1, min(n, workers * 4))
        chunks = np.array_split(np.arange(n), n_chunks)
        label = theta_label(method, params)
        if self._use_store:
            self.ensure_loaded(idx, (lambda f, m: progress(0.3 * f, m)) if progress else None)
            imgs = self._store[idx]
            tasks = (delayed(_feat_chunk_arr)(imgs[c[0]:c[-1] + 1], method, params, extractors,
                                              self.config, self.luminance) for c in chunks if len(c))
            base = 0.3
        else:
            paths = [str(self.path(i)) for i in idx]
            tasks = (delayed(_feat_chunk_paths)(paths[c[0]:c[-1] + 1], self.size, self.color, method, params,
                                                extractors, self.config, self.luminance) for c in chunks if len(c))
            base = 0.0
        parts = {e: [] for e in extractors}
        done = 0
        for k, res in enumerate(Parallel(n_jobs=self.n_jobs, return_as="generator")(tasks)):
            for e in extractors:
                parts[e].append(res[e])
            done += len(next(iter(res.values())))
            if progress:
                progress(base + (1 - base) * done / n, f"{label}: extraindo ({done}/{n})")
        return {e: np.vstack(v) for e, v in parts.items()}

    # -- utilidades -----------------------------------------------------------
    def labels(self, idx: np.ndarray) -> np.ndarray:
        return self.y[np.asarray(idx)]

    def extractor_dims(self, extractors: list[str]) -> dict[str, int]:
        return {e: EXTRACTORS[e].dim(extractor_config(self.config, e)) for e in extractors}
