"""Extratores de características e normalização z-score.

Extratores:
  haralick    13 características de Haralick × 4 direções (0°, 45°, 90°, 135°),
              distância 1, imagem quantizada em 64 níveis → 52 dimensões
  lbp         histograma do LBP uniforme não invariante à rotação (P=8, R=1) → 59
  histograma  histograma de níveis de cinza (64 bins, normalizado) → 64
  hsv         histograma de cor HSV 8×4×4 (bases coloridas) → 128

Para imagens coloridas, os extratores de textura e o histograma de cinza usam o
canal L (Lab); o histograma HSV usa a imagem BGR.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler


def luminance(img: np.ndarray) -> np.ndarray:
    """Canal usado pelos extratores de textura: a própria imagem (cinza) ou L do Lab."""
    if img.ndim == 2:
        return img
    return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0])


def haralick_features(img: np.ndarray, levels: int = 64, distance: int = 1) -> np.ndarray:
    import mahotas

    gray = luminance(img)
    q = ((gray.astype(np.uint16) * int(levels)) >> 8).astype(np.uint8)
    h = mahotas.features.haralick(q, distance=int(distance), return_mean=False)  # (4, 13)
    return np.nan_to_num(h.reshape(-1).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def lbp_features(img: np.ndarray, P: int = 8, R: float = 1, method: str = "nri_uniform") -> np.ndarray:
    from skimage.feature import local_binary_pattern

    gray = luminance(img)
    codes = local_binary_pattern(gray, P=int(P), R=float(R), method=method)
    n_bins = lbp_dim(P, method)
    hist, _ = np.histogram(codes, bins=n_bins, range=(0, n_bins))
    return hist.astype(np.float64) / max(1, codes.size)


def lbp_dim(P: int = 8, method: str = "nri_uniform") -> int:
    if method == "nri_uniform":
        return P * (P - 1) + 3
    if method == "uniform":
        return P + 2
    return 2 ** P


def gray_histogram(img: np.ndarray, bins: int = 64) -> np.ndarray:
    gray = luminance(img)
    hist, _ = np.histogram(gray, bins=int(bins), range=(0, 256))
    return hist.astype(np.float64) / max(1, gray.size)


def hsv_histogram(img: np.ndarray, bins: tuple[int, int, int] = (8, 4, 4)) -> np.ndarray:
    bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(map(int, bins)), [0, 180, 0, 256, 0, 256])
    hist = hist.reshape(-1).astype(np.float64)
    return hist / max(1.0, hist.sum())


@dataclass(frozen=True)
class Extractor:
    name: str
    label: str
    fn: Callable[..., np.ndarray]
    dim_fn: Callable[[dict], int]
    color_only: bool = False

    def __call__(self, img: np.ndarray, cfg: dict | None = None) -> np.ndarray:
        return self.fn(img, **_kwargs(self.name, cfg or {}))

    def dim(self, cfg: dict | None = None) -> int:
        return self.dim_fn(cfg or {})


def _kwargs(name: str, cfg: dict) -> dict:
    if name == "haralick":
        return {"levels": cfg.get("niveis", 64), "distance": cfg.get("distancia_glcm", 1)}
    if name == "lbp":
        return {"P": cfg.get("P", 8), "R": cfg.get("R", 1), "method": cfg.get("metodo", "nri_uniform")}
    if name == "histograma":
        return {"bins": cfg.get("bins", 64)}
    if name == "hsv":
        return {"bins": tuple(cfg.get("bins", (8, 4, 4)))}
    raise KeyError(name)


EXTRACTORS: dict[str, Extractor] = {
    "haralick": Extractor("haralick", "Haralick", haralick_features, lambda c: 52),
    "lbp": Extractor("lbp", "LBP uniforme", lbp_features,
                     lambda c: lbp_dim(c.get("P", 8), c.get("metodo", "nri_uniform"))),
    "histograma": Extractor("histograma", "Histograma de cinza", gray_histogram, lambda c: int(c.get("bins", 64))),
    "hsv": Extractor("hsv", "Histograma HSV", hsv_histogram,
                     lambda c: int(np.prod(c.get("bins", (8, 4, 4)))), color_only=True),
}


def extractor_config(config: dict, name: str) -> dict:
    return dict((config or {}).get("extratores", {}).get(name, {}))


def extract(img: np.ndarray, names: list[str], config: dict | None = None) -> dict[str, np.ndarray]:
    """Extrai vários descritores da mesma imagem (já realçada)."""
    return {n: EXTRACTORS[n](img, extractor_config(config or {}, n)) for n in names}


# ---------------------------------------------------------------------------
# Normalização
# ---------------------------------------------------------------------------
def fit_scaler(X: np.ndarray) -> StandardScaler:
    """z-score por dimensão. Ajustar só no conjunto que constrói o índice."""
    return StandardScaler().fit(np.asarray(X, dtype=np.float64))


def save_scaler(scaler: StandardScaler, path: str | Path) -> None:
    np.savez(path, mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_,
             n_samples=np.asarray(scaler.n_samples_seen_))


def load_scaler(path: str | Path) -> StandardScaler:
    data = np.load(path)
    s = StandardScaler()
    s.mean_ = data["mean"]
    s.scale_ = data["scale"]
    s.var_ = data["var"] if "var" in data else data["scale"] ** 2
    s.n_features_in_ = s.mean_.shape[0]
    s.n_samples_seen_ = int(data["n_samples"]) if "n_samples" in data else 0
    return s


def scalers_equal(a: StandardScaler, b: StandardScaler) -> bool:
    return np.allclose(a.mean_, b.mean_) and np.allclose(a.scale_, b.scale_)
