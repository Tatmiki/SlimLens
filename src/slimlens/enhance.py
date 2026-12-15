"""Realces de contraste com interface comum: Nenhum, HE, CLAHE e Gama.

Regra: θ é global (fixo para toda a base) e não depende do rótulo da imagem.
A mesma transformação é aplicada a qualquer imagem de consulta.

Para bases coloridas, o realce é aplicado só no canal L (espaço Lab) e a imagem
volta para BGR ("realce na luminância").
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np


class Enhancer(Protocol):
    name: str
    label: str
    param_grid: list[dict]  # vazio para métodos sem parâmetros
    default_params: dict

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray: ...


@dataclass
class Identity:
    name: str = "nenhum"
    label: str = "Sem realce"
    param_grid: list[dict] = field(default_factory=list)
    default_params: dict = field(default_factory=dict)

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        return img.copy()


@dataclass
class HistogramEqualization:
    name: str = "he"
    label: str = "HE"
    param_grid: list[dict] = field(default_factory=list)
    default_params: dict = field(default_factory=dict)

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        return cv2.equalizeHist(img)


@dataclass
class CLAHE:
    clips: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    grids: tuple[int, ...] = (4, 8, 16)
    default_params: dict = field(default_factory=lambda: {"clip": 2.0, "grade": 8})
    name: str = "clahe"
    label: str = "CLAHE"

    @property
    def param_grid(self) -> list[dict]:
        return [{"clip": float(c), "grade": int(g)} for c, g in itertools.product(self.clips, self.grids)]

    def apply(self, img: np.ndarray, clip: float = 2.0, grade: int = 8, **_: Any) -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grade), int(grade)))
        return clahe.apply(img)


@dataclass
class Gamma:
    gammas: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0)
    default_params: dict = field(default_factory=lambda: {"gamma": 0.8})
    name: str = "gama"
    label: str = "Gama"

    @property
    def param_grid(self) -> list[dict]:
        return [{"gamma": float(g)} for g in self.gammas]

    def apply(self, img: np.ndarray, gamma: float = 1.0, **_: Any) -> np.ndarray:
        if float(gamma) == 1.0:
            return img.copy()
        from skimage.exposure import adjust_gamma

        return adjust_gamma(img, gamma=float(gamma))


def build_enhancers(config: dict | None = None) -> dict[str, Enhancer]:
    """Instancia os realces com as grades e os padrões da configuração."""
    cfg = (config or {}).get("realces", {})
    clahe_cfg = cfg.get("clahe", {})
    gama_cfg = cfg.get("gama", {})
    clahe = CLAHE(
        clips=tuple(clahe_cfg.get("grade_busca", {}).get("clip", CLAHE.clips)),
        grids=tuple(clahe_cfg.get("grade_busca", {}).get("grade", CLAHE.grids)),
        default_params=dict(clahe_cfg.get("padrao", {"clip": 2.0, "grade": 8})),
    )
    gama = Gamma(
        gammas=tuple(gama_cfg.get("grade_busca", {}).get("gamma", Gamma.gammas)),
        default_params=dict(gama_cfg.get("padrao", {"gamma": 0.8})),
    )
    return {"nenhum": Identity(), "he": HistogramEqualization(), "clahe": clahe, "gama": gama}


DEFAULT_ENHANCERS = build_enhancers()
PARAMETRIC = ("clahe", "gama")


def enhance(img: np.ndarray, method: str, params: dict | None = None, *, luminance: bool = True,
            enhancers: dict[str, Enhancer] | None = None) -> np.ndarray:
    """Aplica o realce ``method`` com parâmetros ``params``.

    Imagens 2-D (cinza) são realçadas diretamente. Imagens BGR são realçadas no
    canal L do espaço Lab (``luminance=True``) ou canal a canal (``False``,
    não recomendado: distorce as cores).
    """
    enh = (enhancers or DEFAULT_ENHANCERS)[method]
    params = params or {}
    if img.ndim == 2:
        return enh.apply(img, **params)
    if luminance:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = enh.apply(np.ascontiguousarray(lab[:, :, 0]), **params)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return np.dstack([enh.apply(np.ascontiguousarray(img[:, :, c]), **params) for c in range(3)])


def theta_key(params: dict | None) -> str:
    """Representação canônica de θ (usada em nomes de cache e CSVs)."""
    if not params:
        return "-"
    return ",".join(f"{k}={_fmt(v)}" for k, v in sorted(params.items()))


def theta_from_key(key: str) -> dict:
    if key in ("", "-"):
        return {}
    out = {}
    for part in key.split(","):
        k, v = part.split("=")
        out[k] = int(v) if k == "grade" else float(v)
    return out


def theta_label(method: str, params: dict | None) -> str:
    """Rótulo legível: "CLAHE (clip 2, 8×8)", "Gama (γ = 0,8)"."""
    params = params or {}
    if method == "clahe":
        return f"CLAHE (clip {_fmt(params.get('clip'))}, {params.get('grade')}×{params.get('grade')})"
    if method == "gama":
        return f"Gama (γ = {_fmt(params.get('gamma')).replace('.', ',')})"
    return DEFAULT_ENHANCERS[method].label


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def params_json(params: dict | None) -> str:
    return json.dumps(params or {}, sort_keys=True)
