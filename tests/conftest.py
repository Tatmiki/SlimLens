import cv2
import numpy as np
import pytest


def _texture(rng, kind, size=96):
    if kind == 0:
        z = cv2.GaussianBlur(rng.normal(size=(size, size)), (0, 0), 6)
    elif kind == 1:
        z = cv2.GaussianBlur(rng.normal(size=(size, size)), (0, 0), 1)
    else:
        x = np.arange(size)
        X, Y = np.meshgrid(x, x)
        z = np.sin(0.4 * X) + 0.5 * rng.normal(size=(size, size))
    z = (z - z.mean()) / (z.std() + 1e-9)
    return np.clip(rng.uniform(90, 160) + rng.uniform(20, 40) * z, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def synth_base(tmp_path_factory):
    """Base sintética: 3 classes de textura × 16 imagens, com 2 quase-duplicatas."""
    root = tmp_path_factory.mktemp("base")
    rng = np.random.default_rng(0)
    for k, name in enumerate(["A", "B", "C"]):
        d = root / name
        d.mkdir()
        for i in range(16):
            img = _texture(rng, k)
            cv2.imwrite(str(d / f"{i:02d}.png"), img)
            if i == 0:
                cv2.imwrite(str(d / f"{i:02d}_dup.png"), img)
    return root


@pytest.fixture(scope="session")
def small_config():
    from slimlens.pipeline import load_config

    cfg = load_config()
    cfg["imagem"]["tamanho"] = [64, 64]
    cfg["base"]["subconjunto_balanceado"] = None
    cfg["realces"]["clahe"]["grade_busca"] = {"clip": [1.0, 3.0], "grade": [4, 8]}
    cfg["realces"]["gama"]["grade_busca"] = {"gamma": [0.5, 0.8, 1.4, 2.0]}
    cfg["criterio"]["pares_amostrados_rho"] = 5000
    cfg["n_jobs"] = 1
    return cfg


@pytest.fixture
def gray_image():
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.normal(size=(128, 128)), (0, 0), 3)
    return np.clip(100 + 25 * base / base.std(), 0, 255).astype(np.uint8)
