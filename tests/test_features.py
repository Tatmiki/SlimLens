import numpy as np

from slimlens.enhance import enhance
from slimlens.features import (EXTRACTORS, extract, fit_scaler, haralick_features, lbp_features, load_scaler,
                               save_scaler, scalers_equal)


def test_dimensions(gray_image):
    f = extract(gray_image, ["haralick", "lbp", "histograma", "hsv"])
    assert f["haralick"].shape == (52,)
    assert f["lbp"].shape == (59,)
    assert f["histograma"].shape == (64,)
    assert f["hsv"].shape == (128,)
    for name, v in f.items():
        assert v.shape[0] == EXTRACTORS[name].dim()
        assert np.all(np.isfinite(v))


def test_histograms_normalized(gray_image):
    assert np.isclose(lbp_features(gray_image).sum(), 1.0)
    assert np.isclose(extract(gray_image, ["histograma"])["histograma"].sum(), 1.0)


def test_lbp_nearly_invariant_to_gamma(gray_image):
    a = lbp_features(gray_image)
    b = lbp_features(enhance(gray_image, "gama", {"gamma": 0.7}))
    h_a = haralick_features(gray_image)
    h_b = haralick_features(enhance(gray_image, "gama", {"gamma": 0.7}))
    lbp_change = np.abs(a - b).sum()  # distância L1 entre histogramas (máx. 2)
    assert lbp_change < 0.1
    # Haralick muda bem mais (relativamente) que o LBP
    assert np.linalg.norm(h_a - h_b) / np.linalg.norm(h_a) > lbp_change / 2


def test_constant_image_has_finite_features():
    img = np.full((64, 64), 128, np.uint8)
    assert np.all(np.isfinite(haralick_features(img)))


def test_scaler_roundtrip(tmp_path):
    X = np.random.default_rng(0).normal(3, 2, size=(50, 7))
    X[:, 0] = 1.0  # dimensão constante
    s = fit_scaler(X)
    save_scaler(s, tmp_path / "s.npz")
    s2 = load_scaler(tmp_path / "s.npz")
    assert scalers_equal(s, s2)
    assert np.allclose(s.transform(X), s2.transform(X))
    assert np.all(np.isfinite(s2.transform(X)))
