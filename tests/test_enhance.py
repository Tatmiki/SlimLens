import numpy as np
import pytest

from slimlens.enhance import (DEFAULT_ENHANCERS, build_enhancers, enhance, theta_from_key, theta_key,
                              theta_label)


@pytest.mark.parametrize("method,params", [("nenhum", {}), ("he", {}), ("clahe", {"clip": 2.0, "grade": 8}),
                                           ("gama", {"gamma": 0.7})])
def test_output_uint8_same_shape(gray_image, method, params):
    out = enhance(gray_image, method, params)
    assert out.dtype == np.uint8 and out.shape == gray_image.shape


def test_he_cdf_approximately_linear(gray_image):
    out = enhance(gray_image, "he")
    cdf = np.cumsum(np.bincount(out.ravel(), minlength=256)) / out.size
    ideal = np.linspace(0, 1, 256)
    used = (out.min() <= np.arange(256)) & (np.arange(256) <= out.max())
    assert np.max(np.abs(cdf[used] - ideal[used])) < 0.08


def test_gamma_one_is_identity(gray_image):
    assert np.array_equal(enhance(gray_image, "gama", {"gamma": 1.0}), gray_image)


def test_gamma_direction(gray_image):
    assert enhance(gray_image, "gama", {"gamma": 0.5}).mean() > gray_image.mean()
    assert enhance(gray_image, "gama", {"gamma": 2.0}).mean() < gray_image.mean()


def test_color_luminance_preserves_shape_and_hue(gray_image):
    color = np.dstack([gray_image, (gray_image * 0.6).astype(np.uint8), (gray_image * 0.3).astype(np.uint8)])
    out = enhance(color, "clahe", {"clip": 3.0, "grade": 8}, luminance=True)
    assert out.shape == color.shape and out.dtype == np.uint8
    # canal B continua dominante (as cores não foram trocadas)
    assert out[..., 0].mean() > out[..., 2].mean()


def test_grids_have_12_combinations():
    enh = build_enhancers()
    assert len(enh["clahe"].param_grid) == 12
    assert len(enh["gama"].param_grid) == 12
    assert DEFAULT_ENHANCERS["clahe"].default_params == {"clip": 2.0, "grade": 8}


def test_theta_key_roundtrip():
    for p in ({"clip": 3.0, "grade": 16}, {"gamma": 1.25}, {}):
        assert theta_from_key(theta_key(p)) == p
    assert theta_label("clahe", {"clip": 2.0, "grade": 8}) == "CLAHE (clip 2, 8×8)"
