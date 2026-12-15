import numpy as np
import pandas as pd

from slimlens import dataset as ds


def test_scan_and_hash(synth_base):
    df = ds.scan_folder(synth_base)
    assert set(df["label"]) == {"A", "B", "C"} and len(df) == 51
    h = ds.file_list_hash(df)
    assert h == ds.file_list_hash(df.sample(frac=1, random_state=0))  # independe da ordem
    df2 = df.copy()
    df2.loc[0, "file_size"] += 1
    assert ds.file_list_hash(df2) != h


def test_near_duplicates_grouped(synth_base):
    df = ds.scan_folder(synth_base)
    groups = ds.group_near_duplicates(ds.compute_phashes(synth_base, df["rel_path"], n_jobs=1))
    g = pd.Series(groups, index=df["rel_path"])
    for c in "ABC":
        assert g[f"{c}/00.png"] == g[f"{c}/00_dup.png"]
    assert g.nunique() <= len(df) - 3


def test_split_no_group_leak_and_stratified():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"rel_path": [f"x{i}" for i in range(n)], "label": rng.choice(list("abcd"), n),
                       "file_size": 1})
    df["grupo"] = np.arange(n) // 2  # pares de quase-duplicatas
    df["label"] = df.groupby("grupo")["label"].transform("first")
    out = ds.split_dataset(df, seed=1, selection=0.6, selection_valid=0.25)
    assert (out.groupby("grupo")["parte"].nunique() == 1).all()
    frac = out["parte"].value_counts(normalize=True)
    assert abs(frac["teste"] - 0.4) < 0.03
    assert abs(frac["selecao_valid"] - 0.15) < 0.03
    by_cls = pd.crosstab(out["label"], out["parte"], normalize="index")
    assert (by_cls["teste"].sub(0.4).abs() < 0.08).all()
    # determinística dada a semente
    assert out["parte"].equals(ds.split_dataset(df, seed=1)["parte"])


def test_balanced_subset():
    df = pd.DataFrame({"rel_path": [f"{i}" for i in range(30)], "label": ["a"] * 20 + ["b"] * 10, "file_size": 1})
    sub = ds.balanced_subset(df, 8, seed=0)
    assert sub["label"].value_counts().to_dict() == {"a": 8, "b": 8}


def test_prepare_image_gray_and_16bit(tmp_path):
    import cv2

    img16 = (np.arange(100 * 80, dtype=np.uint16).reshape(80, 100) * 8)
    cv2.imwrite(str(tmp_path / "a.png"), img16)
    out = ds.prepare_image(tmp_path / "a.png", (64, 64))
    assert out.shape == (64, 64) and out.dtype == np.uint8
    rgba = np.zeros((50, 50, 4), np.uint8)
    rgba[..., 2] = 200
    cv2.imwrite(str(tmp_path / "b.png"), rgba)
    assert ds.prepare_image(tmp_path / "b.png", (32, 32), color=True).shape == (32, 32, 3)
    assert not ds.is_color_image(np.dstack([out] * 3))
