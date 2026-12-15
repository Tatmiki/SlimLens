import json

import numpy as np
import pytest

from slimlens.features import extractor_config, fit_scaler, scalers_equal
from slimlens.pipeline import Workspace
from slimlens.profiles import (AMARELO, VERDE, VERMELHO, check_compatibility, inspect_profile, list_profiles,
                               load_profile, save_profile, theta_transferred)
from slimlens.selection import run_selection


@pytest.fixture(scope="module")
def saved(synth_base, small_config, tmp_path_factory):
    ws = Workspace.create(synth_base, small_config, cache_dir=None, n_jobs=1)
    res = run_selection(ws, ["haralick"])["haralick"]
    scalers = {m: fit_scaler(ws.features(m, info["theta"], ["haralick"], "selecao")["haralick"])
               for m, info in res.chosen.items()}
    path = tmp_path_factory.mktemp("profiles") / "p1"
    save_profile(path, ws.base_info, ws.data, {"nome": "haralick", **extractor_config(ws.config, "haralick")},
                 res.criterion, res, scalers, name="p1")
    return ws, res, scalers, path


def _cfg(ws, extractor="haralick", **extra):
    c = {"extrator": {"nome": extractor, **extractor_config(ws.config, extractor)},
         "redimensionamento": ws.base_info["redimensionamento"], "realce_luminancia": ws.base_info["realce_luminancia"]}
    c.update(extra)
    return c


def test_roundtrip_theta_split_scaler(saved):
    ws, res, scalers, path = saved
    prof = load_profile(path)
    for m in res.chosen:
        assert prof.realces[m]["theta"] == res.chosen[m]["theta"]
        assert scalers_equal(prof.scalers[m], scalers[m])
    assert prof.split[["rel_path", "parte"]].equals(ws.data[["rel_path", "parte"]])
    assert [p.nome for p in list_profiles(path.parent)] == ["p1"]


def test_vectors_with_loaded_profile_identical(saved, synth_base, small_config):
    ws, res, scalers, path = saved
    prof = load_profile(path)
    ws2 = Workspace.create(synth_base, small_config, split_df=prof.split, cache_dir=None, n_jobs=1)
    m = "clahe"
    a = scalers[m].transform(ws.features(m, res.chosen[m]["theta"], ["haralick"], "teste")["haralick"])
    b = prof.scalers[m].transform(ws2.features(m, prof.realces[m]["theta"], ["haralick"], "teste")["haralick"])
    assert np.array_equal(a, b)


def test_green(saved):
    ws, _, _, path = saved
    level, msgs = check_compatibility(load_profile(path), ws.base_info, _cfg(ws))
    assert level == VERDE and msgs
    assert not theta_transferred(load_profile(path), ws.base_info, _cfg(ws))


def test_yellow_other_extractor(saved):
    ws, _, _, path = saved
    prof = load_profile(path)
    level, _ = check_compatibility(prof, ws.base_info, _cfg(ws, "lbp"))
    assert level == AMARELO and theta_transferred(prof, ws.base_info, _cfg(ws, "lbp"))


def test_yellow_other_preprocessing(saved):
    ws, _, _, path = saved
    level, _ = check_compatibility(load_profile(path), ws.base_info, _cfg(ws, redimensionamento=[128, 128]))
    assert level == AMARELO


def test_yellow_changed_base(saved):
    ws, _, _, path = saved
    info = dict(ws.base_info, hash_lista_arquivos="outro")
    level, msgs = check_compatibility(load_profile(path), info, _cfg(ws))
    assert level == AMARELO and any("transferidos" in m for m in msgs)


def test_red_changed_seed(saved):
    ws, _, _, path = saved
    cfg = _cfg(ws, usar_split_do_perfil=False, divisao={"semente": 999})
    level, _ = check_compatibility(load_profile(path), ws.base_info, cfg)
    assert level == VERMELHO


def test_red_unknown_version_or_missing_files(saved, tmp_path):
    import shutil

    ws, _, _, path = saved
    bad = tmp_path / "bad"
    shutil.copytree(path, bad)
    data = json.loads((bad / "profile.json").read_text())
    data["versao_perfil"] = 99
    (bad / "profile.json").write_text(json.dumps(data))
    level, msgs, prof = inspect_profile(bad, ws.base_info, _cfg(ws))
    assert level == VERMELHO and prof is None
    miss = tmp_path / "miss"
    shutil.copytree(path, miss)
    (miss / "split.csv").unlink()
    assert inspect_profile(miss, ws.base_info, _cfg(ws))[0] == VERMELHO
