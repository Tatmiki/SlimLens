"""Integração: seleção + benchmark de ponta a ponta numa base sintética pequena."""

import numpy as np
import pytest

from slimlens.index import HAVE_SLIMTREE
from slimlens.pipeline import Workspace, standard_conditions
from slimlens.selection import run_selection


@pytest.fixture(scope="module")
def ws(synth_base, small_config, tmp_path_factory):
    return Workspace.create(synth_base, small_config, cache_dir=tmp_path_factory.mktemp("cache"), n_jobs=1)


def test_workspace_split(ws):
    assert set(ws.data["parte"]) == {"selecao_treino", "selecao_valid", "teste"}
    assert ws.base_info["colorida"] is False
    test = set(ws.indices("teste"))
    assert not test & set(ws.indices("selecao"))


def test_feature_cache_hit(ws):
    a = ws.features("clahe", {"clip": 1.0, "grade": 4}, ["lbp"], "teste")["lbp"]
    ws._mem.clear()
    b = ws.features("clahe", {"clip": 1.0, "grade": 4}, ["lbp"], "teste")["lbp"]  # vem do disco
    assert np.array_equal(a, b)


def test_selection_uses_grid_and_never_test(ws, monkeypatch):
    seen = []
    orig = ws.features

    def spy(method, params, extractors, part, progress=None):
        seen.append(part)
        return orig(method, params, extractors, part, progress)

    monkeypatch.setattr(ws, "features", spy)
    res = run_selection(ws, ["haralick", "lbp"])
    assert set(seen) == {"selecao"}
    r = res["haralick"]
    assert len(r.grid) == 2 + 4 + 4  # nenhum, HE, 4 CLAHE, 4 gama
    assert r.grid["escolhido"].sum() == 2
    assert {"clahe", "gama"} == set(r.chosen)
    best = r.grid[r.grid["realce"] == "clahe"]["F"].max()
    assert np.isclose(r.chosen["clahe"]["F"], best)
    r.set_manual("gama", {"gamma": 2.0})
    assert r.chosen["gama"]["origem"] == "manual"


def test_standard_conditions():
    from slimlens.pipeline import load_config

    codes = [c.code for c in standard_conditions(load_config())]
    assert codes == ["C0", "C1", "C2", "C4"]
    chosen = {"clahe": {"theta": {"clip": 3.0, "grade": 8}}, "gama": {"theta": {"gamma": 0.7}}}
    conds = standard_conditions(load_config(), chosen)
    assert [c.code for c in conds] == ["C0", "C1", "C2", "C3", "C4", "C5"]


@pytest.mark.skipif(not HAVE_SLIMTREE, reason="módulo _slimtree não compilado")
@pytest.mark.parametrize("protocol", ["A", "B"])
def test_benchmark_exact_and_outputs(ws, protocol, tmp_path):
    from slimlens.experiment import run_benchmarks

    chosen = {"haralick": {"clahe": {"theta": {"clip": 3.0, "grade": 8}, "origem": "automatica"}}}
    res = run_benchmarks(ws, ["haralick"], chosen, (protocol,), run_dir=tmp_path)
    pq = res.per_query
    assert pq["exato"].all()  # Slim-Tree = busca sequencial em todas as consultas
    n_test = len(ws.indices("teste"))
    assert len(pq) == n_test * 5  # C0, C1, C2, C3, C4
    assert pq["AP"].between(0, 1).all()
    counts = ws.data["label"].value_counts()
    n_sel = ws.data[ws.data["parte"] != "teste"]["label"].value_counts()
    expected = (counts - 1) if protocol == "B" else n_sel  # B: a própria consulta não conta como relevante
    assert (pq["n_relevantes_indice"].to_numpy() == pq["classe"].map(expected).to_numpy()).all()
    macro = res.summary[res.summary["classe"] == "macro"]
    assert (macro["calculos_distancia"] <= macro["busca_sequencial_calculos"] * 1.5).all()
    assert (tmp_path / "benchmark" / "summary.csv").exists()
    assert any((tmp_path / "figures").glob("pr_*.png"))
