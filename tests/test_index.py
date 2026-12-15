"""O teste mais importante: a Slim-Tree devolve exatamente o mesmo que a busca sequencial."""

import numpy as np
import pytest

from slimlens.index import HAVE_SLIMTREE, SequentialIndex, SlimTreeIndex, auto_page_size

pytestmark = pytest.mark.skipif(not HAVE_SLIMTREE, reason="módulo _slimtree não compilado")


def _data(n=1500, d=20, seed=0):
    rng = np.random.default_rng(seed)
    # dados com estrutura (clusters), como vetores de características reais
    centers = rng.normal(0, 4, size=(6, d))
    X = centers[rng.integers(0, 6, n)] + rng.normal(size=(n, d))
    Q = centers[rng.integers(0, 6, 60)] + rng.normal(size=(60, d))
    return X, Q


@pytest.mark.parametrize("metric,storage", [("l2", "memory"), ("l1", "memory"), ("l2", "disk")])
def test_knn_equals_sequential(metric, storage):
    X, Q = _data()
    ids = np.arange(100, 100 + len(X))
    tree = SlimTreeIndex(X.shape[1], metric, storage=storage).build(X, ids)
    seq = SequentialIndex(X.shape[1], metric).build(X, ids)
    for q in Q:
        ti, td = tree.knn(q, 15)
        si, sd = seq.knn(q, 15)
        assert np.allclose(td, sd)
        assert set(ti[td < sd[-1] - 1e-9]) == set(si[sd < sd[-1] - 1e-9])  # iguais fora de empates no fim
    st = tree.stats()
    assert st["objects"] == len(X) and st["height"] >= 2


@pytest.mark.parametrize("metric", ["l2", "l1"])
def test_range_equals_sequential(metric):
    X, Q = _data(seed=1)
    ids = np.arange(len(X))
    tree = SlimTreeIndex(X.shape[1], metric).build(X, ids)
    seq = SequentialIndex(X.shape[1], metric).build(X, ids)
    for q in Q:
        _, d = seq.knn(q, 41)
        r = (d[-2] + d[-1]) / 2  # raio entre dois vizinhos: sem empate de arredondamento na fronteira
        ti, td = tree.range(q, r)
        si, sd = seq.range(q, r)
        assert set(ti) == set(si)
        assert np.allclose(np.sort(td), np.sort(sd))
        assert np.all(td <= r + 1e-12)


def test_batch_matches_single_and_counts():
    X, Q = _data(seed=2)
    tree = SlimTreeIndex(X.shape[1]).build(X, np.arange(len(X)))
    tree.reset_stats()
    b = tree.knn_batch(Q, 10)
    assert b["ids"].shape == (len(Q), 10)
    assert tree.stats()["distance_count"] == b["distance_count"].sum()
    for i, q in enumerate(Q):
        ids, d = tree.knn(q, 10)
        assert np.allclose(d, b["dists"][i])
    # a árvore poda: menos cálculos que a busca sequencial
    assert b["distance_count"].mean() < len(X)
    assert np.all(b["page_reads"] > 0)


def test_k_larger_than_index_pads():
    X, Q = _data(n=5)
    tree = SlimTreeIndex(X.shape[1]).build(X, np.arange(5))
    b = tree.knn_batch(Q[:2], 8)
    assert (b["ids"][:, 5:] == -1).all() and np.isinf(b["dists"][:, 5:]).all()


def test_auto_page_size():
    assert auto_page_size(52) == 4096
    assert auto_page_size(128) > 4096


def test_invalid_args():
    with pytest.raises(ValueError):
        SlimTreeIndex(4, metric="cosseno")
    t = SlimTreeIndex(4)
    with pytest.raises(ValueError):
        t.knn(np.zeros(3), 1)


def test_exactness_check_with_duplicates(synth_base, small_config, tmp_path):
    """Duplicatas exatas no índice (protocolo B) não podem ser marcadas como inexatas."""
    import numpy as np

    from slimlens.benchmark import build_bundle, run_knn_benchmark
    from slimlens.pipeline import Workspace, standard_conditions

    ws = Workspace.create(synth_base, small_config, cache_dir=tmp_path, n_jobs=1, dedup=False)
    cond = standard_conditions(small_config, None)[0]
    b = build_bundle(ws, cond, "haralick", "B")
    # força vetores grandes e uma duplicata exata da primeira consulta no índice
    big = 1e3
    b.index_vectors *= big
    b.query_vectors *= big
    dup = int(np.where(b.index_ids != b.query_ids[0])[0][0])
    b.index_vectors[dup] = b.query_vectors[0]
    from slimlens.index import make_index
    b.index = make_index(b.index_vectors.shape[1], b.metric)
    b.index.build(b.index_vectors, b.index_ids)
    df, _ = run_knn_benchmark(b, ws, k_max=10, k_list=(5, 10))
    assert df["exato"].all()
