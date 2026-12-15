import numpy as np

from slimlens import criteria as cr


def _blobs(sep, n=60, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c * sep, 1.0, size=(n, d)) for c in range(3)])
    y = np.repeat(np.arange(3), n)
    return X, y


def test_silhouette_separated_vs_mixed():
    X, y = _blobs(20.0)
    assert cr.silhouette(X, y) > 0.85
    X, y = _blobs(0.0)
    assert abs(cr.silhouette(X, y)) < 0.1


def test_ratio_separated_vs_mixed():
    R_sep, per_cls = cr.intra_inter_ratio(*_blobs(20.0))
    R_mix, _ = cr.intra_inter_ratio(*_blobs(0.0))
    assert R_sep < 0.2 and 0.9 < R_mix < 1.1
    assert set(per_cls) == {0, 1, 2}


def test_ratio_matches_naive():
    from sklearn.metrics import pairwise_distances

    X, y = _blobs(2.0, n=20)
    D = pairwise_distances(X)
    same = y[:, None] == y[None, :]
    off = ~np.eye(len(X), dtype=bool)
    naive = D[same & off].mean() / D[~same].mean()
    R, _ = cr.intra_inter_ratio(X, y, block=7)
    assert np.isclose(R, naive)


def test_rho_equals_naive_on_small_set():
    X = np.random.default_rng(3).normal(size=(80, 6))
    assert np.isclose(cr.intrinsic_dim(X, n_pairs=10**6), cr.intrinsic_dim_naive(X))
    assert np.isclose(cr.intrinsic_dim(X, "l1", n_pairs=10**6), cr.intrinsic_dim_naive(X, "l1"))


def test_rho_grows_with_dimension():
    rng = np.random.default_rng(0)
    assert cr.intrinsic_dim(rng.normal(size=(500, 50))) > cr.intrinsic_dim(rng.normal(size=(500, 3)))


def test_sampled_pairs_never_self():
    X = np.arange(10, dtype=float)[:, None]
    d = cr.sample_pair_distances(X, n_pairs=5, seed=0)
    assert np.all(d > 0)


def test_criterion_F():
    assert cr.criterion_F(0.3, 5.0, 4.0, lam=0.0) == 0.3
    assert np.isclose(cr.criterion_F(0.3, 5.0, 4.0, lam=0.1), 0.2)
    assert cr.criterion_F(0.3, 3.0, 4.0, lam=0.1) == 0.3  # ρ menor que ρ0 não pune


def test_precision_bruteforce():
    X, y = _blobs(20.0, n=15)
    assert cr.precision_at_k_bruteforce(X, y, X, y, k=5, exclude_self=True) == 1.0
