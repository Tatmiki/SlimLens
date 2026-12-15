import numpy as np

from slimlens import retrieval_metrics as rm


def test_precision_recall_at_k():
    rel = np.array([1, 0, 1, 1, 0], bool)
    assert rm.precision_at_k(rel, 1) == 1.0
    assert rm.precision_at_k(rel, 4) == 0.75
    assert rm.recall_at_k(rel, 4, n_relevant=6) == 0.5


def test_average_precision_hand_made():
    rel = np.array([1, 0, 1, 0, 0, 1], bool)
    # precisões nas posições relevantes: 1/1, 2/3, 3/6
    assert np.isclose(rm.average_precision(rel), (1 + 2 / 3 + 0.5) / 3)
    assert rm.average_precision(np.zeros(5, bool)) == 0.0
    assert rm.average_precision(np.ones(5, bool)) == 1.0
    # k_max corta o ranking
    assert np.isclose(rm.average_precision(rel, k_max=3), (1 + 2 / 3) / 2)


def test_precision_curve_and_padding():
    rel = np.array([1, 1, 0], bool)
    c = rm.precision_curve(rel, k_max=4)
    assert np.allclose(c, [1, 1, 2 / 3, 2 / 4])


def test_interpolated_pr():
    rel = np.array([1, 0, 1, 0], bool)  # 2 relevantes no total
    pr = rm.interpolated_pr(rel, n_relevant=2)
    # R: .5 .5 1 1 ; P: 1 .5 .667 .5 → interp: r≤.5 → 1 ; r>.5 → .667
    assert np.allclose(pr[:6], 1.0)
    assert np.allclose(pr[6:], 2 / 3)
    # revocação 1 não alcançada → 0
    assert rm.interpolated_pr(np.array([1, 0], bool), n_relevant=3)[-1] == 0


def test_relevance_matrix():
    labels = np.array([0, 1, 0, 2])
    ids = np.array([[0, 1, -1], [3, 2, 0]])
    rel = rm.relevance_matrix(ids, labels, np.array([0, 0]))
    assert rel.tolist() == [[True, False, False], [False, True, True]]
