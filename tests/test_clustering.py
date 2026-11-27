"""Unit tests for the hand-written clustering algorithms."""

import numpy as np
from clustering import denclue_clustering, diana_clustering, find_elbow_k
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score


def _partition(labels):
    """Labels -> set of frozensets of indices (label numbering independent)."""
    return {frozenset(np.flatnonzero(labels == u)) for u in np.unique(labels)}


# ── DIANA (Kaufman & Rousseeuw) ───────────────────────────────────────────────
# Worked by hand on X = [0, 1, 2, 6, 7, 20]:
#  k=2: avg dissimilarity of 20 is 16.8 (max) -> splinter {20}; every other point
#       is closer on average to the rest than to 20, so nothing moves.
#  k=3: split the cluster of largest diameter {0,1,2,6,7}: 7 has max avg (4.75)
#       -> splinter {7}; 6 gains 5-1=4 > 0 -> moves; 2 gains 1.5-4.5 < 0 -> stop.

X1D = np.array([[0.0], [1.0], [2.0], [6.0], [7.0], [20.0]])


def test_diana_first_split_isolates_most_dissimilar_point():
    assert _partition(diana_clustering(X1D, 2)) == {
        frozenset({0, 1, 2, 3, 4}),
        frozenset({5}),
    }


def test_diana_second_split_uses_splinter_group():
    assert _partition(diana_clustering(X1D, 3)) == {
        frozenset({0, 1, 2}),
        frozenset({3, 4}),
        frozenset({5}),
    }


def test_diana_moves_points_by_splinter_gain_not_by_kmeans():
    # Hand-worked on [0, 5, 6, 10, 12, 17], k=2:
    #  avg dissimilarity: 17 -> 10.4 (max), seeds the splinter group
    #  12: 6.75 - 5.00 = +1.75 -> moves;  10: 6.33 - 4.50 = +1.83 -> moves
    #  0, 5, 6 all negative -> stop.   Result {0,5,6} | {10,12,17}
    # (bisecting K-Means isolates 0 instead, which is not DIANA.)
    # Row order matters for K-Means, not for DIANA, so check both orders.
    X = np.array([[17.0], [12.0], [10.0], [5.0], [6.0], [0.0]])
    assert _partition(diana_clustering(X, 2)) == {
        frozenset({0, 1, 2}),
        frozenset({3, 4, 5}),
    }
    assert _partition(diana_clustering(X[::-1], 2)) == {
        frozenset({0, 1, 2}),
        frozenset({3, 4, 5}),
    }


def test_diana_labels_are_contiguous_and_count_matches_k():
    X, _ = make_blobs(n_samples=60, centers=4, random_state=0)
    labels = diana_clustering(X, 4)
    assert sorted(np.unique(labels)) == [0, 1, 2, 3]


def test_diana_recovers_well_separated_blobs():
    X, y = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=3)
    assert adjusted_rand_score(y, diana_clustering(X, 3)) == 1.0


# ── DENCLUE ───────────────────────────────────────────────────────────────────


def test_denclue_finds_separated_density_peaks():
    X, y = make_blobs(
        n_samples=90,
        centers=[[0, 0], [10, 10], [0, 10]],
        cluster_std=0.5,
        random_state=0,
    )
    assert adjusted_rand_score(y, denclue_clustering(X, sigma=1.0)) == 1.0


# ── Elbow / knee detection ────────────────────────────────────────────────────


def test_find_elbow_k_picks_knee():
    # sharp drop until k=3, then flat
    assert find_elbow_k([100, 40, 10, 8, 7, 6, 5]) == 3


def test_find_elbow_k_never_below_two():
    assert find_elbow_k([10, 9]) == 2
    assert find_elbow_k([5, 5, 5, 5]) == 2
