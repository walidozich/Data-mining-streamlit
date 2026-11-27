"""Hand-written clustering algorithms and helpers (no Streamlit dependency)."""

import numpy as np
from sklearn.metrics import pairwise_distances


def diana_clustering(X: np.ndarray, n_clusters: int) -> np.ndarray:
    """DIANA (DIvisive ANAlysis, Kaufman & Rousseeuw 1990).

    Start with one cluster holding every point, then repeat until there are
    `n_clusters` clusters:
      1. Pick the cluster with the largest diameter (max pairwise distance).
      2. Seed a "splinter group" with its point of highest average dissimilarity
         to the other points in the cluster.
      3. Move a point from the rest to the splinter group while its average
         distance to the rest minus its average distance to the splinter group
         is positive, always moving the point with the largest difference.
    """
    n = len(X)
    D = pairwise_distances(X)
    clusters: list[np.ndarray] = [np.arange(n)]

    while len(clusters) < n_clusters:
        diameters = [D[np.ix_(c, c)].max() if len(c) > 1 else 0.0 for c in clusters]
        target = int(np.argmax(diameters))
        if diameters[target] == 0:  # only singletons / identical points left
            break

        members = clusters.pop(target)
        sub = D[np.ix_(members, members)]
        m = len(members)

        splinter = np.zeros(m, dtype=bool)
        splinter[np.argmax(sub.sum(axis=1) / (m - 1))] = True

        while (~splinter).sum() > 1:
            rest = ~splinter
            # self-distance is 0, so dividing by (|rest| - 1) excludes the point itself
            avg_to_rest = sub[:, rest].sum(axis=1) / (rest.sum() - 1)
            avg_to_splinter = sub[:, splinter].mean(axis=1)
            gain = np.where(rest, avg_to_rest - avg_to_splinter, -np.inf)
            best = int(np.argmax(gain))
            if gain[best] <= 0:
                break
            splinter[best] = True

        clusters.append(members[~splinter])
        clusters.append(members[splinter])

    labels = np.empty(n, dtype=int)
    for i, c in enumerate(clusters):
        labels[c] = i
    return labels


def denclue_clustering(
    X: np.ndarray, sigma: float = 1.0, tol: float = 1e-4, max_iter: int = 60
) -> np.ndarray:
    """
    Simplified DENCLUE via Gaussian kernel density gradient ascent.
    Each point climbs to its density attractor; nearby attractors are merged.
    """
    X = X.astype(float)
    n = len(X)
    attractors: list[np.ndarray] = []
    attractor_ids: list[int] = []

    for i in range(n):
        x = X[i].copy()
        for _ in range(max_iter):
            diffs = X - x
            sq = np.sum(diffs**2, axis=1)
            w = np.exp(-sq / (2 * sigma**2))
            w_sum = w.sum()
            if w_sum == 0:
                break
            x_new = (w[:, None] * X).sum(axis=0) / w_sum
            if np.linalg.norm(x_new - x) < tol:
                x = x_new
                break
            x = x_new

        found = -1
        for j, attr in enumerate(attractors):
            if np.linalg.norm(x - attr) < sigma * 0.6:
                found = j
                break
        if found == -1:
            attractors.append(x)
            attractor_ids.append(len(attractors) - 1)
        else:
            attractor_ids.append(found)

    labels = np.array(attractor_ids)
    unique = np.unique(labels)
    remap = {old: new for new, old in enumerate(unique)}
    return np.array([remap[lab] for lab in labels])


def find_elbow_k(distortions: list[float]) -> int:
    """Knee-point detection: maximum perpendicular distance from the
    line connecting (k=1, inertia_max) to (k=K, inertia_min)."""
    n = len(distortions)
    if n < 3:
        return max(2, n)
    x = np.arange(1, n + 1, dtype=float)
    y = np.array(distortions, dtype=float)
    p1 = np.array([x[0], y[0]])
    p2 = np.array([x[-1], y[-1]])
    line = p2 - p1
    line_norm = np.linalg.norm(line)
    if line_norm == 0:
        return 2
    # |2D cross product| / |line| = perpendicular distance of each point to the line
    dx, dy = x - p1[0], y - p1[1]
    dists = np.abs(line[0] * dy - line[1] * dx) / line_norm
    best = int(np.argmax(dists)) + 1
    return max(2, best)
