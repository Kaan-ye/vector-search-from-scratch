"""k-means, used by IVF (to form cells) and by PQ (to form codebooks)."""
import numpy as np

from .base import squared_norms


def assign(X, centroids, chunk=8192):
    """Index of the nearest centroid for every row, and that distance."""
    labels = np.empty(len(X), dtype=np.int32)
    best = np.empty(len(X), dtype=np.float32)
    c_sq = squared_norms(centroids)
    for s in range(0, len(X), chunk):
        part = X[s:s + chunk]
        d = c_sq - 2 * (part @ centroids.T)
        labels[s:s + chunk] = d.argmin(axis=1)
        best[s:s + chunk] = d.min(axis=1) + squared_norms(part)
    return labels, best


def kmeans(X, k, iters=15, seed=0, sample=None):
    """Return k centroids. `sample`: train on at most this many rows."""
    X = np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if sample and len(X) > sample:
        X = X[rng.choice(len(X), sample, replace=False)]
    if len(X) < k:
        raise ValueError(f"need at least {k} vectors to form {k} clusters")
    centroids = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        labels, distances = assign(X, centroids)
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, X)
        used = counts > 0
        centroids[used] = sums[used] / counts[used, None]
        empty = np.flatnonzero(~used)       # restart empty cells far from any centroid
        if len(empty):
            centroids[empty] = X[np.argsort(-distances)[:len(empty)]]
    return centroids
