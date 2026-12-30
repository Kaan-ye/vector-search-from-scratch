"""IVF: inverted file index.

k-means divides the vectors into `n_lists` cells. A query is first compared
with the cell centres, and then only with the vectors in the `n_probe` nearest
cells. Visiting every cell gives exact search again.
"""
import numpy as np

from .base import Index, squared_norms, top_k
from .kmeans import assign, kmeans


class IVFIndex(Index):
    def __init__(self, n_lists=256, n_probe=8, seed=0):
        super().__init__()
        self.n_lists, self.n_probe, self.seed = n_lists, n_probe, seed

    def build(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.centroids = kmeans(X, self.n_lists, seed=self.seed, sample=50 * self.n_lists)
        self.c_sq = squared_norms(self.centroids)
        labels, _ = assign(X, self.centroids)
        # Store each cell's vectors next to each other: reading them is then fast.
        self.ids = np.argsort(labels, kind="stable").astype(np.int32)
        self.starts = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=self.n_lists))])
        self._store(X[self.ids], labels[self.ids])
        return self

    def _store(self, X_sorted, labels_sorted):
        self.X = np.ascontiguousarray(X_sorted)
        self.sq = squared_norms(self.X)

    def nearest_cells(self, q, n_probe):
        self.scored += self.n_lists
        d = self.c_sq - 2 * (self.centroids @ q)
        return top_k(d, min(n_probe, self.n_lists))

    def search(self, q, k=10, n_probe=None, allowed_mask=None):
        q = np.asarray(q, dtype=np.float32)
        ids, distances = [], []
        for cell in self.nearest_cells(q, n_probe or self.n_probe):
            a, b = self.starts[cell], self.starts[cell + 1]
            ids.append(self.ids[a:b])
            distances.append(self._cell_distances(q, cell, a, b))
            self.scored += int(b - a)
        ids, distances = np.concatenate(ids), np.concatenate(distances)
        if allowed_mask is not None:
            keep = allowed_mask[ids]
            ids, distances = ids[keep], distances[keep]
        best = top_k(distances, k)
        return ids[best].astype(np.int64), distances[best]

    def _cell_distances(self, q, cell, a, b):
        return self.sq[a:b] - 2 * (self.X[a:b] @ q) + q @ q

    def memory_bytes(self):
        return self.X.nbytes + self.ids.nbytes + self.centroids.nbytes + self.starts.nbytes
