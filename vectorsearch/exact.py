"""Exact nearest neighbour search: compare the query with every vector.

Always right, and the reference that every other method is measured against.
The cost grows in direct proportion to the number of vectors.
"""
import numpy as np

from .base import Index, squared_norms, top_k


class ExactIndex(Index):
    def build(self, X):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.sq = squared_norms(self.X)
        return self

    def search(self, q, k=10, allowed=None):
        """`allowed`: optional array of ids; only these are considered."""
        q = np.asarray(q, dtype=np.float32)
        if allowed is None:
            # |x - q|^2 = |x|^2 - 2 x.q + |q|^2, for all x at once
            distances = self.sq - 2 * (self.X @ q) + q @ q
            self.scored += len(self.X)
            best = top_k(distances, k)
            return best, distances[best]
        allowed = np.asarray(allowed)
        distances = self.sq[allowed] - 2 * (self.X[allowed] @ q) + q @ q
        self.scored += len(allowed)
        best = top_k(distances, k)
        return allowed[best], distances[best]

    def memory_bytes(self):
        return self.X.nbytes
