"""The interface shared by every index.

    index = SomeIndex(...).build(X)      # X: (n, d) float32
    ids, distances = index.search(q, k)  # nearest first
    index.memory_bytes()                 # what the index has to keep

Distances are squared Euclidean. For vectors of length 1 this gives the same
order as cosine similarity: |a - b|^2 = 2 - 2 cos(a, b).

`index.scored` counts how many stored vectors were compared with a query. It
does not depend on the machine or on how fast Python is, which makes it the
fairest way to compare the search methods here.
"""
import numpy as np


def normalize(X):
    """Scale every row to length 1 (zero rows stay zero)."""
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.where(norms == 0, 1, norms)


def squared_norms(X):
    return np.einsum("ij,ij->i", X, X)


def top_k(distances, k):
    """Positions of the k smallest distances, nearest first."""
    k = min(k, len(distances))
    if k == 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(distances, k - 1)[:k] if k < len(distances) else np.arange(k)
    return part[np.argsort(distances[part], kind="stable")]


class Index:
    def __init__(self):
        self.scored = 0

    def build(self, X):
        raise NotImplementedError

    def search(self, q, k=10):
        raise NotImplementedError

    def memory_bytes(self):
        raise NotImplementedError


def recall_at_k(found, truth):
    """Share of the true nearest neighbours that were found, averaged."""
    hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth))
    return hits / sum(len(t) for t in truth)
