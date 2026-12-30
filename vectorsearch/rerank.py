"""Reranking: let a fast search pick candidates, then order them carefully.

ExactReranker   recomputes true distances for candidates from a compressed index
max_similarity  compares texts word by word (the idea behind ColBERT)
"""
import numpy as np

from .base import Index, squared_norms, top_k


class ExactReranker(Index):
    """Fetch `fetch` candidates from `index`, return the best k by true distance.

    The full vectors are needed only for the candidates, so real systems keep
    them on disk; `memory_bytes` therefore counts the inner index alone.
    """

    def __init__(self, index, X, fetch=100):
        super().__init__()
        self.index, self.X, self.fetch = index, X, fetch

    def search(self, q, k=10):
        ids, _ = self.index.search(q, max(self.fetch, k))
        distances = squared_norms(self.X[ids] - q)
        best = top_k(distances, k)
        return ids[best], distances[best]

    def memory_bytes(self):
        return self.index.memory_bytes()


def max_similarity(query_words, query_weights, doc_words):
    """For each query word take its best match in the document, then average."""
    if len(query_words) == 0 or len(doc_words) == 0:
        return 0.0
    best = (query_words @ doc_words.T).max(axis=1)
    return float((query_weights * best).sum() / query_weights.sum())
