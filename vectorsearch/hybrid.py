"""Hybrid search: combine keyword results with vector results.

reciprocal_rank_fusion  uses only positions: 1/(c + rank), summed over lists
weighted_fusion         rescales both score lists to 0..1 and mixes them
"""
import numpy as np


def reciprocal_rank_fusion(rankings, k=10, c=60):
    """`rankings`: lists of ids, best first. Ids found by several lists win."""
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[int(doc)] = scores.get(int(doc), 0.0) + 1 / (c + rank)
    best = sorted(scores, key=lambda d: (-scores[d], d))[:k]
    return np.array(best, dtype=np.int64), np.array([scores[d] for d in best])


def weighted_fusion(vector_scores, keyword_scores, alpha=0.5, k=10):
    """alpha = 1: only vectors, alpha = 0: only keywords."""
    def rescale(s):
        s = np.asarray(s, dtype=np.float32)
        span = s.max() - s.min()
        return (s - s.min()) / span if span > 0 else np.zeros_like(s)
    mixed = alpha * rescale(vector_scores) + (1 - alpha) * rescale(keyword_scores)
    best = np.argsort(-mixed, kind="stable")[:k]
    return best, mixed[best]
