"""Metadata filtering: nearest neighbours that also satisfy a condition.

pre_filter     keep only matching vectors, then search those exactly
post_filter    search first, then drop results that do not match
during_search  the index checks the condition while it searches
"""
import numpy as np


def pre_filter(exact_index, q, k, mask):
    return exact_index.search(q, k, allowed=np.flatnonzero(mask))


def post_filter(index, q, k, mask, fetch=100):
    """Fast, but can return fewer than k results when few vectors match."""
    ids, distances = index.search(q, fetch)
    keep = mask[ids]
    return ids[keep][:k], distances[keep][:k]


def during_search(index, q, k, mask):
    """For HNSWIndex and IVFIndex."""
    return index.search(q, k, allowed_mask=mask)
