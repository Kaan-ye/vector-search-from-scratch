"""Experiment 3: what happens to recall when a filter becomes selective.

    python -m benchmarks.filtering

Every vector gets a random attribute, so the share of matching vectors can be
chosen freely. Recall is measured against exact search among the matches.
"""
import time

import numpy as np

from vectorsearch import ExactIndex, during_search, post_filter, pre_filter, recall_at_k

from .common import get_hnsw, load_words, save

K = 10


def main():
    X, Q, *_ = load_words()
    Q = Q[:300]
    exact, hnsw = ExactIndex().build(X), get_hnsw(X)
    hnsw.ef_search = 100
    attribute = np.random.default_rng(0).random(len(X))
    rows = []
    for share in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001):
        mask = attribute < share
        truth = [pre_filter(exact, q, K, mask)[0] for q in Q]
        row = {"share": share, "matching": int(mask.sum())}
        for name, index, run in [
                ("pre", exact, lambda q: pre_filter(exact, q, K, mask)),
                ("post", hnsw, lambda q: post_filter(hnsw, q, K, mask, fetch=100)),
                ("during", hnsw, lambda q: during_search(hnsw, q, K, mask))]:
            index.scored = 0
            start = time.perf_counter()
            found = [run(q)[0] for q in Q]
            seconds = time.perf_counter() - start
            row[name] = {"recall": round(recall_at_k(found, truth), 4),
                         "returned": round(float(np.mean([len(f) for f in found])), 2),
                         "scored": round(index.scored / len(Q), 1),
                         "ms": round(1000 * seconds / len(Q), 3)}
        rows.append(row)
        print(row, flush=True)
    save("filtering.json", {"n": len(X), "queries": len(Q), "fetch": 100, "ef": 100, "rows": rows})


if __name__ == "__main__":
    main()
