"""Data loading and small helpers shared by the benchmarks."""
import json
import time
from pathlib import Path

import numpy as np

from vectorsearch import ExactIndex, normalize, recall_at_k

RESULTS = Path("results")


def load_words(raw=False):
    """Return (base vectors, query vectors, base words, query words)."""
    path = Path("data/words_100k.npz")
    if not path.exists():
        path = Path("data/words_20k.npz")
    data = np.load(path)
    X, words, nq = data["vectors"].astype(np.float32), data["words"], int(data["n_queries"])
    X = X if raw else normalize(X)
    return X[nq:], X[:nq], words[nq:], words[:nq]


def ground_truth(X, Q, k=10):
    exact = ExactIndex().build(X)
    return [exact.search(q, k)[0] for q in Q]


def measure(index, Q, truth, k=10, repeats=3, **kwargs):
    """Recall, queries per second (one query at a time) and vectors compared."""
    index.scored = 0
    if hasattr(index, "index"):
        index.index.scored = 0
    found = [index.search(q, k, **kwargs)[0] for q in Q]
    scored = (index.scored + getattr(getattr(index, "index", None), "scored", 0)) / len(Q)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for q in Q:
            index.search(q, k, **kwargs)
        times.append(time.perf_counter() - start)
    return {"recall": round(recall_at_k(found, truth), 4),
            "qps": round(len(Q) / min(times), 1), "scored": round(scored, 1)}


def save(name, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=1))
    print("saved", RESULTS / name)


def get_hnsw(X, checkpoints=(), on_checkpoint=None):
    """Build the HNSW index once and cache it (building takes minutes)."""
    import pickle
    from vectorsearch import HNSWIndex
    cache = Path("data/hnsw_cache.pkl")
    if cache.exists() and not checkpoints:
        index = pickle.loads(cache.read_bytes())
        if index.X.shape == X.shape:
            return index
    index = HNSWIndex(M=16, ef_construction=100)
    index.start(X)
    start, paused = time.time(), 0.0
    for node in range(len(X)):
        index.insert(node)
        if node + 1 in checkpoints:
            t = time.time()
            on_checkpoint(index, node + 1)
            paused += time.time() - t
    index.build_seconds = time.time() - start - paused
    cache.write_bytes(pickle.dumps(index))
    return index
