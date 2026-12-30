"""Experiment 2: bytes per vector, and the recall that is left.

    python -m benchmarks.memory
"""
from vectorsearch import (ExactIndex, ExactReranker, IVFIndex, IVFPQIndex, PQIndex, SQIndex)

from .common import get_hnsw, ground_truth, load_words, measure, save


def main():
    X, Q, *_ = load_words()
    Q = Q[:200]
    truth = ground_truth(X, Q)
    lists = 512 if len(X) > 50_000 else 256
    rows = []
    for name, index in [
            ("Exact (float32)", ExactIndex()), ("SQ (int8)", SQIndex()),
            ("PQ, 50 bytes", PQIndex(50)), ("PQ, 25 bytes", PQIndex(25)),
            ("PQ, 20 bytes", PQIndex(20)), ("PQ, 10 bytes", PQIndex(10)),
            ("IVF", IVFIndex(lists, 32)), ("IVF-PQ, 20 bytes", IVFPQIndex(lists, 32, 20)),
            ("HNSW", get_hnsw(X))]:
        if name != "HNSW":
            index.build(X)
        plain = measure(index, Q, truth, repeats=1)
        again = measure(ExactReranker(index, X, 100), Q, truth, repeats=1)
        rows.append({"method": name, "bytes_per_vector": round(index.memory_bytes() / len(X), 1),
                     "recall": plain["recall"], "recall_reranked": again["recall"]})
        print(rows[-1], flush=True)
    save("memory.json", {"n": len(X), "d": X.shape[1], "queries": len(Q), "rows": rows})


if __name__ == "__main__":
    main()
