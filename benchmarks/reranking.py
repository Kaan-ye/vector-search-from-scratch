"""Experiment 5: repairing compressed search by reranking.

    python -m benchmarks.reranking

IVF-PQ returns a list of candidates ordered by approximate distance. Exact
distances for only those candidates bring most of the lost recall back.
"""
from vectorsearch import ExactReranker, IVFPQIndex

from .common import ground_truth, load_words, measure, save


def main():
    X, Q, *_ = load_words()
    Q = Q[:500]
    truth = ground_truth(X, Q)
    lists = 512 if len(X) > 50_000 else 256
    out = {}
    for m in (10, 20):
        index = IVFPQIndex(lists, n_probe=64, m=m).build(X)
        rows = [{"fetch": 0, **measure(index, Q, truth)}]
        for fetch in (10, 20, 50, 100, 200, 500):
            rows.append({"fetch": fetch, **measure(ExactReranker(index, X, fetch), Q, truth)})
        for r in rows:
            print(m, r, flush=True)
        out[str(m)] = rows
    from vectorsearch import IVFIndex
    ceiling = measure(IVFIndex(lists, 64).build(X), Q, truth)
    save("reranking.json", {"n": len(X), "queries": len(Q), "n_probe": 64, "ivf_lists": lists,
                            "ceiling": ceiling, "rows": out})


if __name__ == "__main__":
    main()
