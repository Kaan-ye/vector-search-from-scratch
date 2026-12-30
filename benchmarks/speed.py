"""Experiment 1: speed against accuracy, and how the work grows with size.

    python -m benchmarks.speed
"""
import platform
import time

import numpy as np

from vectorsearch import ExactIndex, IVFIndex, IVFPQIndex, LSHIndex, PQIndex, SQIndex

from .common import get_hnsw, ground_truth, load_words, measure, save

EFS = [10, 20, 40, 80, 160, 320, 640]
PROBES = [1, 2, 4, 8, 16, 32, 64, 128]


def cheapest(points, target=0.95):
    """The setting that reaches the target recall with the fewest comparisons."""
    good = [p for p in points if p["recall"] >= target]
    return min(good, key=lambda p: p["scored"]) if good else None


def main():
    X, Q, *_ = load_words()
    Q = Q[:500]
    print(f"{len(X):,} vectors, {X.shape[1]} dimensions, {len(Q)} queries")

    # --- how the work grows: grow the graph and stop at several sizes
    sizes = [n for n in (1000, 3000, 10_000, 30_000, 100_000) if n <= len(X)]
    if len(X) not in sizes:
        sizes.append(len(X))
    scaling = []

    def checkpoint(hnsw, n):
        truth = ground_truth(X[:n], Q)
        graph = cheapest([{"setting": ef, **measure(hnsw, Q, truth, repeats=1, ef=ef)} for ef in EFS])
        lists = int(2 * np.sqrt(n))
        ivf = IVFIndex(lists).build(X[:n])
        cells = cheapest([{"setting": p, **measure(ivf, Q, truth, repeats=1, n_probe=p)}
                          for p in [*PROBES, lists]])
        scaling.append({"n": n, "exact": n, "hnsw": graph, "ivf": cells, "ivf_lists": lists})
        print(scaling[-1], flush=True)

    hnsw = get_hnsw(X, sizes, checkpoint)
    print(f"HNSW built in {hnsw.build_seconds:.0f} s")

    # --- speed against accuracy on the full set
    truth = ground_truth(X, Q)
    curves, build = {}, {"HNSW": hnsw.build_seconds}

    def add(name, index, settings, key=None, fresh=False, queries=len(Q)):
        points = []
        for s in settings:
            if fresh or not hasattr(index, "built"):
                t = time.time()
                if fresh:
                    index = fresh(s)
                index.build(X)
                build.setdefault(name, time.time() - t)
                index.built = True
            kw = {key: s} if key else {}
            label = s if isinstance(s, (int, type(None))) else "/".join(map(str, s))
            points.append({"setting": label, **measure(index, Q[:queries], truth[:queries], **kw)})
            print(name, points[-1], flush=True)
        curves[name] = points

    lists = 2 ** round(np.log2(1.6 * np.sqrt(len(X))))
    add("Exact", ExactIndex(), [None])
    add("LSH", None, [(4, 14, 1), (8, 14, 2), (8, 12, 4), (8, 12, 8), (12, 10, 6), (16, 10, 11)],
        fresh=lambda s: LSHIndex(*s))
    add("IVF", IVFIndex(lists), PROBES, "n_probe")
    hnsw.built = True
    add("HNSW", hnsw, EFS, "ef")
    add("SQ", SQIndex(), [None], queries=100)
    add("PQ", PQIndex(20), [None], queries=200)
    add("IVF-PQ", IVFPQIndex(lists, m=20), PROBES, "n_probe")
    save("speed.json", {"n": len(X), "d": X.shape[1], "queries": len(Q), "ivf_lists": lists,
                        "numpy": np.__version__, "machine": platform.machine(),
                        "build_seconds": {k: round(v, 2) for k, v in build.items()},
                        "curves": curves, "scaling": scaling})


if __name__ == "__main__":
    main()
