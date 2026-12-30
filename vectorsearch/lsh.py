"""Locality-sensitive hashing: the simplest approximate search (ANN).

Draw random planes through the origin. Each plane gives one bit: which side is
the vector on? Vectors that point in similar directions fall on the same side
of most planes, so they tend to share a bucket. A query is compared only with
the vectors in its own bucket, in several independent tables.

`probes` also visits neighbouring buckets, flipping the bits the query was
least sure about (it lies closest to those planes).
"""
import numpy as np

from .base import Index, squared_norms, top_k


class LSHIndex(Index):
    def __init__(self, n_tables=8, n_bits=12, probes=1, seed=0):
        super().__init__()
        self.n_tables, self.n_bits, self.probes, self.seed = n_tables, n_bits, probes, seed

    def build(self, X):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.sq = squared_norms(self.X)
        rng = np.random.default_rng(self.seed)
        self.planes = rng.standard_normal(
            (self.n_tables, self.n_bits, self.X.shape[1])).astype(np.float32)
        self.powers = 1 << np.arange(self.n_bits)
        self.tables = []
        for planes in self.planes:
            codes = ((self.X @ planes.T) > 0) @ self.powers
            order = np.argsort(codes, kind="stable")
            keys, starts = np.unique(codes[order], return_index=True)
            self.tables.append(dict(zip(keys.tolist(), np.split(order, starts[1:]))))
        return self

    def candidates(self, q):
        found = []
        for planes, table in zip(self.planes, self.tables):
            side = planes @ q
            code = int((side > 0) @ self.powers)
            codes = [code] + [code ^ int(self.powers[b])
                              for b in np.argsort(np.abs(side))[:self.probes - 1]]
            found += [table[c] for c in codes if c in table]
        return np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)

    def search(self, q, k=10):
        q = np.asarray(q, dtype=np.float32)
        ids = self.candidates(q)
        distances = self.sq[ids] - 2 * (self.X[ids] @ q) + q @ q
        self.scored += len(ids)
        best = top_k(distances, k)
        return ids[best], distances[best]

    def memory_bytes(self):
        ids = 4 * len(self.X) * self.n_tables  # one 32-bit id per table
        return self.X.nbytes + self.planes.nbytes + ids
