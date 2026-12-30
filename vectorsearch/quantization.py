"""Quantization: store vectors in fewer bytes.

ScalarQuantizer   each number becomes one byte (4x smaller than float32)
ProductQuantizer  each group of numbers becomes one byte (often 16-64x smaller)

SQIndex and PQIndex scan all compressed vectors. The query itself stays
uncompressed, which costs nothing and makes the distances more accurate.
"""
import numpy as np

from .base import Index, squared_norms, top_k
from .kmeans import assign, kmeans


class ScalarQuantizer:
    """Split the range of every dimension into 255 equal steps."""

    def fit(self, X):
        self.low = X.min(axis=0)
        span = X.max(axis=0) - self.low
        self.step = np.where(span == 0, 1, span / 255).astype(np.float32)
        return self

    def encode(self, X):
        return np.clip(np.rint((X - self.low) / self.step), 0, 255).astype(np.uint8)

    def decode(self, codes):
        return codes.astype(np.float32) * self.step + self.low


class ProductQuantizer:
    """Cut a vector into `m` pieces and replace each by its nearest codeword.

    Every piece has its own codebook of (at most) 256 codewords learned with
    k-means, so a piece is stored as one byte.
    """

    def __init__(self, m=20, n_codes=256, seed=0):
        if not 1 <= n_codes <= 256:
            raise ValueError("n_codes must be between 1 and 256 to fit in one byte")
        self.m, self.n_codes, self.seed = m, n_codes, seed

    def fit(self, X):
        if X.shape[1] % self.m:
            raise ValueError(f"dimension {X.shape[1]} cannot be cut into {self.m} equal pieces")
        self.piece = X.shape[1] // self.m
        self.codebooks = np.stack([                    # (m, n_codes, piece)
            kmeans(self._piece(X, j), self.n_codes, seed=self.seed + j, sample=20_000)
            for j in range(self.m)])
        return self

    def _piece(self, X, j):
        return np.ascontiguousarray(X[:, j * self.piece:(j + 1) * self.piece])

    def encode(self, X):
        return np.stack([assign(self._piece(X, j), self.codebooks[j])[0]
                         for j in range(self.m)], axis=1).astype(np.uint8)

    def decode(self, codes):
        return np.concatenate([self.codebooks[j][codes[:, j]] for j in range(self.m)], axis=1)

    def distance_table(self, q):
        """Distance from each piece of q to each codeword: (m, n_codes)."""
        diff = self.codebooks - q.reshape(self.m, 1, self.piece)
        return np.einsum("jcp,jcp->jc", diff, diff)

    def lookup(self, table, codes):
        """Distance of every code = sum of m table entries. No arithmetic on
        the original vectors is needed."""
        flat = codes + np.arange(self.m, dtype=np.int64) * self.n_codes
        return table.ravel().take(flat).sum(axis=1)


class SQIndex(Index):
    def build(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.quantizer = ScalarQuantizer().fit(X)
        self.codes = self.quantizer.encode(X)
        return self

    def search(self, q, k=10, chunk=8192):
        q = np.asarray(q, dtype=np.float32)
        distances = np.empty(len(self.codes), dtype=np.float32)
        for s in range(0, len(self.codes), chunk):
            diff = self.quantizer.decode(self.codes[s:s + chunk]) - q
            distances[s:s + chunk] = squared_norms(diff)
        self.scored += len(self.codes)
        best = top_k(distances, k)
        return best, distances[best]

    def memory_bytes(self):
        return self.codes.nbytes + self.quantizer.low.nbytes + self.quantizer.step.nbytes


class PQIndex(Index):
    def __init__(self, m=20, n_codes=256, seed=0):
        super().__init__()
        self.quantizer = ProductQuantizer(m, n_codes, seed)

    def build(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.quantizer.fit(X)
        self.codes = self.quantizer.encode(X)
        return self

    def search(self, q, k=10):
        table = self.quantizer.distance_table(np.asarray(q, dtype=np.float32))
        distances = self.quantizer.lookup(table, self.codes)
        self.scored += len(self.codes)
        best = top_k(distances, k)
        return best, distances[best]

    def memory_bytes(self):
        return self.codes.nbytes + self.quantizer.codebooks.nbytes
