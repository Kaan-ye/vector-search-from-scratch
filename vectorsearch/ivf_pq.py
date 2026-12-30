"""IVF-PQ: look in a few cells, and store only compressed vectors.

What gets compressed is the residual: the vector minus its cell centre.
Residuals are smaller and more alike than the vectors themselves, so the same
number of bytes describes them more precisely.
"""
import numpy as np

from .ivf import IVFIndex
from .quantization import ProductQuantizer


class IVFPQIndex(IVFIndex):
    def __init__(self, n_lists=256, n_probe=8, m=20, n_codes=256, seed=0):
        super().__init__(n_lists, n_probe, seed)
        self.quantizer = ProductQuantizer(m, n_codes, seed)

    def _store(self, X_sorted, labels_sorted):
        residuals = X_sorted - self.centroids[labels_sorted]
        self.quantizer.fit(residuals)
        self.codes = self.quantizer.encode(residuals)

    def _cell_distances(self, q, cell, a, b):
        table = self.quantizer.distance_table(q - self.centroids[cell])
        return self.quantizer.lookup(table, self.codes[a:b])

    def memory_bytes(self):
        return (self.codes.nbytes + self.quantizer.codebooks.nbytes + self.ids.nbytes
                + self.centroids.nbytes + self.starts.nbytes)
