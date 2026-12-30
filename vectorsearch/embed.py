"""A small text embedder built from pretrained word vectors.

A text becomes the average of its word vectors, with rare words weighted more.
Then the direction shared by all documents is removed, because it says nothing
about any one of them (this is the "SIF" recipe). It is far simpler than a
transformer, but it captures meaning and runs anywhere. To use a transformer
instead, see examples/real_embeddings.py.
"""
import numpy as np

from .base import normalize
from .bm25 import STOPWORDS, tokenize


class WordVectorEmbedder:
    def __init__(self, words, vectors):
        self.vocab = {w: i for i, w in enumerate(words)}
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.weights = {}
        self.common = None

    def words_of(self, text):
        """Known words of a text. Unknown codes like 'e-214' are lost here:
        this is exactly the weakness that hybrid search repairs."""
        out = []
        for token in tokenize(text):
            if token in STOPWORDS:
                continue
            for part in ([token] if token in self.vocab else token.split("-")):
                if part in self.vocab and part not in STOPWORDS and not part.isdigit():
                    out.append(part)
        return out

    def fit(self, texts, a=0.01):
        docs = [self.words_of(t) for t in texts]
        total = sum(map(len, docs))
        counts = {}
        for doc in docs:
            for w in doc:
                counts[w] = counts.get(w, 0) + 1
        self.weights = {w: a / (a + c / total) for w, c in counts.items()}
        raw = np.stack([self._average(d) for d in docs])
        self.common = np.linalg.svd(raw, full_matrices=False)[2][0]
        return self

    def _average(self, words):
        if not words:
            return np.zeros(self.vectors.shape[1], dtype=np.float32)
        w = np.array([self.weights.get(x, 1.0) for x in words], dtype=np.float32)
        V = self.vectors[[self.vocab[x] for x in words]]
        return (w[:, None] * V).sum(axis=0) / w.sum()

    def encode(self, texts):
        raw = np.stack([self._average(self.words_of(t)) for t in texts])
        return normalize(raw - np.outer(raw @ self.common, self.common))

    def encode_words(self, text):
        """One vector per word, for late-interaction reranking."""
        words = self.words_of(text)
        weights = np.array([self.weights.get(w, 1.0) for w in words], dtype=np.float32)
        V = self.vectors[np.array([self.vocab[w] for w in words], dtype=np.int64)]
        return normalize(V), weights
