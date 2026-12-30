"""BM25 keyword search.

A document scores higher when it contains the query's words often, when those
words are rare in the collection, and when the document is short.
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

STOPWORDS = set("""a an and are as at be been but by can did do does for from had has have
how i if in into is it its me my no not of on or our so that the their them then there
these they this to too was we were what when where which who why will with you your""".split())


def tokenize(text):
    """Lowercase words; codes such as 'e-214' stay in one piece."""
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def build(self, texts):
        docs = [[t for t in tokenize(x) if t not in STOPWORDS] for x in texts]
        self.n = len(docs)
        self.lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.average = float(self.lengths.mean())
        self.postings = defaultdict(list)               # word -> [(doc, count)]
        for i, doc in enumerate(docs):
            for word, count in Counter(doc).items():
                self.postings[word].append((i, count))
        return self

    def idf(self, word):
        df = len(self.postings.get(word, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query):
        out = np.zeros(self.n, dtype=np.float32)
        for word in set(tokenize(query)) - STOPWORDS:
            idf = self.idf(word)
            for doc, tf in self.postings.get(word, ()):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[doc] / self.average)
                out[doc] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query, k=10):
        """Only documents that share at least one word are returned."""
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        order = order[s[order] > 0]
        return order, s[order]
