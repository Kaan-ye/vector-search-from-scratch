"""Experiment 4: keyword, vector and hybrid search on help articles.

    python -m benchmarks.hybrid

96 short articles of an invented electronics shop and 58 questions, each with
one correct article (data/articles.json, data/article_queries.json):

    code     only an identifier                    "E-214"
    meaning  a paraphrase that avoids the article's words
    mixed    a product code plus a paraphrase, where several articles share
             the code
"""
import json
from pathlib import Path

import numpy as np

from vectorsearch import (BM25, WordVectorEmbedder, max_similarity, reciprocal_rank_fusion,
                          weighted_fusion)

from .common import save

TYPES = ["code", "meaning", "mixed"]


def load():
    articles = json.loads(Path("data/articles.json").read_text())
    queries = json.loads(Path("data/article_queries.json").read_text())
    data = np.load("data/text_vectors.npz")
    return articles, queries, WordVectorEmbedder(data["words"].tolist(), data["vectors"])


class ArticleSearch:
    def __init__(self, articles, embedder):
        self.texts = [f"{a['title']}. {a['text']}" for a in articles]
        self.keyword = BM25().build(self.texts)
        self.embedder = embedder.fit(self.texts)
        self.vectors = embedder.encode(self.texts)
        self.words = [embedder.encode_words(t)[0] for t in self.texts]

    def bm25(self, query, k=10):
        return self.keyword.search(query, k)[0]

    def vector(self, query, k=10):
        if not self.embedder.words_of(query):
            return np.empty(0, dtype=np.int64)      # nothing the model knows
        return np.argsort(-self.vector_scores(query), kind="stable")[:k]

    def vector_scores(self, query):
        return self.vectors @ self.embedder.encode([query])[0]

    def rrf(self, query, k=10):
        return reciprocal_rank_fusion([self.bm25(query, 50), self.vector(query, 50)], k)[0]

    def weighted(self, query, k=10, alpha=0.5):
        return weighted_fusion(self.vector_scores(query), self.keyword.scores(query), alpha, k)[0]

    def reranked(self, query, k=10, fetch=20):
        """Order the hybrid candidates again: fused rank plus word-by-word match."""
        first = self.rrf(query, fetch)
        words, weights = self.embedder.encode_words(query)
        if len(words) == 0:
            return first[:k]
        match = [max_similarity(words, weights, self.words[d]) for d in first]
        second = first[np.argsort(-np.array(match), kind="stable")]
        return reciprocal_rank_fusion([first, second], k)[0]


def evaluate(search, queries, ids):
    """Share of questions with the right article first / in the top 5, and MRR."""
    out = {}
    ranks = []
    for q in queries:
        found = [ids[i] for i in search(q["query"])]
        ranks.append(found.index(q["relevant"]) + 1 if q["relevant"] in found else None)
    for t in [*TYPES, "all"]:
        r = [x for x, q in zip(ranks, queries) if t in ("all", q["type"])]
        out[t] = {"hit1": round(sum(x == 1 for x in r) / len(r), 4),
                  "hit5": round(sum(x is not None and x <= 5 for x in r) / len(r), 4),
                  "mrr": round(sum(1 / x for x in r if x) / len(r), 4), "count": len(r)}
    return out, ranks


def main():
    articles, queries, embedder = load()
    ids = [a["id"] for a in articles]
    s = ArticleSearch(articles, embedder)
    methods = {"BM25": s.bm25, "Vector": s.vector, "Hybrid (RRF)": s.rrf,
               "Hybrid (weighted)": s.weighted, "Hybrid (RRF) + rerank": s.reranked}
    results, ranks = {}, {}
    for name, search in methods.items():
        results[name], ranks[name] = evaluate(search, queries, ids)
        print(f"{name:24s}", {t: (v["hit1"], v["hit5"], v["mrr"]) for t, v in results[name].items()})
    alphas = [{"alpha": a / 10, **{t: v["mrr"] for t, v in evaluate(
        lambda q, a=a: s.weighted(q, alpha=a / 10), queries, ids)[0].items()}} for a in range(11)]
    per_query = [{**q, "ranks": {m: ranks[m][i] for m in methods}} for i, q in enumerate(queries)]
    save("hybrid.json", {"articles": len(articles), "results": results, "alphas": alphas,
                         "queries": per_query})


if __name__ == "__main__":
    main()
