"""Use the library with a transformer embedding model on the help articles.

    pip install sentence-transformers
    python examples/real_embeddings.py "my phone fell into water"

The first run downloads the model (about 90 MB). Replace the articles with
your own texts to search them.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vectorsearch import BM25, HNSWIndex, normalize, reciprocal_rank_fusion  # noqa: E402

ARTICLES = Path(__file__).resolve().parent.parent / "data" / "articles.json"


def load_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2").encode


def main(query, encode=None, k=5):
    encode = encode or load_encoder()
    articles = json.loads(ARTICLES.read_text())
    texts = [f"{a['title']}. {a['text']}" for a in articles]
    index = HNSWIndex(M=16).build(normalize(encode(texts)))
    keyword = BM25().build(texts)

    by_meaning, _ = index.search(normalize(encode([query]))[0], 20)
    by_words, _ = keyword.search(query, 20)
    best, _ = reciprocal_rank_fusion([by_words, by_meaning], k)
    for place, i in enumerate(best, 1):
        print(f"{place}. [{articles[i]['category']}] {articles[i]['title']}")
    return best


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "my phone fell into water")
