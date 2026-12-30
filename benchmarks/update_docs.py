"""Fill docs/index.html with the measured results and the live demo data.

    python -m benchmarks.update_docs

Run it after the benchmarks. The page then needs no server and no internet:
word vectors (as one byte per number, using this repository's own scalar
quantizer), a product quantizer, the articles and all results are inside it.
"""
import base64
import json
import re
import textwrap
from pathlib import Path

import numpy as np

from vectorsearch import ProductQuantizer, ScalarQuantizer, normalize
from vectorsearch.bm25 import STOPWORDS

from .hybrid import ArticleSearch, load

PAGE = Path("docs/index.html")

SNIPPETS = {  # name: (file, first line contains, last line contains)
    "exact": ("exact.py", "distances = self.sq - 2", "return best, distances"),
    "ann": ("lsh.py", "side = planes @ q", "found += [table"),
    "hnsw": ("hnsw.py", "while frontier:", "heapq.heappop(best)"),
    "ivf": ("ivf.py", "for cell in self.nearest_cells", "self.scored += int"),
    "ivfpq": ("ivf_pq.py", "def _store", "return self.quantizer.lookup"),
    "sq": ("quantization.py", "def fit(self, X):", "return codes.astype"),
    "pq": ("quantization.py", "def distance_table", "return table.ravel()"),
    "hybrid": ("hybrid.py", "scores = {}", "best = sorted"),
    "filtering": ("filtering.py", "def pre_filter", "allowed_mask=mask)"),
    "rerank": ("rerank.py", "ids, _ = self.index.search", "return ids[best]"),
}


def snippet(name):
    file, first, last = SNIPPETS[name]
    lines = Path("vectorsearch", file).read_text().splitlines()
    a = next(i for i, l in enumerate(lines) if first in l)
    b = next(i for i, l in enumerate(lines) if i >= a and last in l)
    return re.sub(r"\n{3,}", "\n\n", textwrap.dedent("\n".join(lines[a:b + 1])))


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def demo_data():
    articles, queries, embedder = load()
    search = ArticleSearch(articles, embedder)
    needed = set()
    for text in search.texts + [q["query"] for q in queries]:
        needed.update(embedder.words_of(text))
    common = [w for w in Path("data/common_words.txt").read_text().split()
              if w not in STOPWORDS and w in embedder.vocab]
    words = sorted(needed | set(common))
    raw = embedder.vectors[[embedder.vocab[w] for w in words]]
    sq = ScalarQuantizer().fit(raw)
    unit = normalize(sq.decode(sq.encode(raw)))
    pq = ProductQuantizer(20, 256).fit(unit)
    return {
        "words": words, "low": sq.low.round(5).tolist(), "step": sq.step.round(7).tolist(),
        "vectors": b64(sq.encode(raw)), "pq_codes": b64(pq.encode(unit)),
        "pq_books": b64(pq.codebooks.astype(np.float32)),
        "common": np.round(embedder.common, 5).tolist(),
        "weights": {w: round(v, 5) for w, v in embedder.weights.items()},
        "stopwords": sorted(STOPWORDS), "articles": articles, "queries": queries,
        "code": {k: {"file": "vectorsearch/" + SNIPPETS[k][0], "text": snippet(k)} for k in SNIPPETS},
    }


def results():
    out = {}
    for name in ("speed", "memory", "filtering", "hybrid", "reranking"):
        path = Path("results", name + ".json")
        out[name] = json.loads(path.read_text()) if path.exists() else None
    return out


def main():
    page = PAGE.read_text()
    for block, data in (("demo-data", demo_data()), ("results-data", results())):
        text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
        page, n = re.subn(rf'(<script id="{block}" type="application/json">).*?(</script>)',
                          lambda m: m.group(1) + text + m.group(2), page, flags=re.S)
        if n != 1:
            raise SystemExit(f"block {block} not found in {PAGE}")
    PAGE.write_text(page)
    print(f"updated {PAGE} ({len(page) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
