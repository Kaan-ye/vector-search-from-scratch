# Vector Search from Scratch

Ten techniques behind fast AI search, written in plain NumPy, checked by 33
tests, measured on 100,000 real word vectors, and explained in an interactive
page and a PDF guide.

![The HNSW search on the companion page](docs/screenshot.png)

- **Interactive page:** [`docs/index.html`](docs/index.html). Open it in any browser. It works offline and runs the real algorithms on real vectors.
- **Guide (PDF):** [`docs/guide.pdf`](docs/guide.pdf). How each technique works, examples by hand, code, results, exercises.

## The ten techniques

| | Technique | File | Idea |
|---|---|---|---|
| Search | Exact nearest neighbour | `exact.py` | Compare with everything |
| | Approximate search (LSH) | `lsh.py` | Skip most vectors, accept a few misses |
| | HNSW | `hnsw.py` | Walk through a layered graph |
| | IVF | `ivf.py` | Search only the nearest cells |
| | IVF-PQ | `ivf_pq.py` | Nearest cells, compressed vectors |
| Compression | Scalar quantization | `quantization.py` | One byte per number |
| | Product quantization | `quantization.py` | One byte per group of numbers |
| Result quality | Hybrid search | `bm25.py`, `hybrid.py` | Merge keyword and vector results |
| | Metadata filtering | `filtering.py` | Before, after or during the search |
| | Reranking | `rerank.py` | A careful second look at a few candidates |

Every index has the same interface:

```python
from vectorsearch import HNSWIndex, IVFPQIndex, ExactReranker, normalize

X = normalize(vectors)                          # (n, d)
index = HNSWIndex(M=16).build(X)
ids, distances = index.search(X[0], k=10)       # nearest first

small = IVFPQIndex(n_lists=256, n_probe=32, m=20).build(X)
ids, distances = ExactReranker(small, X, fetch=100).search(X[0], k=10)
```

## Quick start

```bash
pip install -r requirements.txt
pytest                                  # 33 tests
python -m benchmarks.hybrid             # keyword against vector against hybrid search
```

Search the help articles with a transformer model (downloads about 90 MB):

```bash
pip install sentence-transformers
python examples/real_embeddings.py "my phone fell into water"
```

Reproduce all results:

```bash
python -m benchmarks.prepare_data       # optional: 100,000 vectors (110 MB download)
python -m benchmarks.speed              # several minutes: builds the HNSW graph
python -m benchmarks.memory
python -m benchmarks.filtering
python -m benchmarks.reranking
python -m benchmarks.plots              # charts in results/
python -m benchmarks.update_docs        # new numbers in docs/index.html
```

Without `prepare_data` the benchmarks use the 20,000 vectors in this repository,
so the numbers will differ from the ones below.

## Results

100,000 GloVe word vectors, 100 dimensions, one x86_64 CPU thread, NumPy 2.5.3.
Recall is recall@10: the share of the true ten nearest neighbours that were found.

### 1. Speed against accuracy

Cheapest tested setting with at least 95% recall (LSH: its best setting).

| Method | Recall | Vectors compared | Questions per second |
|---|---:|---:|---:|
| Exact | 100.0% | 100,000 | 521 |
| IVF | 97.6% | 13,261 | 1,535 |
| HNSW | 97.3% | 1,392 | 1,132 |
| LSH | 90.7% | 19,409 | 432 |

![Speed against accuracy](results/speed.png)

HNSW compares about ten times fewer vectors than IVF, but walks step by step in
Python, while IVF hands whole cells to NumPy. In C++ libraries HNSW is usually
the faster one. The number of comparisons shows the algorithm without that effect:

| Vectors | Exact | IVF | HNSW |
|---:|---:|---:|---:|
| 1,000 | 1,000 | 605 | 336 |
| 3,000 | 3,000 | 1,028 | 650 |
| 10,000 | 10,000 | 3,447 | 741 |
| 30,000 | 30,000 | 5,921 | 1,339 |
| 100,000 | 100,000 | 10,887 | 1,392 |

![Work against collection size](results/scaling.png)

### 2. Memory

| Method | Bytes per vector | Recall | Recall after reranking 100 |
|---|---:|---:|---:|
| Exact (float32) | 400 | 100.0% | 100.0% |
| SQ (int8) | 100 | 99.2% | 100.0% |
| PQ, 50 bytes | 51 | 89.8% | 100.0% |
| PQ, 25 bytes | 26 | 69.0% | 99.6% |
| PQ, 20 bytes | 21 | 64.1% | 98.6% |
| PQ, 10 bytes | 11 | 41.5% | 84.2% |
| IVF | 406.1 | 94.5% | 94.5% |
| IVF-PQ, 20 bytes | 27.1 | 65.6% | 94.2% |
| HNSW | 536.5 | 95.9% | 98.2% |

![Memory and recall](results/memory.png)

### 3. Filtering

Recall, with the number of compared vectors in brackets.

| Vectors that match | Filter first | During the HNSW search | Filter afterwards (100 fetched) |
|---:|---:|---:|---:|
| 50% | 100% (50,098) | 99% (2,912) | 96% (1,669) |
| 20% | 100% (20,127) | 99% (6,236) | 93% (1,669) |
| 10% | 100% (10,176) | 100% (10,720) | 84% (1,669) |
| 5% | 100% (4,998) | 100% (18,672) | 49% (1,669) |
| 2% | 100% (1,947) | 100% (37,245) | 20% (1,669) |
| 1% | 100% (987) | 100% (57,082) | 10% (1,669) |
| 0.1% | 100% (90) | 100% (100,080) | 0% (1,669) |

![Filtering](results/filtering.png)

Filtering afterwards runs out of results when few vectors match. Filtering during
the search stays accurate but ends up visiting most of the graph.

### 4. Hybrid search

96 help articles of an invented shop, 58 questions with one right answer each.
The table shows how often the right article came first.

| Method | Codes (15) | Paraphrases (21) | Code plus paraphrase (22) | All | All, top 5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 100% | 14% | 50% | 50% | 71% |
| Vector | 20% | 52% | 73% | 52% | 67% |
| Hybrid (RRF) | 100% | 29% | 73% | 64% | 84% |
| Hybrid (weighted) | 100% | 29% | 86% | 69% | 83% |
| Hybrid (RRF) + rerank | 100% | 43% | 73% | 69% | 88% |

![Hybrid search](results/hybrid.png)

Keywords and vectors fail on different questions, so together they do better.
On pure paraphrases, however, vectors alone beat every hybrid. The set is small
and its author wrote both articles and questions: read it as an illustration.

### 5. Reranking

IVF-PQ with 64 open cells. Ceiling (IVF without compression): 97.6%.

| Candidates reranked | 20 bytes per vector | 10 bytes per vector |
|---:|---:|---:|
| none | 66.4% | 47.6% |
| 10 | 66.4% | 47.6% |
| 20 | 85.2% | 63.0% |
| 50 | 95.3% | 79.9% |
| 100 | 97.1% | 88.2% |
| 200 | 97.4% | 93.4% |
| 500 | 97.6% | 96.7% |

![Reranking](results/reranking.png)

## Repository structure

```
vectorsearch/     the library, one file per technique
benchmarks/       five experiments, charts, page data
examples/         the same library with a transformer model
tests/            33 tests
data/             word vectors, help articles, questions
docs/             index.html, guide.pdf, screenshot.png
results/          measurements (JSON) and charts
```

## View the page online

GitHub shows HTML files as source code. To publish the page: **Settings → Pages →
Deploy from a branch**, branch `main`, folder `/docs`. It appears at
`https://<username>.github.io/<repository>/`.

## Limitations

- Teaching code in NumPy. Libraries such as FAISS and hnswlib are far faster.
- Indexes are built once: no updates, deletions or saving to disk.
- Word vectors have 100 dimensions; text embeddings often have 384 to 3,072.
- Texts are embedded by averaging word vectors, which is much simpler than a transformer.

## License

Code: MIT. The word vectors in `data/` come from GloVe (Public Domain Dedication
and License), via the npm package `wink-embeddings-sg-100d` (MIT).
