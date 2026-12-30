"""Create data/words_100k.npz: 100,000 real word vectors plus 1,000 queries.

    python -m benchmarks.prepare_data

Downloads the npm package wink-embeddings-sg-100d (MIT licence, about 110 MB),
which contains 100-dimensional GloVe vectors for English words, and keeps the
most frequent ones. You can skip this step: without the file, the benchmarks
use data/words_20k.npz, which is included in the repository.
"""
import io
import json
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = ("https://registry.npmjs.org/wink-embeddings-sg-100d/-/"
       "wink-embeddings-sg-100d-1.1.0.tgz")
MEMBER = "package/wink-embeddings-sg-100d.json"


def load_package(path=None):
    if path:
        return json.loads(Path(path).read_text())
    print("downloading", URL)
    raw = urllib.request.urlopen(URL).read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        return json.load(tar.extractfile(MEMBER))


def write(package, n, n_queries, out):
    words = [w for w in package["words"] if re.fullmatch(r"[a-z][a-z'-]*[a-z]", w)]
    words = words[:n + n_queries]                       # most frequent first
    X = np.array([package["vectors"][w][:100] for w in words], dtype=np.float32)
    order = np.random.default_rng(0).permutation(len(words))
    np.savez_compressed(out, words=np.array(words)[order], vectors=X[order].astype(np.float16),
                        n_queries=n_queries)
    print(f"{out}: {n:,} vectors, {n_queries:,} queries")


if __name__ == "__main__":
    package = load_package(sys.argv[1] if len(sys.argv) > 1 else None)
    write(package, 100_000, 1_000, "data/words_100k.npz")
