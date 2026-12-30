import math

import numpy as np
import pytest

from vectorsearch import (BM25, ExactIndex, ExactReranker, HNSWIndex, IVFIndex, IVFPQIndex,
                          LSHIndex, PQIndex, ProductQuantizer, ScalarQuantizer, SQIndex,
                          during_search, max_similarity, normalize, post_filter, pre_filter,
                          recall_at_k, reciprocal_rank_fusion, weighted_fusion)

N, D, K = 2000, 32, 10


@pytest.fixture(scope="module")
def data():
    """Clustered unit vectors, similar in structure to real embeddings."""
    rng = np.random.default_rng(0)
    centres = rng.standard_normal((30, D))
    X = centres[rng.integers(30, size=N + 50)] + 0.6 * rng.standard_normal((N + 50, D))
    X = normalize(X)
    return X[:N], X[N:]


@pytest.fixture(scope="module")
def truth(data):
    X, Q = data
    exact = ExactIndex().build(X)
    return [exact.search(q, K)[0] for q in Q]


@pytest.fixture(scope="module")
def hnsw(data):
    return HNSWIndex(M=8, ef_construction=60, ef_search=60).build(data[0])


def recall(index, Q, truth, **kw):
    return recall_at_k([index.search(q, K, **kw)[0] for q in Q], truth)


# ---------------------------------------------------------------- exact
def test_exact_matches_scikit_learn(data, truth):
    neighbors = pytest.importorskip("sklearn.neighbors")
    X, Q = data
    ref = neighbors.NearestNeighbors(n_neighbors=K, algorithm="brute").fit(X)
    d, ids = ref.kneighbors(Q)
    assert all(np.array_equal(a, b) for a, b in zip(truth, ids))
    got = ExactIndex().build(X).search(Q[0], K)[1]
    assert np.allclose(got, d[0] ** 2, atol=1e-5)


def test_exact_order_is_cosine_order_for_unit_vectors(data, truth):
    X, Q = data
    assert np.array_equal(np.argsort(-(X @ Q[0]))[:K], truth[0])


@pytest.mark.parametrize("make", [
    lambda: ExactIndex(), lambda: LSHIndex(4, 6), lambda: IVFIndex(16, 4), lambda: SQIndex(),
    lambda: PQIndex(8, 64), lambda: IVFPQIndex(16, 4, 8, 64),
    lambda: HNSWIndex(M=8, ef_construction=40)],
    ids=["exact", "lsh", "ivf", "sq", "pq", "ivfpq", "hnsw"])
def test_results_are_sorted_unique_and_valid(data, make):
    X, Q = data
    index = make().build(X[:600])
    for q in Q[:10]:
        ids, d = index.search(q, K)
        assert len(ids) <= K and len(set(ids.tolist())) == len(ids)
        assert np.all(np.diff(d) >= -1e-6)
        assert np.all((ids >= 0) & (ids < 600))
    assert index.memory_bytes() > 0
    assert index.scored > 0


# ------------------------------------------------------- approximate search
def test_lsh_one_table_without_bits_is_exact(data, truth):
    X, Q = data
    assert recall(LSHIndex(n_tables=1, n_bits=0).build(X), Q, truth) == 1.0


def test_lsh_more_tables_find_more(data, truth):
    X, Q = data
    few, many = (recall(LSHIndex(t, 10).build(X), Q, truth) for t in (1, 16))
    assert many > few


def test_ivf_visiting_every_cell_is_exact(data, truth):
    X, Q = data
    index = IVFIndex(n_lists=20).build(X)
    assert recall(index, Q, truth, n_probe=20) == 1.0
    assert recall(index, Q, truth, n_probe=1) <= recall(index, Q, truth, n_probe=5)


def test_ivf_stores_every_vector_once(data):
    index = IVFIndex(n_lists=20).build(data[0])
    assert np.array_equal(np.sort(index.ids), np.arange(N))


def test_hnsw_recall_and_work(data, truth, hnsw):
    _, Q = data
    hnsw.scored = 0
    assert recall(hnsw, Q, truth, ef=100) > 0.97
    assert hnsw.scored / len(Q) < 0.6 * N
    assert recall(hnsw, Q, truth, ef=400) >= recall(hnsw, Q, truth, ef=10)


def test_hnsw_graph_is_valid(hnsw):
    assert hnsw.degree.max() <= hnsw.M0 and hnsw.degree.min() >= 1
    for node in range(N):
        links = hnsw._links(node, 0)
        assert node not in links and len(set(links.tolist())) == len(links)
    for upper, layer in enumerate(hnsw.upper, start=1):
        for links in layer.values():
            assert len(links) <= hnsw.M
            assert all(i in layer for i in links.tolist())   # links stay in the layer


def test_hnsw_finds_stored_vectors(data, hnsw):
    X, _ = data
    hits = [hnsw.search(X[i], 1)[0][0] == i for i in range(0, N, 20)]
    assert np.mean(hits) > 0.97


# ------------------------------------------------------------ quantization
def test_scalar_quantizer_error_is_at_most_half_a_step(data):
    X, _ = data
    sq = ScalarQuantizer().fit(X)
    codes = sq.encode(X)
    assert codes.dtype == np.uint8
    assert np.all(np.abs(sq.decode(codes) - X) <= sq.step / 2 + 1e-6)


def test_pq_table_lookup_equals_distance_to_decoded_vector(data):
    X, Q = data
    pq = ProductQuantizer(m=8, n_codes=64).fit(X)
    codes = pq.encode(X)
    direct = ((pq.decode(codes) - Q[0]) ** 2).sum(axis=1)
    assert np.allclose(pq.lookup(pq.distance_table(Q[0]), codes), direct, atol=1e-4)


def test_pq_encoding_picks_the_nearest_codeword(data):
    X, _ = data
    pq = ProductQuantizer(m=8, n_codes=16).fit(X)
    piece = X[5, 4:8]
    assert pq.encode(X[5:6])[0, 1] == ((pq.codebooks[1] - piece) ** 2).sum(1).argmin()


def test_more_pq_bytes_give_smaller_error(data):
    X, _ = data
    errors = []
    for m in (4, 8, 16):
        pq = ProductQuantizer(m, 64).fit(X)
        errors.append(((pq.decode(pq.encode(X)) - X) ** 2).sum(1).mean())
    assert errors[0] > errors[1] > errors[2]


def test_pq_rejects_impossible_cuts(data):
    with pytest.raises(ValueError):
        ProductQuantizer(m=7).fit(data[0])


def test_memory_order(data):
    X, _ = data
    size = {name: index.build(X).memory_bytes() for name, index in
            dict(exact=ExactIndex(), sq=SQIndex(), pq=PQIndex(8, 16)).items()}
    assert size["exact"] == 4 * N * D
    assert size["exact"] > 3.8 * size["sq"] and size["sq"] > size["pq"]


# -------------------------------------------------------------- reranking
def test_reranking_never_hurts_and_full_fetch_is_exact(data, truth):
    X, Q = data
    pq = PQIndex(4, 32).build(X)
    assert recall(ExactReranker(pq, X, 100), Q, truth) > recall(pq, Q, truth)
    assert recall(ExactReranker(pq, X, N), Q, truth) == 1.0


def test_max_similarity_by_hand():
    q = np.array([[1, 0], [0, 1]], dtype=float)
    doc = np.array([[1, 0], [0.6, 0.8]])
    assert max_similarity(q, np.ones(2), doc) == pytest.approx((1 + 0.8) / 2)
    assert max_similarity(q, np.array([3, 1]), doc) == pytest.approx((3 + 0.8) / 4)
    assert max_similarity(q, np.ones(2), np.empty((0, 2))) == 0.0


# -------------------------------------------------------------- filtering
def test_pre_filter_equals_exact_search_on_the_subset(data):
    X, Q = data
    mask = np.arange(N) % 7 == 0
    subset = np.flatnonzero(mask)
    want = subset[ExactIndex().build(X[subset]).search(Q[0], K)[0]]
    assert np.array_equal(pre_filter(ExactIndex().build(X), Q[0], K, mask)[0], want)


def test_filters_only_return_matching_items(data, hnsw):
    X, Q = data
    mask = np.arange(N) % 5 == 0
    ivf = IVFIndex(16, 8).build(X)
    for ids, _ in (post_filter(hnsw, Q[0], K, mask), during_search(hnsw, Q[0], K, mask),
                   during_search(ivf, Q[0], K, mask)):
        assert mask[ids].all()


def test_post_filter_runs_out_of_results(data):
    X, Q = data
    mask = np.zeros(N, dtype=bool)
    mask[::200] = True                                   # 0.5 % match
    exact = ExactIndex().build(X)
    assert len(post_filter(exact, Q[0], K, mask, fetch=100)[0]) < K
    assert len(pre_filter(exact, Q[0], K, mask)[0]) == K


# ----------------------------------------------------------------- hybrid
def test_bm25_by_hand():
    bm = BM25().build(["red apple", "red red car", "blue car"])
    df, n, tf, length, avg = 1, 3, 1, 2, 7 / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    want = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg))
    assert bm.scores("apple")[0] == pytest.approx(want, rel=1e-5)
    assert bm.search("red")[0].tolist() == [1, 0]        # twice beats once
    assert len(bm.search("banana")[0]) == 0


def test_bm25_keeps_codes_in_one_piece():
    bm = BM25().build(["error e-214 found", "error e-215 found"])
    assert bm.search("E-214")[0].tolist() == [0]


def test_rrf_by_hand():
    ids, s = reciprocal_rank_fusion([[7, 8, 9], [9, 7]], k=3)
    assert ids.tolist() == [7, 9, 8]
    assert s[0] == pytest.approx(1 / 61 + 1 / 62)


def test_weighted_fusion_extremes():
    v, w = np.array([0.1, 0.9, 0.5]), np.array([3.0, 0.0, 1.0])
    assert weighted_fusion(v, w, alpha=1)[0].tolist() == [1, 2, 0]
    assert weighted_fusion(v, w, alpha=0)[0].tolist() == [0, 2, 1]


def test_embedder_ignores_unknown_words():
    from vectorsearch import WordVectorEmbedder
    e = WordVectorEmbedder(["cat", "dog", "car"], np.eye(3)).fit(["cat dog", "car", "dog car"])
    assert e.words_of("The cat, E-214 and a DOG!") == ["cat", "dog"]
    assert np.allclose(np.linalg.norm(e.encode(["cat dog", "car"]), axis=1), 1, atol=1e-5)
    V, w = e.encode_words("e-214")
    assert len(V) == len(w) == 0
    assert np.allclose(e.encode(["e-214"]), 0)


def test_example_runs_with_any_encoder():
    """examples/real_embeddings.py with the built-in embedder as the model."""
    import json
    import sys
    from pathlib import Path
    from vectorsearch import WordVectorEmbedder
    sys.path.insert(0, "examples")
    from real_embeddings import main
    data = np.load("data/text_vectors.npz")
    articles = json.loads(Path("data/articles.json").read_text())
    embedder = WordVectorEmbedder(data["words"].tolist(), data["vectors"])
    embedder.fit([f"{a['title']}. {a['text']}" for a in articles])
    best = main("E-214", encode=embedder.encode, k=3)
    assert articles[best[0]]["id"] == "laptop-03"
