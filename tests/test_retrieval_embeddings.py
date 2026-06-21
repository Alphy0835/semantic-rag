from rag.bm25 import BM25Index
from rag.embeddings import HashingEmbedder, cosine
from rag.retrieval import lexical_rerank, rrf_fuse


def test_embedding_deterministic_and_normalised():
    e = HashingEmbedder(dim=128, ngram=3)
    a1 = e.embed(["привет мир hello world"])[0]
    a2 = e.embed(["привет мир hello world"])[0]
    assert a1 == a2  # deterministic
    assert abs(sum(x * x for x in a1) - 1.0) < 1e-6  # L2-normalised


def test_embedding_similarity_orders_correctly():
    e = HashingEmbedder(dim=512)
    q = e.embed(["API key rotation policy"])[0]
    near = e.embed(["rotate the API key every 90 days"])[0]
    far = e.embed(["the price of the pro tier per month"])[0]
    assert cosine(q, near) > cosine(q, far)


def test_bm25_ranks_exact_term_first():
    idx = BM25Index().fit([("d1", "reciprocal rank fusion combines lists"),
                            ("d2", "chunk overlap is eighty characters")])
    top = idx.query("fusion", top_k=1)
    assert top and top[0]["chunk_id"] == "d1"


def test_bm25_idf_positive():
    idx = BM25Index().fit([("d1", "common word"), ("d2", "common token")])
    assert all(v >= 0 for v in idx.idf.values())


def test_rrf_fuse_rewards_top_ranks():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "c"]], k=60)
    assert fused["a"] > fused["c"] and fused["b"] > fused["c"]


def test_lexical_rerank_reorders():
    cands = [{"chunk_id": "x", "text": "unrelated content about pricing"},
             {"chunk_id": "y", "text": "rotate the API key every ninety days"}]
    out = lexical_rerank("how often rotate API key", cands)
    assert out[0]["chunk_id"] == "y"
