"""Proof-of-mechanism tests: RRF fusion, conflict citation, LSA semantics.

The corpus eval shows hybrid does NOT beat the best single channel (the channels
agree on this small corpus). These tests prove the *machinery* is correct and pin
down the exact condition under which fusion pays off — complementary channel
errors — so the honest finding is grounded, not just asserted.
"""
import os

from rag.embeddings import LSAEmbedder, cosine, get_embedder
from rag.io_utils import load_corpus, load_qrels
from rag.pipeline import RAGConfig, RAGPipeline, doc_of
from rag.retrieval import rrf_fuse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "references", "corpus")


def test_rrf_beats_both_channels_on_complementary_errors():
    """The condition for hybrid value: each channel ranks one gold doc high and
    the other low, with DIFFERENT distractors. RRF then surfaces both golds above
    every distractor — beating either channel alone. This is what a small,
    lexically-aligned corpus lacks (channels agree), and what scale provides."""
    gold = {"g1", "g2"}
    dense = ["g1", "dA1", "dA2", "g2"]   # g1 high, g2 deep
    sparse = ["g2", "dB1", "dB2", "g1"]  # g2 high, g1 deep (distinct distractors)

    def recall_at_2(ranking):
        return len(set(ranking[:2]) & gold) / len(gold)

    fused = rrf_fuse([dense, sparse], k=60)
    hybrid = sorted(fused, key=lambda c: fused[c], reverse=True)

    assert recall_at_2(dense) == 0.5
    assert recall_at_2(sparse) == 0.5
    assert recall_at_2(hybrid) == 1.0  # fusion recovers BOTH golds


def test_rrf_cannot_help_when_channels_agree():
    """Honest negative: when both channels produce the same ranking (the small-
    corpus regime), RRF reproduces it — no free lunch."""
    ranking = ["g1", "x", "y", "g2"]
    fused = rrf_fuse([ranking, list(ranking)], k=60)
    assert sorted(fused, key=lambda c: fused[c], reverse=True) == ranking


def test_conflict_cites_both_sources_not_averaged():
    pipe = RAGPipeline.from_corpus(load_corpus(CORPUS),
                                   RAGConfig(mode="hybrid_rerank", reranker="lexical"))
    ans = pipe.answer("What is the Atlas free tier daily request limit?")
    docs = {doc_of(c) for c in ans["citations"]}
    assert {"limits_v1", "limits_v2"} <= docs   # BOTH conflicting sources cited
    assert ans["conflict"] is True
    assert "1000" in ans["answer"] and "5000" in ans["answer"]  # neither value dropped


def test_lsa_requires_fit_then_is_deterministic_and_normalised():
    e = LSAEmbedder(dim=8)
    try:
        e.embed(["x"]); assert False, "embed before fit should raise"
    except RuntimeError:
        pass
    e.fit(["the cat sat", "the dog ran", "stocks and markets rose"])
    v1 = e.embed(["the cat sat"])[0]
    v2 = e.embed(["the cat sat"])[0]
    assert v1 == v2                                   # deterministic
    assert abs(sum(x * x for x in v1) - 1.0) < 1e-6   # L2-normalised


def test_lsa_is_semantic_not_surface_form():
    """LSA groups words by shared context. A query about pricing lands on the
    pricing doc even though the channels are latent, not lexical."""
    e = get_embedder("lsa", dim=16)
    docs = ["Atlas pricing: the Pro tier costs money per month",
            "Atlas authentication uses an API key rotated regularly"]
    e.fit(docs)
    q, dprice, dauth = e.embed(["how much does the tier cost"]), None, None
    dprice, dauth = e.embed([docs[0]])[0], e.embed([docs[1]])[0]
    assert cosine(q[0], dprice) > cosine(q[0], dauth)
