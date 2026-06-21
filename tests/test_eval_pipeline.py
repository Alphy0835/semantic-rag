import os

from rag.eval import (ablation, answer_relevance, evaluate, faithfulness,
                      ndcg_at_k, recall_at_k, reciprocal_rank)
from rag.io_utils import load_corpus, load_qrels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "references", "corpus")
QRELS = os.path.join(ROOT, "references", "qrels.json")


def test_recall_mrr_ndcg_known_values():
    gold = {"a"}
    assert recall_at_k(["a", "b"], gold, 5) == 1.0
    assert recall_at_k(["b", "c"], gold, 5) == 0.0
    assert reciprocal_rank(["b", "a"], gold) == 0.5
    assert abs(ndcg_at_k(["a"], gold, 5) - 1.0) < 1e-9


def test_faithfulness_full_for_extractive_answer():
    ans = {"answer": "Rotate the key every 90 days. [#auth::0]", "citations": ["auth::0"], "abstained": False}
    assert faithfulness(ans, {"auth::0": "Rotate the API key every 90 days for safety."}) == 1.0


def test_faithfulness_zero_for_unsupported_claim():
    ans = {"answer": "The moon is made of cheese. [#auth::0]", "citations": ["auth::0"], "abstained": False}
    assert faithfulness(ans, {"auth::0": "Rotate the API key every 90 days."}) == 0.0


def test_abstain_is_faithful():
    assert faithfulness({"abstained": True, "answer": "I don't know", "citations": []}, {}) == 1.0


def test_end_to_end_eval_meets_thresholds():
    docs, qrels = load_corpus(CORPUS), load_qrels(QRELS)
    rep = evaluate(docs, qrels, k=5, mode="hybrid_rerank", reranker="lexical")
    assert rep["recall_at_k"] >= 0.9
    assert rep["mrr"] >= 0.85
    assert rep["faithfulness"] >= 0.95
    assert rep["citation_accuracy"] >= 0.85   # IDF-weighted citation fix
    # Far out-of-base abstains deterministically; the close distractor (q11) needs
    # the LLM context-sufficiency gate, so offline abstain_correct sits at 0.5.
    assert rep["abstain_correct"] >= 0.5


def test_ablation_rerank_beats_baseline():
    docs, qrels = load_corpus(CORPUS), load_qrels(QRELS)
    reps = {r["mode"]: r for r in ablation(docs, qrels, k=5)}
    # re-ranking must not hurt and should lift top-rank metrics
    assert reps["hybrid_rerank"]["recall_at_k"] >= reps["dense"]["recall_at_k"]
    assert reps["hybrid_rerank"]["mrr"] >= reps["dense"]["mrr"]
