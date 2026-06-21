"""Eval harness — the differentiator. Produces real numbers, fully offline.

Retrieval metrics (vs qrels): recall@k, MRR, nDCG@k.
Answer metrics: faithfulness, citation accuracy, answer relevance, abstain
correctness. Faithfulness/relevance use deterministic lexical proxies offline;
plug a Claude judge (references/models.md) for production-grade NLI scoring —
the metric functions take the per-claim verdicts either way.

Ablation runs dense / sparse / hybrid / hybrid+rerank over the same qrels so the
table proves whether the extra complexity pays off.
"""
from __future__ import annotations

import math
import re

from .embeddings import get_embedder
from .generation import generate
from .stopwords import content_tokens as tokenize
from .pipeline import RAGConfig, RAGPipeline, doc_of
from .schemas import EVAL_REPORT_SCHEMA, validate_or_raise


# --- retrieval metrics -------------------------------------------------------

def recall_at_k(retrieved_docs: list[str], gold_docs: set[str], k: int) -> float:
    if not gold_docs:
        return float("nan")
    hit = set(retrieved_docs[:k]) & gold_docs
    return len(hit) / len(gold_docs)


def reciprocal_rank(retrieved_docs: list[str], gold_docs: set[str]) -> float:
    for i, d in enumerate(retrieved_docs):
        if d in gold_docs:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved_docs: list[str], gold_docs: set[str], k: int) -> float:
    if not gold_docs:
        return float("nan")
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(retrieved_docs[:k]) if d in gold_docs)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_docs), k)))
    return dcg / ideal if ideal else 0.0


# --- answer metrics (offline proxies; swap judge() for an LLM) ----------------

_SEG = re.compile(r"(.+?)\s*\[#([\w\-:.]+)\]", re.DOTALL)


def faithfulness(answer: dict, support_by_id: dict[str, str], thresh: float = 0.6) -> float:
    """Fraction of CLAIMS grounded by THEIR OWN cited chunk.

    We split the answer into (sentence, [#cited_chunk]) pairs and check that the
    sentence's content tokens are mostly present in that chunk. This is the right
    granularity: a multi-sentence answer is faithful iff each sentence is backed
    by the chunk it cites — not iff one chunk covers the whole answer. With a
    Claude judge, replace the overlap test with a per-claim NLI entailment call.
    """
    if answer.get("abstained"):
        return 1.0  # abstaining is faithful by definition
    pairs = _SEG.findall(answer["answer"])
    if not pairs:
        return 0.0
    grounded = 0
    for sent, cid in pairs:
        claim = set(tokenize(sent))
        ctx = set(tokenize(support_by_id.get(cid, "")))
        if not claim:
            grounded += 1  # no content claim (e.g. "Sources conflict:") is vacuously fine
        elif ctx and len(claim & ctx) / len(claim) >= thresh:
            grounded += 1
    return grounded / len(pairs)


def citation_accuracy(answer: dict, gold_docs: set[str]) -> float:
    cites = answer.get("citations", [])
    if not cites:
        return float("nan") if not gold_docs else 0.0
    correct = sum(1 for c in cites if doc_of(c) in gold_docs)
    return correct / len(cites)


def answer_relevance(answer: dict, gold_answer: str) -> float:
    if not gold_answer:
        return float("nan")
    a = set(tokenize(answer["answer"]))
    g = set(tokenize(gold_answer))
    if not g:
        return float("nan")
    return len(a & g) / len(g)


def _mean(xs: list[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else 0.0


# --- driver ------------------------------------------------------------------

MODES = [
    ("dense", "dense", "none"),
    ("sparse", "sparse", "none"),
    ("hybrid", "hybrid", "none"),
    ("hybrid_rerank", "hybrid_rerank", "lexical"),
]


def evaluate(docs: list[dict], qrels: list[dict], *, k: int = 5, mode: str = "hybrid",
             reranker: str = "none", llm=None, embedder: str = "hashing",
             base_config: RAGConfig | None = None) -> dict:
    cfg = base_config or RAGConfig()
    cfg = RAGConfig(**{**cfg.__dict__, "mode": mode, "reranker": reranker, "top_k": k})
    pipe = RAGPipeline.from_corpus(docs, cfg, embedder=get_embedder(embedder), llm=llm)

    recalls, rrs, ndcgs, faiths, cites, rels, abst = [], [], [], [], [], [], []
    for q in qrels:
        gold = set(q.get("gold_docs", []))
        results = pipe.retrieve(q["question"], top_k=k)
        ret_docs = [doc_of(r["chunk_id"]) for r in results]
        ans = generate(q["question"], results, llm=llm, idf=pipe.bm25.idf, min_support=cfg.min_support)
        support_by_id = {r["chunk_id"]: r["text"] for r in results}

        if gold:  # in-base question
            recalls.append(recall_at_k(ret_docs, gold, k))
            rrs.append(reciprocal_rank(ret_docs, gold))
            ndcgs.append(ndcg_at_k(ret_docs, gold, k))
            faiths.append(faithfulness(ans, support_by_id))
            cites.append(citation_accuracy(ans, gold))
            rels.append(answer_relevance(ans, q.get("gold_answer", "")))
        else:  # out-of-base: correct behaviour is to abstain
            abst.append(1.0 if ans["abstained"] else 0.0)

    report = {
        "mode": mode if reranker == "none" else "hybrid_rerank",
        "recall_at_k": round(_mean(recalls), 4),
        "mrr": round(_mean(rrs), 4),
        "ndcg_at_k": round(_mean(ndcgs), 4),
        "faithfulness": round(_mean(faiths), 4),
        "citation_accuracy": round(_mean(cites), 4),
        "answer_relevance": round(_mean(rels), 4),
        "abstain_correct": round(_mean(abst), 4) if abst else 1.0,
        "n_queries": len(qrels),
        "k": k,
    }
    validate_or_raise(report, EVAL_REPORT_SCHEMA, "eval report")
    return report


def ablation(docs: list[dict], qrels: list[dict], *, k: int = 5, llm=None,
             embedder: str = "hashing") -> list[dict]:
    return [evaluate(docs, qrels, k=k, mode=m, reranker=r, llm=llm, embedder=embedder)
            for _, m, r in MODES]


def format_table(reports: list[dict]) -> str:
    cols = ["mode", "recall_at_k", "mrr", "ndcg_at_k", "faithfulness", "citation_accuracy", "answer_relevance", "abstain_correct"]
    head = ["mode", f"recall@{reports[0].get('k', '?')}", "MRR", "nDCG", "faith", "cite_acc", "ans_rel", "abstain"]
    widths = [max(len(head[i]), max(len(f"{r[cols[i]]}") for r in reports)) for i in range(len(cols))]
    line = lambda cells: " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))
    sep = "-+-".join("-" * w for w in widths)
    rows = [line(head), sep]
    for r in reports:
        rows.append(line([r[c] for c in cols]))
    return "\n".join(rows)
