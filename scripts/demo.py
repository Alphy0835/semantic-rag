#!/usr/bin/env python3
"""One-command demo: ingest the bundled corpus, answer a question with citations,
and print the retrieval/answer metrics + the dense/sparse/hybrid/+rerank ablation.

    python scripts/demo.py
    python scripts/demo.py --question "How long do I have to restore a dataset?"

Runs fully offline (deterministic hashing embedder + extractive generator). Set
ANTHROPIC_API_KEY and pass --llm claude to route generation/judge through Claude.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rag.embeddings import get_embedder  # noqa: E402
from rag.eval import ablation, evaluate, format_table  # noqa: E402
from rag.io_utils import load_corpus, load_qrels  # noqa: E402
from rag.llm import get_llm  # noqa: E402
from rag.pipeline import RAGConfig, RAGPipeline  # noqa: E402
from rag.schemas import ANSWER_SCHEMA, validate_or_raise  # noqa: E402

ROOT = os.path.dirname(HERE)
CORPUS = os.path.join(ROOT, "references", "corpus")
QRELS = os.path.join(ROOT, "references", "qrels.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default="What is the Atlas free tier daily request limit?")
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--qrels", default=QRELS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--llm", default="offline", choices=["offline", "claude"])
    ap.add_argument("--embedder", default="hashing", choices=["hashing", "lsa"])
    args = ap.parse_args()

    docs = load_corpus(args.corpus)
    qrels = load_qrels(args.qrels)
    llm = get_llm(args.llm)

    print(f"# Corpus: {len(docs)} docs from {args.corpus}")
    print(f"# Mode: hybrid+rerank | embedder: {args.embedder} | LLM: {getattr(llm, 'name', args.llm)}\n")

    pipe = RAGPipeline.from_corpus(docs, RAGConfig(mode="hybrid_rerank", reranker="lexical", top_k=args.k),
                                   embedder=get_embedder(args.embedder), llm=llm)
    ans = pipe.answer(args.question)
    validate_or_raise(ans, ANSWER_SCHEMA, "answer")

    print(f"Q: {args.question}")
    print(f"A: {ans['answer']}")
    print(f"   citations: {ans['citations']}  abstained={ans['abstained']}  conflict={ans['conflict']}\n")

    print("## Metrics (hybrid+rerank)")
    rep = evaluate(docs, qrels, k=args.k, mode="hybrid_rerank", reranker="lexical", llm=llm, embedder=args.embedder)
    for key in ("recall_at_k", "mrr", "ndcg_at_k", "faithfulness", "citation_accuracy", "answer_relevance", "abstain_correct"):
        print(f"  {key:20s}: {rep[key]}")

    print("\n## Ablation — does the complexity pay off?")
    print(format_table(ablation(docs, qrels, k=args.k, llm=llm, embedder=args.embedder)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
