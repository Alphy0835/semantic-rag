#!/usr/bin/env python3
"""Ingest a corpus and answer one question with citations (JSON or text).

    python scripts/query.py --corpus references/corpus -q "..." [--json] [--mode hybrid_rerank]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rag.io_utils import load_corpus  # noqa: E402
from rag.llm import get_llm  # noqa: E402
from rag.pipeline import RAGConfig, RAGPipeline  # noqa: E402
from rag.schemas import ANSWER_SCHEMA, validate_or_raise  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("-q", "--question", required=True)
    ap.add_argument("--mode", default="hybrid_rerank")
    ap.add_argument("--reranker", default="lexical")
    ap.add_argument("--query-transform", default="none", choices=["none", "multi", "hyde"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--llm", default="offline", choices=["offline", "claude"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    cfg = RAGConfig(mode=args.mode, reranker=args.reranker, query_transform=args.query_transform, top_k=args.k)
    pipe = RAGPipeline.from_corpus(load_corpus(args.corpus), cfg, llm=get_llm(args.llm))
    ans = pipe.answer(args.question)
    validate_or_raise(ans, ANSWER_SCHEMA, "answer")

    if args.json:
        ans.pop("support", None)
        print(json.dumps(ans, ensure_ascii=False, indent=2))
    else:
        print(ans["answer"])
        print(f"\n[citations: {', '.join(ans['citations']) or 'none'} | abstained={ans['abstained']} | conflict={ans['conflict']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
