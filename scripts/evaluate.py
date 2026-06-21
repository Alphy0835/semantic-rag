#!/usr/bin/env python3
"""Run the eval harness over a corpus + qrels and print the ablation table.

    python scripts/evaluate.py --corpus references/corpus --qrels references/qrels.json [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rag.eval import ablation, format_table  # noqa: E402
from rag.io_utils import load_corpus, load_qrels  # noqa: E402
from rag.llm import get_llm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--llm", default="offline", choices=["offline", "claude"])
    ap.add_argument("--embedder", default="hashing", choices=["hashing", "lsa"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    reports = ablation(load_corpus(args.corpus), load_qrels(args.qrels), k=args.k,
                       llm=get_llm(args.llm), embedder=args.embedder)
    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))
    else:
        print(format_table(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
