#!/usr/bin/env python3
"""Ingest a corpus into the (in-memory) index and report chunk stats.

    python scripts/ingest.py --corpus references/corpus --strategy recursive --chunk-size 500 --overlap 80

Validates every produced chunk against CHUNK_SCHEMA (rule 3). With a persistent
backend (references/adapters.md) this is where you would upsert and exit.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rag.io_utils import load_corpus  # noqa: E402
from rag.pipeline import RAGConfig, RAGPipeline  # noqa: E402
from rag.schemas import CHUNK_SCHEMA, validate_or_raise  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--strategy", default="recursive", choices=["recursive", "semantic"])
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=80)
    args = ap.parse_args()

    cfg = RAGConfig(chunk_strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap)
    docs = load_corpus(args.corpus)
    pipe = RAGPipeline.from_corpus(docs, cfg)

    for cid, text in pipe.texts.items():
        doc_id = cid.split("::", 1)[0]
        validate_or_raise({"id": cid, "text": text, "metadata": {"doc_id": doc_id}}, CHUNK_SCHEMA, cid)

    print(f"docs={len(docs)} chunks={pipe.store.count()} strategy={args.strategy} "
          f"chunk_size={args.chunk_size} overlap={args.overlap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
