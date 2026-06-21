"""Load a corpus directory of .md/.txt files and a qrels.json. Content is DATA."""
from __future__ import annotations

import json
import pathlib


def load_corpus(path: str) -> list[dict]:
    p = pathlib.Path(path)
    files = sorted([*p.glob("*.md"), *p.glob("*.txt")]) if p.is_dir() else [p]
    return [{"doc_id": f.stem, "text": f.read_text(encoding="utf-8"), "source": str(f)} for f in files]


def load_qrels(path: str) -> list[dict]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
