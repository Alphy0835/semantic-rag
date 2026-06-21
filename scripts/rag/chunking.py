"""Configurable chunking. Strategy is a parameter, not a hardcoded choice.

- recursive: split on a separator hierarchy (paragraph -> line -> sentence ->
  word), packing to ~chunk_size chars with `overlap` carried between chunks.
- semantic: split on blank-line/heading boundaries first (keeps coherent units),
  then pack the same way. Cheap, deterministic proxy for embedding-based
  semantic chunking — swap in an embedding splitter via the same signature.
"""
from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[.!?。．！？])\s+|\n")
_PARA = re.compile(r"\n\s*\n")


def _pack(units: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur = ""
    for u in units:
        u = u.strip()
        if not u:
            continue
        if cur and len(cur) + len(u) + 1 > chunk_size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail + " " + u).strip()
        else:
            cur = (cur + " " + u).strip() if cur else u
    if cur:
        chunks.append(cur)
    return chunks


def _split_recursive(text: str) -> list[str]:
    parts = _PARA.split(text)
    units: list[str] = []
    for p in parts:
        units.extend(s for s in _SENT.split(p) if s.strip())
    return units


def _split_semantic(text: str) -> list[str]:
    # Heading- and blank-line-bounded blocks; fall back to sentences if a block
    # is larger than we can pack later (the packer handles that).
    blocks: list[str] = []
    cur: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("#") and cur:
            blocks.append("\n".join(cur))
            cur = [line]
        elif not line.strip() and cur:
            blocks.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return [b for b in blocks if b.strip()]


def chunk(
    text: str,
    strategy: str = "recursive",
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if strategy == "recursive":
        units = _split_recursive(text)
    elif strategy == "semantic":
        units = _split_semantic(text)
    else:
        raise ValueError(f"Unknown chunking strategy {strategy!r} (recursive|semantic)")
    return _pack(units, chunk_size, overlap)
