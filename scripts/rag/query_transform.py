"""Optional query transformation to lift recall.

- multi_query: produce paraphrases / sub-questions and union their hits. Offline
  it splits multi-hop questions on conjunctions (and / и / + ?); with an LLM it
  asks for paraphrases.
- hyde: generate a hypothetical answer and embed THAT (better dense recall).
  Needs an LLM; offline it is a no-op returning the original query.

All transforms return a list of query strings; the retriever unions their pools.
"""
from __future__ import annotations

import re

_SPLIT = re.compile(r"\s+(?:and|и|а также|or|или)\s+|\?\s+|;\s*", re.IGNORECASE)


def multi_query(query: str, llm=None, n: int = 3) -> list[str]:
    if llm is not None:
        system = (
            "Rewrite the user question into up to {n} diverse search queries "
            "(paraphrases and sub-questions). One per line, no numbering."
        ).format(n=n)
        raw = llm.complete(system, query).strip()
        if raw:
            qs = [q.strip() for q in raw.splitlines() if q.strip()]
            return [query] + qs[: n - 1]
    # Offline deterministic fallback: decompose multi-hop questions.
    parts = [p.strip(" ?.") for p in _SPLIT.split(query) if len(p.strip()) > 2]
    seen, out = set(), [query]
    for p in parts:
        if p.lower() != query.lower() and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out[:n]


def hyde(query: str, llm=None) -> list[str]:
    if llm is not None:
        system = "Write a short, factual passage that would answer the question. Passage only."
        raw = llm.complete(system, query).strip()
        if raw:
            return [query, raw]
    return [query]  # offline: cannot hallucinate a doc, so no-op
