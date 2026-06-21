"""Sparse retrieval (BM25 Okapi) — pure stdlib, deterministic.

Word-level lexical matching complements the dense channel: BM25 nails exact
terms, codes, and rare tokens that embeddings smear. Unicode \\w tokenizer
handles RU/EN.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self.docs: list[list[str]] = []
        self.df: Counter = Counter()
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0

    def fit(self, items: list[tuple[str, str]]) -> "BM25Index":
        self.ids = [i for i, _ in items]
        self.docs = [tokenize(t) for _, t in items]
        self.df = Counter()
        for toks in self.docs:
            for term in set(toks):
                self.df[term] += 1
        n = max(len(self.docs), 1)
        # BM25+ idf (always positive), avoids negative scores on common terms.
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in self.df.items()}
        self.avgdl = sum(len(d) for d in self.docs) / n if self.docs else 0.0
        return self

    def query(self, text: str, top_k: int) -> list[dict]:
        q = tokenize(text)
        scores: list[dict] = []
        for cid, toks in zip(self.ids, self.docs):
            tf = Counter(toks)
            dl = len(toks)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf[term] + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += idf * (tf[term] * (self.k1 + 1)) / denom
            if s > 0:
                scores.append({"chunk_id": cid, "score": s})
        scores.sort(key=lambda r: r["score"], reverse=True)
        return scores[:top_k]
