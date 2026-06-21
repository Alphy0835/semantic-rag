"""Content-token extraction (RU/EN stopword removal).

Sentence selection, conflict detection and lexical re-rank must score on
CONTENT words, not function words — otherwise generic sentences ("This is the
...") match every query, which breaks abstain detection and citation accuracy.
BM25 keeps full tokens (its idf already discounts stopwords).
"""
from __future__ import annotations

from .bm25 import tokenize

STOP = {
    # English
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "i", "you", "we", "they", "he", "she", "do", "does", "did", "can", "could",
    "will", "would", "with", "as", "at", "by", "from", "into", "if", "how",
    "what", "which", "who", "when", "where", "why", "still", "have", "has", "my",
    # Russian
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "ее", "мне", "о", "из", "ему", "был", "для", "нужно", "это",
    "при", "от", "до", "или", "ещё", "еще",
}


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOP and len(t) > 1]
