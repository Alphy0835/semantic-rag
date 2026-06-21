"""Model-agnostic embedding interface + a deterministic offline default.

The default `HashingEmbedder` works on raw unicode char n-grams, so it is
multilingual (RU/EN/mixed) and needs no network or model download — the whole
eval harness runs offline and reproducibly. Swap in a real multilingual model
(see references/models.md) by implementing `Embedder.embed`.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from .stopwords import content_tokens

_WORD = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def _char_ngrams(text: str, n: int) -> list[str]:
    text = " " + text.lower().strip() + " "
    if len(text) < n:
        return [text]
    return [text[i : i + n] for i in range(len(text) - n + 1)]


class HashingEmbedder:
    """Hashed char-n-gram TF vector, L2-normalised. Cosine ~ shared-ngram overlap.

    Deterministic and language-agnostic. `dim` trades collisions vs memory.
    """

    def __init__(self, dim: int = 512, ngram: int = 3) -> None:
        self.dim = dim
        self.ngram = ngram

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for gram in _char_ngrams(text, self.ngram):
            h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0  # signed hashing reduces collisions
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return vec
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are L2-normalised


class LSAEmbedder:
    """Latent Semantic Analysis: TF-IDF term-document matrix -> truncated SVD.

    Unlike `HashingEmbedder` (char-ngram surface form), LSA learns from the
    corpus that words appearing in similar contexts ('price'/'cost',
    'restore'/'recover') are semantically close, even when they share no
    characters. This makes the dense channel diverge from lexical BM25 — which
    is what hybrid fusion needs to add value. Must be `fit` on the corpus first
    (the pipeline does this automatically when the embedder exposes `fit`).

    Offline, deterministic, numpy-only — a genuine semantic signal without any
    model download. It does NOT bridge languages (no aligned RU/EN data), so use
    a real multilingual model for cross-lingual prod (references/models.md).
    """

    def __init__(self, dim: int = 64) -> None:
        import numpy as np
        self._np = np
        self.dim = dim
        self.vocab: dict[str, int] = {}
        self.idf = None
        self.term_vectors = None  # (V, k)

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        np = self._np
        docs = [content_tokens(t) for t in texts]
        vocab = sorted({tok for d in docs for tok in d})
        self.vocab = {t: i for i, t in enumerate(vocab)}
        V, D = len(vocab), len(docs)
        if V == 0 or D == 0:
            self.term_vectors = np.zeros((V, 1))
            self.idf = np.zeros(V)
            return self
        tf = np.zeros((V, D))
        for j, d in enumerate(docs):
            for tok in d:
                tf[self.vocab[tok], j] += 1.0
        df = (tf > 0).sum(axis=1)
        self.idf = np.log((1 + D) / (1 + df)) + 1.0
        tfidf = tf * self.idf[:, None]
        u, s, _ = np.linalg.svd(tfidf, full_matrices=False)
        k = min(self.dim, len(s))
        self.term_vectors = u[:, :k] * s[:k]  # (V, k) latent term vectors
        return self

    def embed(self, texts: list[str]) -> list[list[float]]:
        np = self._np
        if self.term_vectors is None:
            raise RuntimeError("LSAEmbedder.embed before fit")
        out = []
        for t in texts:
            vec = np.zeros(self.term_vectors.shape[1])
            for tok in content_tokens(t):
                i = self.vocab.get(tok)
                if i is not None:
                    vec += self.idf[i] * self.term_vectors[i]  # tf-idf-weighted fold-in
            n = float(np.linalg.norm(vec))
            out.append((vec / n).tolist() if n else vec.tolist())
        return out


def get_embedder(name: str = "hashing", **kw) -> Embedder:
    """Factory. Bundled offline embedders: 'hashing' (lexical), 'lsa' (semantic)."""
    if name == "hashing":
        return HashingEmbedder(**kw)
    if name == "lsa":
        return LSAEmbedder(**kw)
    raise ValueError(
        f"Unknown embedder {name!r}. Bundled: 'hashing', 'lsa'. "
        "For OpenAI/Cohere/sentence-transformers see references/models.md."
    )
