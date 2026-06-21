"""Pluggable vector-store adapter interface + a runnable in-memory implementation.

Every backend (Pinecone / Weaviate / Milvus / pgvector) implements the same
`VectorStore` ABC, so the pipeline is backend-agnostic. The in-memory store is
the one bundled and tested; the others are documented in references/adapters.md
with the exact methods to fill in.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .embeddings import cosine


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, items: list[dict]) -> None:
        """items: [{id, vector, text, metadata}]. Idempotent on id."""

    @abstractmethod
    def query(self, vector: list[float], top_k: int) -> list[dict]:
        """Return [{chunk_id, score, text, metadata}] sorted by score desc."""

    @abstractmethod
    def count(self) -> int:
        ...


class InMemoryStore(VectorStore):
    def __init__(self) -> None:
        self._items: dict[str, dict] = {}

    def upsert(self, items: list[dict]) -> None:
        for it in items:
            self._items[it["id"]] = it

    def query(self, vector: list[float], top_k: int) -> list[dict]:
        scored = [
            {
                "chunk_id": it["id"],
                "score": cosine(vector, it["vector"]),
                "text": it["text"],
                "metadata": it.get("metadata", {}),
            }
            for it in self._items.values()
        ]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._items)

    def texts(self) -> list[tuple[str, str]]:
        """(id, text) pairs — used to (re)build the sparse index."""
        return [(it["id"], it["text"]) for it in self._items.values()]
