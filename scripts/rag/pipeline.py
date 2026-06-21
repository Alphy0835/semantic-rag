"""End-to-end RAG pipeline wiring ingestion -> retrieval -> generation.

Everything tunable is on `RAGConfig` (rule 6: parameterised, not hardcoded).
Chunk ids are `{doc_id}::{index}` so eval can map a retrieved chunk back to its
source document.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import query_transform as qt
from .bm25 import BM25Index
from .chunking import chunk as chunk_text
from .embeddings import Embedder, get_embedder
from .generation import generate
from .lang import detect_lang
from .retrieval import HybridRetriever, lexical_rerank, llm_rerank
from .store import InMemoryStore, VectorStore


@dataclass
class RAGConfig:
    chunk_strategy: str = "recursive"      # recursive | semantic
    chunk_size: int = 500
    overlap: int = 80
    pool: int = 20                          # candidates pulled per channel
    rrf_k: int = 60
    top_k: int = 5
    score_threshold: float = 0.0
    mode: str = "hybrid"                    # dense | sparse | hybrid | hybrid_rerank
    reranker: str = "lexical"               # lexical | llm | none
    query_transform: str = "none"           # none | multi | hyde
    min_support: float = 0.12


def doc_of(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0]


class RAGPipeline:
    def __init__(self, config: RAGConfig, embedder: Embedder, store: VectorStore, llm=None) -> None:
        self.config = config
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.bm25 = BM25Index()
        self.texts: dict[str, str] = {}
        self.retriever: HybridRetriever | None = None

    @classmethod
    def from_corpus(cls, docs: list[dict], config: RAGConfig | None = None, embedder=None, llm=None) -> "RAGPipeline":
        """docs: [{doc_id, text, source?}]."""
        config = config or RAGConfig()
        embedder = embedder or get_embedder("hashing")
        self = cls(config, embedder, InMemoryStore(), llm)
        self.ingest(docs)
        return self

    def ingest(self, docs: list[dict]) -> int:
        items, texts = [], {}
        for d in docs:
            pieces = chunk_text(d["text"], self.config.chunk_strategy, self.config.chunk_size, self.config.overlap)
            for i, piece in enumerate(pieces):
                cid = f"{d['doc_id']}::{i}"
                texts[cid] = piece
                items.append({
                    "id": cid,
                    "vector": None,  # filled below in one batch
                    "text": piece,
                    "metadata": {"doc_id": d["doc_id"], "lang": detect_lang(piece),
                                 "chunk_index": i, "source": d.get("source", d["doc_id"])},
                })
        corpus_texts = [it["text"] for it in items]
        if hasattr(self.embedder, "fit"):  # corpus-trained embedders (e.g. LSA)
            self.embedder.fit(corpus_texts)
        vecs = self.embedder.embed(corpus_texts)
        for it, v in zip(items, vecs):
            it["vector"] = v
        self.store.upsert(items)
        self.texts.update(texts)
        self.bm25.fit(self.store.texts())
        self.retriever = HybridRetriever(self.store, self.bm25, self.embedder, self.texts,
                                         pool=self.config.pool, rrf_k=self.config.rrf_k)
        return len(items)

    # --- retrieval / answer --------------------------------------------------

    def _reranker(self):
        if self.config.reranker == "lexical":
            return lexical_rerank
        if self.config.reranker == "llm" and self.llm is not None:
            return lambda q, c: llm_rerank(self.llm, q, c)
        return None

    def retrieve(self, question: str, mode: str | None = None, top_k: int | None = None) -> list[dict]:
        assert self.retriever is not None, "ingest first"
        queries = self._expand(question)
        mode = mode or self.config.mode
        seen: dict[str, dict] = {}
        for q in queries:
            for r in self.retriever.retrieve(q, mode=mode, top_k=self.config.pool,
                                             score_threshold=self.config.score_threshold,
                                             reranker=self._reranker()):
                if r["chunk_id"] not in seen or r["score"] > seen[r["chunk_id"]]["score"]:
                    seen[r["chunk_id"]] = r
        ranked = sorted(seen.values(), key=lambda r: r.get("rerank_score", r["score"]), reverse=True)
        for rank, r in enumerate(ranked):
            r["rank"] = rank
        return ranked[: (top_k or self.config.top_k)]

    def _expand(self, question: str) -> list[str]:
        if self.config.query_transform == "multi":
            return qt.multi_query(question, self.llm)
        if self.config.query_transform == "hyde":
            return qt.hyde(question, self.llm)
        return [question]

    def answer(self, question: str) -> dict:
        chunks = self.retrieve(question)
        return generate(question, chunks, llm=self.llm, idf=self.bm25.idf,
                        min_support=self.config.min_support)
