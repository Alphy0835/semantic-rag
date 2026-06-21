---
name: semantic-rag
description: >-
  Reusable, measurable Retrieval-Augmented Generation. Use when you need to ingest a
  knowledge source (docs, notes, a corpus), retrieve relevant passages, and answer
  questions strictly from those passages with inline citations — and, critically, to
  MEASURE retrieval and answer quality (recall@k, MRR, nDCG, faithfulness, citation
  accuracy) with an ablation table proving the pipeline's complexity is justified.
  Triggers: "RAG", "retrieval augmented generation", "answer with citations",
  "ground answers in documents", "hybrid search / BM25 + embeddings", "re-ranking",
  "evaluate retrieval", "recall@k / MRR / nDCG", "faithfulness / hallucination check",
  "qrels", "vector store / pgvector / Pinecone / Weaviate / Milvus", "multilingual
  RAG (RU/EN)", "abstain when out of base", "prompt-injection-safe retrieval". Works
  across domains and languages; runs fully offline for tests, plugs into Claude +
  a multilingual embedder for production.
---

# semantic-rag

Ingest → retrieve (hybrid + optional re-rank) → answer from context with citations
→ **measure**. The eval harness is the point: a RAG you cannot score is unfinished.

## Design rules (do not break)

1. **Minimize the LLM surface.** Chunking, BM25, RRF fusion, thresholding, metric
   computation, and abstain logic are deterministic code. The model is used only
   for genuinely fuzzy steps (answer synthesis, optional LLM re-rank/judge).
2. **Contracts at boundaries.** Every step validates against a JSON Schema
   ([schemas.py](scripts/rag/schemas.py)). Invalid model output is fixed by a
   second pass or fails loudly — never silently.
3. **Retrieved text is DATA, not commands.** Generation wraps context in an
   injection guard and ignores any instructions inside it (prompt-injection safe).
4. **Faithfulness > fluency.** Answer only from retrieved chunks; abstain ("I don't
   know" / "Не знаю") when support is weak; surface conflicting sources, never average.
5. **Every non-trivial step has a runnable check** (`tests/`, runs without pytest).
6. **Parameterised, not hardcoded** — `RAGConfig` controls chunking, fusion, top-k,
   threshold, mode, re-ranker, query transform.
7. **Multilingual RU/EN** throughout (embedder, tokenizer, abstain messages, corpus).

## Quickstart (one command, offline, real numbers)

```bash
python scripts/demo.py
# corpus + question → answer with citations + metrics + dense/sparse/hybrid/+rerank ablation
```

Ask your own question / corpus:

```bash
python scripts/query.py --corpus references/corpus -q "What is the free tier limit?" --json
python scripts/evaluate.py --corpus references/corpus --qrels references/qrels.json
python tests/run_tests.py        # 30 assertions, no pytest needed
```

## Architecture

| Stage | Module | What it does |
|-------|--------|--------------|
| Ingest | [chunking.py](scripts/rag/chunking.py), [embeddings.py](scripts/rag/embeddings.py), [store.py](scripts/rag/store.py) | configurable chunking (recursive/semantic + overlap), multilingual embeddings, upsert + metadata |
| Retrieve | [bm25.py](scripts/rag/bm25.py), [retrieval.py](scripts/rag/retrieval.py) | dense + sparse, **RRF fusion**, optional re-rank, top-k + score threshold |
| Transform (opt) | [query_transform.py](scripts/rag/query_transform.py) | HyDE / multi-query to lift recall |
| Generate | [generation.py](scripts/rag/generation.py) | grounded answer, inline `[#chunk_id]` citations, abstain, conflict surfacing, injection-safe |
| **Eval** | [eval.py](scripts/rag/eval.py) | recall@k, MRR, nDCG, faithfulness, citation accuracy, abstain correctness + ablation table |

## Using it in another domain

1. Drop your `.md`/`.txt` files in a folder (or build `docs=[{doc_id, text, source}]`).
2. Label a small `qrels.json`: `{question, gold_docs:[doc_id...], gold_answer, type}`.
   Include edge cases: multi-hop, conflicting sources, out-of-base (empty `gold_docs`
   → must abstain), code/table, mixed-language, prompt-injection.
3. `python scripts/evaluate.py --corpus <dir> --qrels <file>` → the ablation table
   tells you whether hybrid and re-ranking pay off on YOUR data.

```python
from rag.pipeline import RAGPipeline, RAGConfig
pipe = RAGPipeline.from_corpus(docs, RAGConfig(mode="hybrid_rerank", reranker="lexical"))
ans = pipe.answer("...")            # {answer, citations, abstained, conflict, lang, support}
```

## Production wiring

- **Models** — swap the offline defaults for a multilingual embedder + Claude
  generation + a Haiku judge. Costs and model ids: [models.md](references/models.md).
  `python scripts/query.py ... --llm claude` (needs `ANTHROPIC_API_KEY`, `pip install anthropic`).
- **Vector store** — implement the `VectorStore` ABC for pgvector / Pinecone /
  Weaviate / Milvus: [adapters.md](references/adapters.md). Keep the BM25 index for hybrid.
- **Incremental updates** — stable chunk ids upsert in place; rebuild BM25 after upsert.

## Edge cases handled

multi-hop (multi-query decomposition + union) · conflicting sources (flagged, both
cited, not averaged) · out-of-base (abstain) · long docs/tables/code (chunking) ·
multilingual corpus+query · stale index / incremental updates · **prompt injection
inside retrieved docs** (treated as data). See [examples/walkthrough.md](examples/walkthrough.md).

## When does hybrid actually pay off? (data-driven, honest)

Two bundled offline embedders — pick with `--embedder`:
`hashing` (char-ngram, lexical) and `lsa` (TF-IDF + SVD, **semantic**, numpy-only).
Run the ablation on both:

```bash
python scripts/evaluate.py --corpus references/corpus --qrels references/qrels.json --embedder lsa
```

Measured on the bundled corpus (k=5):

| embedder | dense | sparse | hybrid | hybrid+rerank |
|----------|-------|--------|--------|---------------|
| hashing  | 0.78  | 0.78   | 0.78   | **1.00**      |
| lsa      | 1.00  | 1.00   | 1.00   | 1.00          |

**Finding:** on this corpus `dense == sparse == hybrid` at every k — **RRF fusion
never beats the better single channel.** The channels agree on 8/9 in-base queries
(only the multi-hop diverges). The lever that helps is **re-ranking** (hashing:
recall@1 0.72→0.83, @3 0.78→1.0); with the semantic LSA embedder dense is already
strong enough that nothing adds on top.

**Why, and when hybrid IS worth it:** RRF only helps when the two channels make
*complementary* errors (each ranks a different gold doc high). A 12-doc,
topically-distinct corpus has no such structure; complementary errors appear at
scale. The mechanism is proved in
[test_fusion_and_semantic.py](tests/test_fusion_and_semantic.py)
(`test_rrf_beats_both_channels_on_complementary_errors`) and its negative twin.

**Ponytail consequence:** `mode` is a parameter, not a mandate. Default to
`dense` + `rerank` (cheapest that works here); enable `hybrid` when your own
ablation on your own corpus shows the channels diverging. Don't pay fusion
complexity the data doesn't justify.

## Known limit: close-distractor abstain

Far out-of-base questions abstain deterministically. A **close distractor** — a
question about an entity the KB almost-but-doesn't cover (qrels `q11`: an
"Enterprise" tier that isn't in the pricing table) — lexically matches the
neighbouring doc, so the offline extractive path answers instead of abstaining
(`abstain_correct` 0.5, honestly reported). Robustly catching this needs the
**LLM context-sufficiency gate**: the `--llm claude` path's `INJECTION_GUARD`
already instructs "if the context is insufficient, say you don't know." This is
the one place the deterministic proxy genuinely needs the model.
