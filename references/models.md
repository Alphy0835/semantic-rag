# Models & cost

The skill is **model-agnostic**. The bundled defaults run offline and free; the
recommendations below are what you swap in for production quality.

## Embedding (multilingual RU/EN)

Anthropic does not expose an embeddings endpoint — pair Claude (generation/judge)
with a dedicated multilingual embedder:

| Model | Dim | Notes | Cost (approx) |
|-------|-----|-------|---------------|
| `voyage-3` / `voyage-multilingual-2` (Voyage AI) | 1024 | Strong multilingual retrieval | ~$0.06 / 1M tokens |
| Cohere `embed-multilingual-v3.0` | 1024 | Good RU/EN, hosted | ~$0.10 / 1M tokens |
| `intfloat/multilingual-e5-large` (open) | 1024 | Self-host, zero API cost | GPU/CPU only |
| **bundled `hashing`** | configurable | char-ngram, offline, deterministic | free |

Implement `Embedder.embed(texts) -> list[list[float]]` (see
[embeddings.py](../scripts/rag/embeddings.py)) and register it in `get_embedder`.
The hashing default is lexical, not semantic — use it for tests/CI, not prod.

## Generation (answer synthesis)

Use Claude via the official SDK. Model ids and list prices (input / output per 1M tokens):

| Model | Model ID | In / Out | When |
|-------|----------|----------|------|
| Claude Opus 4.8 | `claude-opus-4-8` | $5 / $25 | hardest multi-hop / conflict reasoning |
| Claude Sonnet 4.6 | `claude-sonnet-4-6` | $3 / $15 | **default** — best quality/cost for grounded answers |
| Claude Haiku 4.5 | `claude-haiku-4-5` | $1 / $5 | high-volume, simple Q&A |

Generation is grounded: retrieved chunks are passed as DATA with an injection
guard (see [generation.py](../scripts/rag/generation.py) `INJECTION_GUARD`).

## Judge (eval faithfulness / relevance)

The judge runs once per eval question, so favour the cheapest capable model:

- **Claude Haiku 4.5 (`claude-haiku-4-5`, $1/$5)** — recommended judge: NLI-style
  "is each claim entailed by the cited chunk?" verdicts.
- Step up to Sonnet 4.6 only if judge/human agreement is too low on your set.

The bundled `OfflineLLM` replaces the judge with a deterministic lexical proxy so
the harness produces numbers with no key — swap `--llm claude` for real judging.

## Cost reasoning (rough, per 1000 questions)

- Embedding the corpus is a one-time cost; queries embed ~50 tokens each → cents.
- Generation dominates: 1000 answers × ~1.5K in + 0.3K out on Sonnet 4.6
  ≈ 1000 × ($0.0045 + $0.0045) ≈ **~$9**. On Haiku ≈ **~$3**. On Opus ≈ **~$15**.
- Judging 1000 answers on Haiku ≈ **~$2**.
- Re-ranking with an LLM multiplies generation calls by the candidate-pool size —
  prefer a cross-encoder there; reserve LLM-rerank for low-QPS, high-value paths.

Rule of thumb: **Sonnet generate + Haiku judge** is the cost-quality sweet spot.
Caching the system prompt / injection guard cuts repeated-call input cost ~90%.
