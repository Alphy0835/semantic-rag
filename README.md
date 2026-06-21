# semantic-rag

A reusable, **measurable** Retrieval-Augmented Generation skill, packaged in the
[Agent Skill](SKILL.md) format. Ingest a knowledge source, retrieve with hybrid
search + optional re-ranking, answer **strictly from context with inline citations**,
and — the differentiator — **score retrieval and answer quality** with a labelled
eval harness and an ablation table.

Everything in the core runs **offline, deterministically, with zero dependencies**,
so the metrics are reproducible in CI. Plug in Claude + a multilingual embedder for
production (see [references/models.md](references/models.md)).

## One-command demo

```bash
python scripts/demo.py
```

Outputs: an answer with citations, the quality metrics, and the
dense / sparse / hybrid / hybrid+rerank ablation — real numbers, no API key.

## Measured quality (bundled 12-doc RU/EN corpus, 11 labelled questions)

Lexical `hashing` embedder, k=5:

| mode | recall@5 | MRR | nDCG | faithfulness | citation_acc | answer_rel | abstain |
|------|---------|-----|------|--------------|--------------|------------|---------|
| dense | 0.78 | 0.78 | 0.78 | 1.0 | 0.72 | 0.75 | 0.5 |
| sparse | 0.78 | 0.78 | 0.78 | 1.0 | 0.72 | 0.75 | 0.5 |
| hybrid | 0.78 | 0.78 | 0.78 | 1.0 | 0.72 | 0.75 | 0.5 |
| **hybrid+rerank** | **1.00** | **0.94** | **0.97** | **1.0** | **0.91** | **0.83** | 0.5 |

- **Re-ranking** is the lever: recall@5 0.78→1.0, MRR 0.78→0.94, cite_acc 0.72→0.91.
- **IDF-weighted citations** (commit) raised cite_acc 0.61→0.91 — generic shared
  words ("Atlas", "tier") no longer earn citations.
- **RRF fusion adds nothing here** (`dense == sparse == hybrid`): the two channels
  agree on this small corpus. Same holds with the semantic `lsa` embedder
  (`--embedder lsa` → all four modes 1.0). Fusion pays off only at scale, where
  channels make complementary errors — proven mechanically in the tests and
  documented in [SKILL.md](SKILL.md). Hybrid is therefore an opt-in, not a default.
- **abstain 0.5** is honest: far out-of-base abstains; the close distractor (q11,
  a non-existent "Enterprise" tier) needs the LLM context-sufficiency gate.

## Layout

```
semantic-rag/
├── SKILL.md                  # skill manifest + instructions
├── README.md
├── requirements.txt          # (none required for the core)
├── scripts/
│   ├── demo.py               # one-command: answer + metrics + ablation
│   ├── ingest.py  query.py  evaluate.py
│   └── rag/                  # the library
│       ├── schemas.py        # JSON-Schema contracts + stdlib validator
│       ├── chunking.py  embeddings.py  store.py  bm25.py
│       ├── retrieval.py      # hybrid + RRF + re-rank + threshold
│       ├── query_transform.py  generation.py  llm.py
│       ├── lang.py  stopwords.py  io_utils.py
│       ├── pipeline.py       # RAGConfig + RAGPipeline
│       └── eval.py           # metrics + ablation
├── references/
│   ├── corpus/               # 12-doc multilingual sample (RU/EN)
│   ├── qrels.json            # labelled eval set with edge cases
│   ├── models.md  adapters.md
├── examples/walkthrough.md   # input → output for every edge case
└── tests/                    # 30 assertions; run with or without pytest
```

## Test

```bash
python tests/run_tests.py     # no pytest required
# or
pytest tests/
```
