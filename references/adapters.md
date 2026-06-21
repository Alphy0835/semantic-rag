# Vector-store adapters

Every backend implements the same `VectorStore` ABC
([store.py](../scripts/rag/store.py)). The bundled `InMemoryStore` is the runnable
reference; the others below are drop-in implementations you fill in. Keep the
sparse (BM25) index alongside — most managed stores do dense-only, so the hybrid
layer stays in the pipeline regardless of backend.

```python
class VectorStore(ABC):
    def upsert(self, items: list[dict]) -> None: ...   # [{id, vector, text, metadata}]
    def query(self, vector: list[float], top_k: int) -> list[dict]: ...
    def count(self) -> int: ...
```

## pgvector (Postgres)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE chunks (id text PRIMARY KEY, embedding vector(1024), text text, metadata jsonb);
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
```
```python
class PgVectorStore(VectorStore):
    def upsert(self, items):
        execute_values(cur, "INSERT INTO chunks (id, embedding, text, metadata) VALUES %s "
            "ON CONFLICT (id) DO UPDATE SET embedding=EXCLUDED.embedding, text=EXCLUDED.text",
            [(i["id"], i["vector"], i["text"], Json(i["metadata"])) for i in items])
    def query(self, vector, top_k):
        cur.execute("SELECT id, text, metadata, 1-(embedding<=>%s) AS score "
                    "FROM chunks ORDER BY embedding<=>%s LIMIT %s", (vector, vector, top_k))
        return [{"chunk_id": r[0], "text": r[1], "metadata": r[2], "score": r[3]} for r in cur]
```
Postgres can also host BM25 via `tsvector`/`ts_rank`, keeping one store.

## Pinecone

```python
class PineconeStore(VectorStore):
    def __init__(self, index): self.index = index
    def upsert(self, items):
        self.index.upsert([(i["id"], i["vector"], {"text": i["text"], **i["metadata"]}) for i in items])
    def query(self, vector, top_k):
        r = self.index.query(vector=vector, top_k=top_k, include_metadata=True)
        return [{"chunk_id": m.id, "score": m.score, "text": m.metadata["text"], "metadata": m.metadata} for m in r.matches]
```

## Weaviate

Use a `nearVector` query; map `_additional.distance` to `score = 1 - distance`.
Weaviate has native hybrid (`.with_hybrid(query=..., vector=...)`) — you can
delegate fusion to it and set the pipeline `mode="dense"` to avoid double-fusing.

## Milvus

`collection.search(data=[vector], anns_field="embedding", param={"metric_type":"COSINE"}, limit=top_k, output_fields=["text"])`;
map hits to the `query()` dict shape.

## Incremental updates / stale index

- Chunk ids are stable (`{doc_id}::{i}`), so re-ingesting a changed doc upserts in
  place; delete removed chunk ids explicitly.
- Store a content hash in metadata; skip upsert when unchanged to avoid re-embedding.
- After any upsert, rebuild the BM25 index (`pipeline.bm25.fit(store.texts())`) —
  it is in-memory and cheap; for large corpora persist term stats and update deltas.
