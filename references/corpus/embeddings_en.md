# Atlas embeddings

For a multilingual corpus that mixes Russian and English, Atlas recommends a multilingual
embedding model such as multilingual-e5 or Cohere embed-multilingual. A single multilingual
model lets a Russian query match an English passage and vice versa, so you do not need a
separate index per language. Embeddings are L2-normalised before upsert.
