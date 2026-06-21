# Atlas re-ranking

After hybrid retrieval returns a candidate pool, Atlas can re-rank the candidates with a
cross-encoder re-ranker that scores each query-passage pair jointly. Re-ranking improves
precision at the top, so the most relevant passage is more likely to land at rank one.
Re-ranking is optional because it adds latency and cost; enable it when precision matters.
