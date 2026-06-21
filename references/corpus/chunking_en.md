# Atlas ingestion: chunking

Atlas splits documents before embedding. The recommended chunk size is about 500 characters.
Use a chunk overlap of 10 to 20 percent, which is roughly 80 characters, so that a sentence
split across a boundary is still recoverable. For prose use the recursive strategy; for
structured notes with headings use the semantic strategy.
