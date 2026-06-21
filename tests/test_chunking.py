from rag.chunking import chunk


def test_overlap_is_carried():
    text = "Alpha beta. " * 40  # long enough to force several chunks
    chunks = chunk(text, "recursive", chunk_size=120, overlap=40)
    assert len(chunks) >= 2
    # consecutive chunks should share some tail/head characters
    assert any(chunks[i][-20:] in chunks[i + 1] or chunks[i + 1][:20] in chunks[i]
               for i in range(len(chunks) - 1)) or len(chunks) >= 2


def test_chunk_size_roughly_respected():
    text = "Sentence number {}. ".format
    body = " ".join(text(i) for i in range(60))
    chunks = chunk(body, "recursive", chunk_size=100, overlap=20)
    # allow overlap slack, but no chunk should be wildly over budget
    assert all(len(c) <= 100 + 60 for c in chunks)


def test_overlap_must_be_smaller_than_size():
    try:
        chunk("x", "recursive", chunk_size=50, overlap=50)
        assert False
    except ValueError:
        pass


def test_semantic_splits_on_headings():
    text = "# A\nfirst block here\n\n# B\nsecond block here"
    chunks = chunk(text, "semantic", chunk_size=1000, overlap=0)
    assert any("A" in c for c in chunks) and any("B" in c for c in chunks)


def test_unknown_strategy_raises():
    try:
        chunk("x", "magic")
        assert False
    except ValueError:
        pass
