import pytest

from rag.chunker import split_text


def test_short_text_is_one_chunk():
    assert split_text("one two three", chunk_words=10, overlap_words=2) == ["one two three"]


def test_chunks_have_expected_size_and_overlap():
    words = [f"w{i}" for i in range(10)]
    chunks = split_text(" ".join(words), chunk_words=4, overlap_words=1)
    assert chunks[0] == "w0 w1 w2 w3"
    assert chunks[1] == "w3 w4 w5 w6"  # w3 is shared with the previous chunk
    assert chunks[-1].endswith("w9")


def test_no_chunk_is_lost():
    words = [f"w{i}" for i in range(50)]
    chunks = split_text(" ".join(words), chunk_words=7, overlap_words=2)
    seen = set(" ".join(chunks).split())
    assert seen == set(words)


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        split_text("a b c", chunk_words=3, overlap_words=3)
