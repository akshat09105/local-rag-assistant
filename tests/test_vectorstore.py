import numpy as np
import pytest

from rag.vectorstore import VectorStore


def test_search_returns_most_similar_first(tmp_path):
    store = VectorStore()
    vectors = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    records = [{"text": "x"}, {"text": "y"}, {"text": "xy"}]
    store.add(vectors, records)

    results = store.search(np.array([1, 0.1], dtype=np.float32), k=2)
    assert results[0][1]["text"] == "x"
    assert len(results) == 2


def test_save_and_load_round_trip(tmp_path):
    store = VectorStore()
    store.add(np.array([[1, 0], [0, 1]], dtype=np.float32), [{"text": "a"}, {"text": "b"}])
    store.save(tmp_path)

    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 2
    assert loaded.records[1]["text"] == "b"


def test_load_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "nope")


def test_empty_store_search_returns_nothing():
    assert VectorStore().search(np.array([1.0, 0.0]), k=3) == []
