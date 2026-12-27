"""A small on-disk vector store using NumPy (cosine similarity)."""

import json
from pathlib import Path

import numpy as np

VECTORS_FILE = "vectors.npy"
RECORDS_FILE = "records.json"


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class VectorStore:
    def __init__(self, vectors: np.ndarray | None = None, records: list[dict] | None = None):
        self.vectors = vectors if vectors is not None else np.zeros((0, 0), dtype=np.float32)
        self.records: list[dict] = records or []

    def __len__(self) -> int:
        return len(self.records)

    def add(self, vectors: np.ndarray, records: list[dict]) -> None:
        if len(vectors) != len(records):
            raise ValueError("vectors and records must have the same length")
        normalized = _normalize(np.asarray(vectors, dtype=np.float32))
        if len(self.records) == 0:
            self.vectors = normalized
        else:
            self.vectors = np.vstack([self.vectors, normalized])
        self.records.extend(records)

    def search(self, query: np.ndarray, k: int) -> list[tuple[float, dict]]:
        if not self.records:
            return []
        q = _normalize(np.asarray(query, dtype=np.float32).reshape(1, -1))[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.records[i]) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self.vectors)
        (directory / RECORDS_FILE).write_text(json.dumps(self.records, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        vectors_path = directory / VECTORS_FILE
        records_path = directory / RECORDS_FILE
        if not vectors_path.exists() or not records_path.exists():
            raise FileNotFoundError(f"No index found in {directory}. Run `python ingest.py` first.")
        vectors = np.load(vectors_path)
        records = json.loads(records_path.read_text(encoding="utf-8"))
        return cls(vectors=vectors, records=records)
