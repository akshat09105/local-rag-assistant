"""Build (or rebuild) the vector index from the documents in data/.

Usage:
    python ingest.py
"""

from rag.pipeline import build_index


def main() -> None:
    print("Indexing documents...")
    count = build_index()
    print(f"Done. Indexed {count} chunks.")


if __name__ == "__main__":
    main()
