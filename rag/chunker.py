"""Split documents into overlapping word-based chunks."""

from dataclasses import dataclass

from rag.loaders import Document


@dataclass
class Chunk:
    id: str
    source: str
    page: int | None
    text: str


def split_text(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if not 0 <= overlap_words < chunk_words:
        raise ValueError("overlap_words must be >= 0 and smaller than chunk_words")

    words = text.split()
    step = chunk_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_words]
        chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
    return chunks


def chunk_documents(docs: list[Document], chunk_words: int, overlap_words: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for index, piece in enumerate(split_text(doc.text, chunk_words, overlap_words)):
            location = f"p{doc.page}" if doc.page is not None else "doc"
            chunks.append(
                Chunk(
                    id=f"{doc.source}:{location}:{index}",
                    source=doc.source,
                    page=doc.page,
                    text=piece,
                )
            )
    return chunks
