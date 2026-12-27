"""Read documents (PDF, TXT, MD) from disk into plain text."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


@dataclass
class Document:
    source: str          # file name, e.g. "handbook.pdf"
    page: int | None     # 1-based page number for PDFs, None otherwise
    text: str


def load_file(path: Path) -> list[Document]:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        docs = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(source=path.name, page=number, text=text))
        return docs

    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [Document(source=path.name, page=None, text=text)] if text else []


def load_directory(data_dir: Path) -> list[Document]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data folder not found: {data_dir}")

    docs: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            docs.extend(load_file(path))
    return docs
