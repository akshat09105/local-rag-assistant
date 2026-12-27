"""Central configuration. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # Ollama server (run `ollama serve`, or the Ollama desktop app)
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    # Default sized for a PC that can run ~4B-parameter models.
    chat_model: str = os.getenv("CHAT_MODEL", "qwen2.5:3b")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")

    # Folders
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", ROOT / "data")))
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("INDEX_DIR", ROOT / "storage")))

    # Chunking (measured in words)
    chunk_words: int = _env_int("CHUNK_WORDS", 180)
    chunk_overlap_words: int = _env_int("CHUNK_OVERLAP_WORDS", 30)

    # Retrieval
    top_k: int = _env_int("TOP_K", 4)


settings = Settings()
