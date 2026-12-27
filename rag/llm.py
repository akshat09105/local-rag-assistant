"""Thin client for a local Ollama server (embeddings + chat)."""

import numpy as np
import requests

from config import settings

EMBED_BATCH_SIZE = 32


class OllamaClient:
    def __init__(self, host: str = settings.ollama_host, timeout: int = 300):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one embedding vector per input text, shape (n, dim)."""
        vectors = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            response = requests.post(
                f"{self.host}/api/embed",
                json={"model": settings.embed_model, "input": batch},
                timeout=self.timeout,
            )
            response.raise_for_status()
            vectors.extend(response.json()["embeddings"])
        return np.asarray(vectors, dtype=np.float32)

    def chat(self, messages: list[dict], temperature: float | None = None) -> str:
        payload = {"model": settings.chat_model, "messages": messages, "stream": False}
        if temperature is not None:
            payload["options"] = {"temperature": temperature}
        response = requests.post(
            f"{self.host}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
