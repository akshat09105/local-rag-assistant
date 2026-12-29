"""Public chat API for the portfolio website.

Run with:
    uvicorn api:app --port 8000
"""

import json
import os
import re
import threading
import time
from collections import defaultdict, deque

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import settings
from rag.guardrails import is_personal_text
from rag.llm import OllamaClient
from rag.vectorstore import VectorStore

ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
PER_MINUTE = int(os.getenv("PER_MINUTE", "5"))

SYSTEM_PROMPT = (
    "You are Akshat Gupta, answering a visitor on your own portfolio website. Always speak in the "
    "first person (I, my), never call Akshat 'he' or 'your'. Use only the facts in the context. "
    "Reply in the visitor's language, in at most 4 short sentences. If the context does not contain "
    "the answer, say you haven't shared that. Never discuss family, health or other private life."
)
PRIVATE_REPLY = "I'd rather keep that private. Ask me about my studies, skills, projects or career."
# The one personal answer I chose to share. It lives in data/, which is never pushed to GitHub.
# First line: the question words that trigger it, as a regex. The rest: the answer.
PARTNER_FILE = settings.data_dir.parent / "partner.txt"


def partner_reply(question: str) -> str | None:
    if not PARTNER_FILE.exists():
        return None
    words, _, reply = PARTNER_FILE.read_text(encoding="utf-8").partition("\n")
    return reply.strip() if re.search(rf"\b({words.strip()})\b", question, re.IGNORECASE) else None


ABUSE_RE = re.compile(
    r"\b(fuck\w*|shit|bitch\w*|bastard|asshole|dick|chut(iya|iye|ia)?|bh?osdi\w*|bhosad\w*|"
    r"ma+dar ?chod|beh?en ?chod|gaa?nd\w*|lund|lawd\w*|randi|harami|kamin[ae])\b",
    re.IGNORECASE,
)
ABUSE_REPLY = "Please keep it respectful. Ask me about my studies, skills or projects."

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["POST"], allow_headers=["Content-Type"])

client = OllamaClient()
hits: dict[str, deque] = defaultdict(deque)
busy = threading.Lock()  # a small CPU server can only write one answer at a time


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=300)


def rate_limit(ip: str) -> None:
    now = time.monotonic()
    recent = hits[ip]
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= PER_MINUTE:
        raise HTTPException(429, "Too many questions. Please wait a minute.")
    recent.append(now)


def generate(question: str):
    """Yield the answer one checked sentence at a time."""
    try:
        store = VectorStore.load(settings.index_dir)
        found = store.search(client.embed([question])[0], settings.top_k)
        context = "\n\n".join(record["text"] for _, record in found)
        response = requests.post(
            f"{client.host}/api/chat",
            json={
                "model": settings.chat_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
                ],
                "stream": True,
                "options": {"temperature": 0.2, "num_predict": 220},
            },
            stream=True,
            timeout=180,
        )
        response.raise_for_status()
        full, sent = "", 0
        for line in response.iter_lines():
            if not line:
                continue
            full += json.loads(line).get("message", {}).get("content", "")
            if is_personal_text(full):
                yield "\n" + PRIVATE_REPLY
                return
            ends = [m.end() for m in re.finditer(r"[.!?।]\s|\n", full)]
            if ends and ends[-1] > sent:
                yield full[sent : ends[-1]]
                sent = ends[-1]
        yield full[sent:]
    except Exception as exc:
        print(f"chat failed: {exc!r}")
        yield "Sorry, the assistant is unavailable right now."
    finally:
        busy.release()


@app.post("/chat")
def chat(body: Question, request: Request):
    # Behind Caddy, which sets this header itself.
    ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[-1].strip()
    rate_limit(ip)
    if ABUSE_RE.search(body.question):
        return StreamingResponse(iter([ABUSE_REPLY]), media_type="text/plain")
    if reply := partner_reply(body.question):
        return StreamingResponse(iter([reply]), media_type="text/plain")
    if is_personal_text(body.question):
        return StreamingResponse(iter([PRIVATE_REPLY]), media_type="text/plain")
    if not busy.acquire(timeout=30):
        raise HTTPException(503, "The assistant is busy. Please try again shortly.")
    return StreamingResponse(generate(body.question), media_type="text/plain")
