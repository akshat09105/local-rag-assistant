# Local RAG Assistant with Privacy Guardrails

Ask questions about your own documents and get answers with cited sources. Everything runs
on your machine: no API keys, and no document leaves your computer.

## Features

- Reads **PDF, TXT and Markdown** files
- Local embeddings and chat model through [Ollama](https://ollama.com)
- Small NumPy vector store with cosine similarity (no database to install)
- Streamlit web UI that shows the retrieved sources
- **Guardrails** that refuse questions about personal life (relationships, family, health)
- Sized for modest hardware: the default chat model has about 3B parameters

## How it works

```
documents -> redact private content -> chunk -> embed -> vector store
question  -> guardrail check -> embed -> top-k search -> chat model -> answer check -> answer
```

## Requirements

- Python 3.10+
- Ollama, installed and running

## Quick start

```powershell
git clone <your-repo-url>
cd <repo-folder>

ollama pull qwen2.5:3b
ollama pull nomic-embed-text

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

Put your documents in `data/` (replace `sample.md`), then:

```powershell
python ingest.py
streamlit run app.py
```

Open http://localhost:8501. Rebuild the index (sidebar button or `python ingest.py`) after
adding or changing documents.

## Guardrails

Implemented in [`rag/guardrails.py`](rag/guardrails.py):

1. **Before indexing:** PDF pages whose title marks them as private (relationship, family,
   health, lifestyle, fitness, sensitive context) are skipped, and personal lines are removed.
2. **Before answering:** the question is checked by keyword rules (English, Hinglish, Hindi),
   then classified by the local model to catch rephrasings.
3. **After generating:** the answer is checked before it is shown.

**Limitations:** keyword rules and a small model can miss things or refuse too much. The first
layer is the strongest, so review new documents to make sure private sections are recognised.
Rebuild the index after changing the rules.

## Configuration

Set environment variables or edit `config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `CHAT_MODEL` | `qwen2.5:3b` | Ollama model that writes answers |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address |
| `DATA_DIR` | `data/` | Source documents |
| `INDEX_DIR` | `storage/` | Saved index |
| `CHUNK_WORDS` | `180` | Words per chunk |
| `CHUNK_OVERLAP_WORDS` | `30` | Words shared between neighbouring chunks |
| `TOP_K` | `4` | Chunks passed to the model |

## Project layout

```
app.py              Streamlit UI
ingest.py           builds the index
config.py           settings
rag/
  loaders.py        reads PDF / TXT / MD
  chunker.py        overlapping chunks
  guardrails.py     privacy rules
  llm.py            Ollama client
  vectorstore.py    similarity search
  pipeline.py       build_index() and answer()
tests/              unit tests (Ollama not needed)
data/sample.md      example document
```

## Tests

```powershell
python -m pytest
```

## Troubleshooting

- **"Is Ollama running?"** Start Ollama and check http://localhost:11434.
- **"No index found"** Run `python ingest.py`.
- **Scanned PDFs give no text:** run OCR on them first.
- **Weak answers:** raise `TOP_K`, adjust `CHUNK_WORDS`, or use a larger model if your PC can.

## Privacy

Your documents (`data/`) and the generated index (`storage/`) are git-ignored. Keep it that
way: the index contains the document text in plain form.
