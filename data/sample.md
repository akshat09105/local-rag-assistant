# Sample knowledge base

This folder holds the documents the RAG system answers questions from.
Replace this file with your own PDFs, .txt or .md files, then rebuild the index.

## About the project

The project is a local Retrieval-Augmented Generation (RAG) system. It reads documents,
splits them into overlapping chunks, turns each chunk into an embedding vector, and stores
the vectors on disk. When you ask a question, the most similar chunks are retrieved and
passed to a local language model, which writes an answer that cites its sources.

## Why RAG

Language models only know what they were trained on. RAG lets a model answer from your own
documents without retraining. Answers can be checked against the cited source passages,
which reduces made-up facts.

## Key components

- Loader: reads PDF pages, text files and Markdown files.
- Chunker: splits text into overlapping windows of about 180 words.
- Embeddings: a local embedding model (default: nomic-embed-text) served by Ollama.
- Vector store: a NumPy matrix saved to the storage folder, searched with cosine similarity.
- Generator: a local chat model (default: qwen2.5:3b) served by Ollama.
