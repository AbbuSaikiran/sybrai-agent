"""
RAG (Retrieval-Augmented Generation) module.
Ingests PDF/TXT documents into a simple in-memory vector store
using OpenAI text-embedding-3-small. Falls back to keyword search
if numpy is not available.
"""
from __future__ import annotations
import os, re, math
from pathlib import Path
from typing import Optional, List, Dict
from openai import AsyncOpenAI

client = AsyncOpenAI()

# In-memory store: list of {"text": str, "source": str, "embedding": list[float]}
_store: list[dict] = []
_doc_list: list[str] = []

# ── helpers ──────────────────────────────────────────────────────────────────

def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return [c for c in chunks if len(c.strip()) > 40]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb + 1e-9)


def _keyword_score(query: str, text: str) -> float:
    q_words = set(query.lower().split())
    t_words = set(text.lower().split())
    return len(q_words & t_words) / (len(q_words) + 1)


# ── public API ────────────────────────────────────────────────────────────────

async def ingest_file(file_path: str, filename: str) -> int:
    """Parse a file and add its chunks to the store. Returns chunk count."""
    path = Path(file_path)
    text = ""

    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            text = f"[PDF parse error: {e}]"
    else:
        text = path.read_text(errors="ignore")

    chunks = _chunk_text(text)
    if not chunks:
        return 0

    # Embed in batches of 50
    batch_size = 50
    all_embeddings: list[list[float]] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        resp = await client.embeddings.create(
            model="text-embedding-3-small", input=batch
        )
        all_embeddings.extend([d.embedding for d in resp.data])

    for chunk, emb in zip(chunks, all_embeddings):
        _store.append({"text": chunk, "source": filename, "embedding": emb})

    if filename not in _doc_list:
        _doc_list.append(filename)

    return len(chunks)


def search(query: str, k: int = 4) -> str:
    """Search the knowledge base. Returns formatted string of top results."""
    if not _store:
        return "No documents have been uploaded yet."

    # Try embedding-based search
    scores: list[tuple[float, dict]] = []
    try:
        import asyncio
        loop = asyncio.get_event_loop()
        resp = loop.run_until_complete(
            client.embeddings.create(model="text-embedding-3-small", input=[query])
        )
        q_emb = resp.data[0].embedding
        scores = [(_cosine(q_emb, item["embedding"]), item) for item in _store]
    except Exception:
        # Fallback to keyword
        scores = [(_keyword_score(query, item["text"]), item) for item in _store]

    scores.sort(key=lambda x: x[0], reverse=True)
    top = scores[:k]

    if not top or top[0][0] < 0.1:
        return "No relevant content found for that query."

    results = []
    for score, item in top:
        results.append(
            f"[Source: {item['source']} | relevance: {score:.2f}]\n{item['text']}"
        )
    return "\n\n---\n\n".join(results)


def get_doc_list() -> list[str]:
    return _doc_list.copy()
