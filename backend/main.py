"""
FastAPI application — serves the chat UI and all API endpoints.
Run with:  uvicorn main:app --reload --port 8000
(from the backend/ directory)
"""
from __future__ import annotations

import json
import sys
import uuid
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))  # so we can import agent, rag, memory

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import agent as agent_module
import rag as rag_module
import memory as memory_module

UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# ── app ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="AI Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── models ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Serve the frontend."""
    return FileResponse(str(ROOT / "index.html"))


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    Streaming SSE endpoint.
    Returns text/event-stream with JSON-encoded event dicts.
    """
    session_id = req.session_id or str(uuid.uuid4())

    async def event_stream():
        # First event: session id
        yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"

        async for event in agent_module.run_agent_stream(req.message, session_id):
            yield f"data: {json.dumps(event)}\n\n"
            # Yield control so the event loop can flush
            await asyncio.sleep(0)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    """Ingest an uploaded PDF or TXT file into the RAG store."""
    allowed = {".pdf", ".txt", ".md", ".csv"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}. Allowed: {allowed}")

    dest = UPLOAD_DIR / file.filename
    content = await file.read()
    dest.write_bytes(content)

    chunks = await rag_module.ingest_file(str(dest), file.filename)
    return {"filename": file.filename, "chunks": chunks, "status": "ok"}


@app.get("/api/documents")
async def documents():
    return {"documents": rag_module.get_doc_list()}


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    return {"history": memory_module.get_history(session_id)}


@app.delete("/api/history/{session_id}")
async def delete_history(session_id: str):
    memory_module.clear(session_id)
    return {"status": "cleared"}


@app.get("/api/sessions")
async def sessions():
    return {"sessions": memory_module.all_sessions()}


# ── static files (CSS, JS, assets) ───────────────────────────────────────────
# Must be mounted LAST so API routes take priority
app.mount("/", StaticFiles(directory=str(ROOT), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
