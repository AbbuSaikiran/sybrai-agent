"""
Agent module using the Gemini Interactions API (google-genai).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import AsyncGenerator

from google import genai

import memory
import rag as rag_module

ROOT       = Path(__file__).parent.parent
UPLOAD_DIR = ROOT / "uploads"

import os

# Initialize the Gemini client
try:
    if os.environ.get("GEMINI_API_KEY") == "your_gemini_api_key_here":
        client = None
    else:
        client = genai.Client()
except Exception:
    client = None

# ── System prompt ─────────────────────────────────────────────────────────────
# Note: In the Interactions API, system instructions are typically passed
# in a configuration. For simplicity, we can pass it as a config parameter
# if supported, or rely on the tool descriptions.
# For now, we'll keep the instructions in the tools context.

# ── Tools Definition (Gemini Function Calling Schema) ─────────────────────────

tools = [
    {
        "type": "function",
        "name": "web_search",
        "description": "Search the internet for up-to-date information on any topic.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."}
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "execute_code",
        "description": "Execute Python code in a subprocess sandbox (15-second timeout) and return the output.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The Python code to execute."}
            },
            "required": ["code"],
        },
    },
    {
        "type": "function",
        "name": "search_documents",
        "description": "Search through user-uploaded documents using semantic similarity (RAG knowledge base).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."}
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read the full content of a specific uploaded file by its filename.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "The filename to read."}
            },
            "required": ["filename"],
        },
    }
]

# ── Tool Implementations ──────────────────────────────────────────────────────

async def web_search(query: str) -> str:
    """Search the internet for up-to-date information on any topic."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            # Run blocking network call in a thread
            results = await asyncio.to_thread(lambda: list(ddgs.text(query, max_results=6)))
        if not results:
            return "No results found."
        parts = [
            f"**{r.get('title', '')}**\n{r.get('body', '')}\n🔗 {r.get('href', '')}"
            for r in results
        ]
        return "\n\n---\n\n".join(parts)
    except Exception as e:
        return f"Web search error: {e}"


async def execute_code(code: str) -> str:
    """Execute Python code in a subprocess sandbox (15-second timeout) and return the output."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "python", "-c", code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(ROOT),
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
        except asyncio.TimeoutError:
            proc.kill()
            return "⚠️ Code execution timed out (15-second limit)."

        out = stdout.decode(errors="replace")
        err = stderr.decode(errors="replace")
        parts = []
        if out:
            parts.append(f"**stdout:**\n```\n{out}\n```")
        if err:
            parts.append(f"**stderr:**\n```\n{err}\n```")
        return "\n\n".join(parts) if parts else "(no output)"
    except Exception as e:
        return f"Execution error: {e}"


async def search_documents(query: str) -> str:
    """Search through user-uploaded documents using semantic similarity (RAG knowledge base)."""
    # rag_module search is blocking if it uses local search fallback, so wrap it
    return await asyncio.to_thread(rag_module.search, query)


async def read_file(filename: str) -> str:
    """Read the full content of a specific uploaded file by its filename."""
    path = UPLOAD_DIR / filename
    if not path.exists():
        available = rag_module.get_doc_list()
        return f"File '{filename}' not found. Available files: {available}"
    try:
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            reader = await asyncio.to_thread(PdfReader, str(path))
            pages_text = []
            for page in reader.pages:
                pages_text.append(page.extract_text() or "")
            text = "\n".join(pages_text)
            return text[:8000] + ("…[truncated]" if len(text) > 8000 else "")
        return await asyncio.to_thread(path.read_text, errors="ignore")
    except Exception as e:
        return f"Error reading file: {e}"


async def _execute_tool(name: str, args: dict) -> str:
    if name == "web_search":
        return await web_search(args.get("query", ""))
    elif name == "execute_code":
        return await execute_code(args.get("code", ""))
    elif name == "search_documents":
        return await search_documents(args.get("query", ""))
    elif name == "read_file":
        return await read_file(args.get("filename", ""))
    return f"Unknown tool: {name}"

# ── Streaming agentic run ──────────────────────────────────────────────────────

async def run_agent_stream(
    message: str, session_id: str
) -> AsyncGenerator[dict, None]:
    """
    Async generator yielding SSE event dicts for main.py using Gemini Interactions API.
    """
    # Fetch stateful interaction_id
    previous_id = memory.get_interaction_id(session_id)
    memory.append(session_id, "user", message)
    
    # We will pass the input to the interaction.
    current_input = message

    if not client:
        yield {"type": "text", "content": "⚠️ **Configuration Error**\n\nYour `GEMINI_API_KEY` is missing from the `.env` file! Please add it and restart the server."}
        yield {"type": "done"}
        return

    try:
        full_response = ""

        while True:
            try:
                stream = await client.aio.interactions.create(
                    model="gemini-3.5-flash",
                    input=current_input,
                    tools=tools,
                    previous_interaction_id=previous_id,
                    stream=True,
                )
            except AttributeError:
                # Fallback if aio doesn't exist
                def _create_stream():
                    return client.interactions.create(
                        model="gemini-3.5-flash",
                        input=current_input,
                        tools=tools,
                        previous_interaction_id=previous_id,
                        stream=True,
                    )
                stream = await asyncio.to_thread(_create_stream)
                
            function_calls_accumulated = {}
            new_interaction_id = getattr(stream, "id", None)

            # Stream processing
            if hasattr(stream, '__aiter__'):
                async for chunk in stream:
                    if getattr(chunk, "interaction_id", None):
                        new_interaction_id = chunk.interaction_id

                    # Parse interaction events
                    event_type = getattr(chunk, "event_type", None)
                    if event_type == "step.delta":
                        delta = getattr(chunk, "delta", None)
                        if delta:
                            dtype = getattr(delta, "type", None)
                            if dtype == "text":
                                txt = getattr(delta, "text", "")
                                if txt:
                                    full_response += txt
                                    yield {"type": "text", "content": txt}
                            elif dtype == "function_call":
                                # Assuming interactions API yields function_calls inside step.delta
                                call_id = getattr(delta, "id", None) or f"call_{len(function_calls_accumulated)}"
                                function_calls_accumulated[call_id] = {
                                    "name": getattr(delta, "name", ""),
                                    "arguments": getattr(delta, "args", {}),
                                    "id": call_id
                                }
                    elif hasattr(chunk, "function_calls"):
                        # Fallback parsing just in case it yields a list
                        fcs = getattr(chunk, "function_calls", None)
                        if fcs:
                            for fc in fcs:
                                call_id = getattr(fc, "id", None) or f"call_{len(function_calls_accumulated)}"
                                function_calls_accumulated[call_id] = {
                                    "name": getattr(fc, "name", ""),
                                    "arguments": getattr(fc, "args", {}),
                                    "id": call_id
                                }
            else:
                def _get_next(iterator):
                    try:
                        return next(iterator)
                    except StopIteration:
                        return None

                iterator = iter(stream)
                while True:
                    chunk = await asyncio.to_thread(_get_next, iterator)
                    if chunk is None:
                        break
                    
                    if getattr(chunk, "interaction_id", None):
                        new_interaction_id = chunk.interaction_id

                    event_type = getattr(chunk, "event_type", None)
                    if event_type == "step.delta":
                        delta = getattr(chunk, "delta", None)
                        if delta:
                            dtype = getattr(delta, "type", None)
                            if dtype == "text":
                                txt = getattr(delta, "text", "")
                                if txt:
                                    full_response += txt
                                    yield {"type": "text", "content": txt}
                            elif dtype == "function_call":
                                call_id = getattr(delta, "id", None) or f"call_{len(function_calls_accumulated)}"
                                function_calls_accumulated[call_id] = {
                                    "name": getattr(delta, "name", ""),
                                    "arguments": getattr(delta, "args", {}),
                                    "id": call_id
                                }

            if new_interaction_id:
                previous_id = new_interaction_id

            if not function_calls_accumulated:
                # No more tools to call, we are done
                break

            # Process function calls
            function_results = []
            for call_id, call_data in function_calls_accumulated.items():
                tool_name = call_data["name"]
                tool_args = call_data["arguments"]

                yield {"type": "tool_start", "tool": tool_name, "id": call_id}
                
                tool_output = await _execute_tool(tool_name, tool_args)
                
                yield {
                    "type": "tool_end",
                    "tool": tool_name,
                    "output": str(tool_output)[:300],
                }

                function_results.append({
                    "type": "function_result",
                    "name": tool_name,
                    "call_id": call_id,
                    "result": [{"type": "text", "text": str(tool_output)}],
                })
            
            # The next input is the result of the function calls
            current_input = function_results

        # Save interaction ID to memory
        if previous_id:
            memory.set_interaction_id(session_id, previous_id)

    except Exception as e:
        err_str = str(e)
        msg = f"\n\n⚠️ **Agent Error** `{type(e).__name__}`: {err_str}"
        yield {"type": "text", "content": msg}
        full_response += msg

    if full_response:
        memory.append(session_id, "assistant", full_response)

    yield {"type": "done"}
