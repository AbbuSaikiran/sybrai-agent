"""
Tool-using AI Agent using OpenAI Chat Completions API with function calling.
Streams responses back as async generator of event dicts consumed by main.py.
"""
from __future__ import annotations

import json
import subprocess
import asyncio
from pathlib import Path
from typing import AsyncGenerator, Dict, List

from openai import AsyncOpenAI

import memory
import rag as rag_module

client = AsyncOpenAI()

ROOT = Path(__file__).parent.parent
UPLOAD_DIR = ROOT / "uploads"

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an advanced AI assistant with access to powerful tools. Use them whenever appropriate to give the best possible answer.

Available tools:
• web_search(query) — Search the internet for real-time or current information
• execute_code(code) — Run Python code and capture stdout/stderr
• search_documents(query) — Semantic search over user-uploaded documents (RAG)
• read_file(filename) — Read the full content of an uploaded file

Behavior guidelines:
- Think step by step before answering complex questions
- Always use web_search for questions about recent events, prices, news, or anything that may change over time
- Use execute_code for math, data processing, simulations, or demonstrations
- Use search_documents when the user seems to be asking about uploaded content
- Show tool results clearly and integrate them into your answer
- Format responses with Markdown: use headers, bullet points, and code blocks
- Cite sources when using web search results
"""

# ── Tool definitions (OpenAI function format) ─────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the internet for up-to-date information on any topic",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute Python code in a subprocess and return the output",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Valid Python code to execute"
                    }
                },
                "required": ["code"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search through user-uploaded documents using semantic similarity",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant document sections"
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full content of a specific uploaded file",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The name of the file to read (e.g. 'report.pdf')"
                    }
                },
                "required": ["filename"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
]

# ── Tool implementations ──────────────────────────────────────────────────────

async def _web_search(query: str) -> str:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=6))
        if not results:
            return "No results found."
        parts = []
        for r in results:
            parts.append(
                f"**{r.get('title', '')}**\n"
                f"{r.get('body', '')}\n"
                f"🔗 {r.get('href', '')}"
            )
        return "\n\n---\n\n".join(parts)
    except Exception as e:
        return f"Web search error: {e}"


async def _execute_code(code: str) -> str:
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
            return "⚠️ Code execution timed out (15 second limit)."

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


async def _search_documents(query: str) -> str:
    return rag_module.search(query)


async def _read_file(filename: str) -> str:
    path = UPLOAD_DIR / filename
    if not path.exists():
        return f"File '{filename}' not found. Available: {rag_module.get_doc_list()}"
    try:
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            return text[:8000] + ("…[truncated]" if len(text) > 8000 else "")
        return path.read_text(errors="ignore")[:8000]
    except Exception as e:
        return f"Error reading file: {e}"


TOOL_MAP = {
    "web_search": _web_search,
    "execute_code": _execute_code,
    "search_documents": _search_documents,
    "read_file": _read_file,
}

# ── Agentic streaming loop ────────────────────────────────────────────────────

async def run_agent_stream(
    message: str, session_id: str
) -> AsyncGenerator[dict, None]:
    """
    Async generator that yields event dicts:
      {"type": "text",        "content": "..."}
      {"type": "tool_start",  "tool": "...", "id": "..."}
      {"type": "tool_result", "tool": "...", "output": "..."}
      {"type": "tool_end",    "tool": "..."}
      {"type": "done"}
    """
    # Build message list from history + new message
    history = memory.get_history(session_id)
    memory.append(session_id, "user", message)

    messages: list[dict] = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history
        + [{"role": "user", "content": message}]
    )

    full_response = ""

    # Agentic loop – keep calling the model until no more tool calls
    while True:
        stream = await client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=TOOLS,
            stream=True,
            temperature=0.7,
        )

        # Accumulate streaming response
        current_text = ""
        tool_calls_raw: dict[int, dict] = {}  # index → tool call dict

        async for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            if choice is None:
                continue

            delta = choice.delta

            # Stream text
            if delta.content:
                current_text += delta.content
                full_response += delta.content
                yield {"type": "text", "content": delta.content}

            # Accumulate tool calls (may arrive in multiple chunks)
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_raw:
                        tool_calls_raw[idx] = {
                            "id": tc.id or "",
                            "name": "",
                            "arguments": "",
                        }
                    if tc.id:
                        tool_calls_raw[idx]["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            tool_calls_raw[idx]["name"] += tc.function.name
                            # Emit tool_start as soon as we know the name
                            if tool_calls_raw[idx]["name"] and not tool_calls_raw[idx].get("_started"):
                                tool_calls_raw[idx]["_started"] = True
                                yield {
                                    "type": "tool_start",
                                    "tool": tool_calls_raw[idx]["name"],
                                    "id": tool_calls_raw[idx]["id"],
                                }
                        if tc.function.arguments:
                            tool_calls_raw[idx]["arguments"] += tc.function.arguments

            finish = choice.finish_reason

        # No tool calls → we're done
        if not tool_calls_raw:
            break

        # Add assistant message (with tool_calls) to context
        tool_calls_list = []
        for idx in sorted(tool_calls_raw.keys()):
            tc = tool_calls_raw[idx]
            tool_calls_list.append({
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": tc["arguments"],
                },
            })

        messages.append({
            "role": "assistant",
            "content": current_text or None,
            "tool_calls": tool_calls_list,
        })

        # Execute all tools and add results
        for tc_msg in tool_calls_list:
            name = tc_msg["function"]["name"]
            try:
                args = json.loads(tc_msg["function"]["arguments"])
            except json.JSONDecodeError:
                args = {}

            yield {"type": "tool_running", "tool": name}

            fn = TOOL_MAP.get(name)
            if fn:
                result = await fn(**args)
            else:
                result = f"Unknown tool: {name}"

            yield {"type": "tool_end", "tool": name, "output": result[:300]}

            messages.append({
                "role": "tool",
                "tool_call_id": tc_msg["id"],
                "content": result,
            })

    # Persist assistant response to memory
    memory.append(session_id, "assistant", full_response)
    yield {"type": "done"}
