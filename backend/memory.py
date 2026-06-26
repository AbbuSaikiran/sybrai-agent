"""
Conversation memory manager.
Stores per-session message history in memory with a sliding window.
"""
from __future__ import annotations

_sessions: dict[str, list[dict]] = {}
MAX_MESSAGES = 30  # keep last N messages per session


def get_history(session_id: str) -> list[dict]:
    return _sessions.get(session_id, [])


def append(session_id: str, role: str, content: str) -> None:
    history = _sessions.setdefault(session_id, [])
    history.append({"role": role, "content": content})
    # Trim to MAX_MESSAGES
    if len(history) > MAX_MESSAGES:
        _sessions[session_id] = history[-MAX_MESSAGES:]


def clear(session_id: str) -> None:
    _sessions.pop(session_id, None)


def all_sessions() -> list[str]:
    return list(_sessions.keys())
