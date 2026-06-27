"""
Conversation memory manager for Gemini Interactions API.
Stores per-session message history in memory with a sliding window,
as well as the stateful `interaction_id` for Gemini.
"""
from __future__ import annotations

# Maps session_id -> {"history": list[dict], "interaction_id": str}
_sessions: dict[str, dict] = {}
MAX_MESSAGES = 30  # keep last N messages per session


def get_history(session_id: str) -> list[dict]:
    return _sessions.get(session_id, {}).get("history", [])


def get_interaction_id(session_id: str) -> str | None:
    return _sessions.get(session_id, {}).get("interaction_id")


def append(session_id: str, role: str, content: str) -> None:
    session = _sessions.setdefault(session_id, {"history": [], "interaction_id": None})
    history = session["history"]
    history.append({"role": role, "content": content})
    # Trim to MAX_MESSAGES
    if len(history) > MAX_MESSAGES:
        session["history"] = history[-MAX_MESSAGES:]


def set_interaction_id(session_id: str, interaction_id: str) -> None:
    session = _sessions.setdefault(session_id, {"history": [], "interaction_id": None})
    session["interaction_id"] = interaction_id


def clear(session_id: str) -> None:
    _sessions.pop(session_id, None)


def all_sessions() -> list[str]:
    return list(_sessions.keys())
