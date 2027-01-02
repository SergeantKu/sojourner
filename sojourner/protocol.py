"""Shared wire-protocol validation for Sojourner's HTTP entry points.

Both ``sojourner.serve`` (the OpenAI-compatible local API) and
``sojourner.web.server`` (the web platform) accept ``messages`` arrays from
clients. They must apply the *same* validation so a malformed request is
rejected consistently regardless of which server a client talks to — a
message that is invalid for one must not silently pass through the other.

This module is intentionally dependency-free (standard library only) and has
no side effects on import, so either server can import it without pulling in
the other's machinery.
"""

from __future__ import annotations

VALID_ROLES = frozenset(("system", "user", "assistant", "tool"))
MAX_MESSAGES = 2000
MAX_MESSAGE_CHARS = 64 * 1024


def validate_messages(messages) -> list[dict]:
    """Validate and normalise an OpenAI-style ``messages`` array.

    Returns a clean list of ``{"role", "content"}`` dicts (content may be
    ``None``), or raises ``ValueError`` describing the first problem. This is
    the single source of truth for message shape; both servers call it.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    if len(messages) > MAX_MESSAGES:
        raise ValueError(f"messages must be at most {MAX_MESSAGES} items")
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in VALID_ROLES:
            raise ValueError("each message must be a dict with a valid role")
        content = m.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("message content must be a string")
        if isinstance(content, str) and len(content) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message content exceeds {MAX_MESSAGE_CHARS} characters")
        out.append({"role": m["role"], "content": content})
    return out
