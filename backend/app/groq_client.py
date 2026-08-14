"""Thin async client for the Groq Chat Completions API.

Groq exposes an OpenAI-compatible endpoint at
``https://api.groq.com/openai/v1``. We only need the chat completions
route, so this module keeps a single small ``chat_completion`` coroutine
using httpx.

Auth is via the ``GROQ_API_KEY`` environment variable. Callers should
check :func:`has_api_key` (or rely on MOCK mode) before invoking.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import httpx

GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

# Valid model IDs for this project. Do NOT invent others.
MODEL_LARGE = "openai/gpt-oss-120b"      # primary / large
MODEL_SMALL = "openai/gpt-oss-20b"       # small
MODEL_OTHER = "llama-3.1-8b-instant"     # other family (Llama)

SUPPORTED_MODELS = [MODEL_LARGE, MODEL_SMALL, MODEL_OTHER]


class GroqError(RuntimeError):
    """Raised when the Groq API returns an error or is unreachable."""


def has_api_key() -> bool:
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def resolve_model(model: Optional[str], default: str) -> str:
    """Return a valid model id, falling back to the configured default."""
    if model and model in SUPPORTED_MODELS:
        return model
    return default


async def chat_completion(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 800,
    timeout: float = 60.0,
) -> str:
    """Call Groq chat completions and return the assistant message text.

    Raises :class:`GroqError` on any failure so the caller can map it to a
    clean HTTP response.
    """
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise GroqError("GROQ_API_KEY is not set")

    url = f"{GROQ_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:  # network / timeout
        raise GroqError(f"Network error calling Groq: {exc}") from exc

    if resp.status_code != 200:
        # Surface the API error body when possible (JSON-safe).
        detail: Any
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text
        raise GroqError(f"Groq API error {resp.status_code}: {detail}")

    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise GroqError(f"Unexpected Groq response shape: {exc}") from exc

    return (content or "").strip()
