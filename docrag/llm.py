"""Thin wrapper around the Anthropic SDK.

All Claude calls go through here so that the rest of the app can ask
``llm.available()`` and degrade gracefully to offline mode.
"""
from __future__ import annotations

import base64
import os
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)

# Server-side refusal fallback (beta): if the model declines, the API re-runs the
# request on a fallback model inside the same call.
_BETAS = ["server-side-fallback-2026-07-01"]


class LLMUnavailable(RuntimeError):
    pass


def _has_credentials() -> bool:
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores a profile here; the SDK picks it up automatically.
    return (Path.home() / ".config" / "anthropic").exists()


def available() -> bool:
    if config.LLM_MODE == "offline":
        return False
    if config.LLM_MODE == "claude":
        return True
    return _has_credentials()


@lru_cache(maxsize=1)
def client():
    import anthropic

    if not available():
        raise LLMUnavailable("No Anthropic credentials (run `ant auth login` or set ANTHROPIC_API_KEY).")
    return anthropic.Anthropic()


def _common(model: str | None, max_tokens: int, effort: str | None) -> dict:
    return dict(
        model=model or config.MODEL,
        max_tokens=max_tokens,
        betas=_BETAS,
        fallbacks="default",
        thinking={"type": "adaptive"},
        output_config={"effort": effort or config.EFFORT},
    )


def _check(resp) -> None:
    if resp.stop_reason == "refusal":
        cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
        raise LLMUnavailable(f"Claude declined the request (category: {cat}).")


def complete(system: str, content: str | list, *, model: str | None = None,
             max_tokens: int = 4000, effort: str | None = None) -> str:
    resp = client().beta.messages.create(
        system=system,
        messages=[{"role": "user", "content": content}],
        **_common(model, max_tokens, effort),
    )
    _check(resp)
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def parse(system: str, content: str | list, schema: type[T], *, model: str | None = None,
          max_tokens: int = 8000, effort: str | None = None) -> T:
    """Structured output validated against a Pydantic model."""
    common = _common(model, max_tokens, effort)
    resp = client().beta.messages.parse(
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=schema,
        **common,
    )
    _check(resp)
    return resp.parsed_output


def image_block(png: bytes) -> dict:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png",
                   "data": base64.standard_b64encode(png).decode()},
    }
