"""Messages API (``POST /v1/messages``) protocol parsing shared by both routes.

Covers SSE lines, stream events, usage and endpoint resolution. This module
must not import Ray: the asyncio ``benchmark`` package uses it too.
"""

import json
from typing import Any, Dict, Mapping, Optional, Tuple

from llmperf.token_accounting import ServerUsage, parse_anthropic_usage

# Anthropic requires max_tokens; fall back to this when the caller omits it.
DEFAULT_MAX_TOKENS = 512
DEFAULT_API_BASE = "https://api.anthropic.com"
DEFAULT_API_VERSION = "2023-06-01"
API_KEY_ENV = "ANTHROPIC_API_KEY"


def normalize_api_base(base: str) -> str:
    """Drop trailing slashes and ``/v1`` so appending the path is safe."""
    base = base.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base


def messages_url(api_base: str) -> str:
    return normalize_api_base(api_base) + "/v1/messages"


def resolve_api_base(api_base: Optional[str], env: Mapping[str, str]) -> str:
    """Explicit value, then ``ANTHROPIC_API_BASE``, then the official address."""
    return normalize_api_base(
        api_base or env.get("ANTHROPIC_API_BASE") or DEFAULT_API_BASE
    )


def resolve_endpoint(env: Mapping[str, str]) -> Tuple[str, str]:
    """Return ``(messages_url, api_key)`` from the environment (Ray route).

    ``ANTHROPIC_API_BASE``/``ANTHROPIC_API_KEY`` win. Without them, fall back
    to ``OPENAI_API_BASE``/``OPENAI_API_KEY`` so a gateway that speaks both
    protocols needs no extra variables.
    """
    if env.get(API_KEY_ENV):
        base = resolve_api_base(None, env)
        key = env[API_KEY_ENV]
    elif env.get("OPENAI_API_KEY") and env.get("OPENAI_API_BASE"):
        base = env["OPENAI_API_BASE"]
        key = env["OPENAI_API_KEY"]
    else:
        raise ValueError(
            "set ANTHROPIC_API_KEY (and optionally ANTHROPIC_API_BASE), "
            "or OPENAI_API_BASE + OPENAI_API_KEY for a gateway that serves /v1/messages."
        )
    return messages_url(base), key


def request_headers(api_key: Optional[str], env: Mapping[str, str]) -> Dict[str, str]:
    """Headers for one request; ``x-api-key`` is left out without a key."""
    headers = {
        "anthropic-version": env.get("ANTHROPIC_VERSION", DEFAULT_API_VERSION),
        "content-type": "application/json",
    }
    if api_key:
        headers["x-api-key"] = api_key
    return headers


def parse_data_line(line: bytes) -> Optional[Dict[str, Any]]:
    """Extract the JSON payload from an Anthropic SSE line.

    The Messages API interleaves ``event:`` lines, ``data:`` lines, ``: ping``
    heartbeats and blank separators. Only ``data:`` lines carry JSON we care
    about; everything else returns ``None``.
    """
    stem = b"data: "
    line = line.strip()
    if not line.startswith(stem):
        return None
    return json.loads(line[len(stem) :])


def extract_delta_text(data: Dict[str, Any]) -> Optional[str]:
    """Return the incremental text from a ``content_block_delta`` event.

    Handles both regular ``text_delta`` blocks and ``thinking_delta`` blocks
    (reasoning models), mirroring the reasoning_content handling in the OpenAI
    client so the first thinking token counts toward TTFT. Other events return
    None.
    """
    if data.get("type") != "content_block_delta":
        return None
    delta = data.get("delta", {})
    if delta.get("type") == "text_delta":
        return delta.get("text")
    if delta.get("type") == "thinking_delta":
        return delta.get("thinking")
    return None


def is_thinking_delta(data: Dict[str, Any]) -> bool:
    return data.get("delta", {}).get("type") == "thinking_delta"


def extract_usage(data: Dict[str, Any]) -> Optional[ServerUsage]:
    """Server usage of a ``message_delta`` event, the only one with final counts."""
    if data.get("type") != "message_delta":
        return None
    return parse_anthropic_usage(data.get("usage"))


def is_message_stop(data: Dict[str, Any]) -> bool:
    """True for the event that marks a complete stream."""
    return data.get("type") == "message_stop"


def extract_error(data: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """``(type, message)`` of an in-stream ``error`` event, else None."""
    if data.get("type") != "error":
        return None
    error = data.get("error", {})
    return error.get("type", ""), error.get("message", "")
