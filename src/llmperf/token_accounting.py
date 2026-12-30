"""Token counting rules shared by both benchmark routes.

Terms follow GLOSSARY.md. This module must not import Ray: the asyncio
``benchmark`` package uses it too.
"""

from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

# Where a request's output token count came from.
TOKEN_SOURCE_SERVER = "server"
TOKEN_SOURCE_LOCAL = "local_estimate"


class ServerUsage(NamedTuple):
    """Token counts reported by the server for one request.

    ``output_tokens`` includes reasoning. ``reasoning_tokens`` is None when the
    server gave no breakdown, which is not the same as 0.
    ``reasoning_is_summary`` is True for protocols whose delivered reasoning
    text is normally a summary of the reasoning counted in ``output_tokens``.
    """

    output_tokens: int
    reasoning_tokens: Optional[int] = None
    reasoning_is_summary: bool = False


class TokenCounts(NamedTuple):
    output_tokens: int
    visible_tokens: int
    source: str


def count_text_tokens(tokenizer: Any, text: str) -> int:
    """Local estimate of ``text`` with a Hugging Face tokenizer.

    Special tokens are left out: the Llama tokenizer would add BOS, so that
    empty text counts 1.
    """
    return len(tokenizer.encode(text, add_special_tokens=False))


def parse_openai_usage(usage: Any) -> Optional[ServerUsage]:
    """Read a Chat Completions ``usage`` object; None if it has no output count."""
    if not isinstance(usage, dict):
        return None
    output_tokens = usage.get("completion_tokens")
    if not isinstance(output_tokens, int):
        return None
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return ServerUsage(output_tokens, reasoning if isinstance(reasoning, int) else None)


def parse_anthropic_usage(usage: Any) -> Optional[ServerUsage]:
    """Read the ``usage`` of a Messages API ``message_delta`` event.

    Its counts are cumulative. The one in ``message_start`` is only an opening
    placeholder for the output count, so do not pass that here.
    """
    if not isinstance(usage, dict):
        return None
    output_tokens = usage.get("output_tokens")
    if not isinstance(output_tokens, int):
        return None
    details = usage.get("output_tokens_details")
    reasoning = details.get("thinking_tokens") if isinstance(details, dict) else None
    return ServerUsage(
        output_tokens,
        reasoning if isinstance(reasoning, int) else None,
        reasoning_is_summary=True,
    )


def is_opening_usage_chunk(data: Dict[str, Any]) -> bool:
    """Whether the usage on a stream's first chunk is only a placeholder.

    It is when that chunk carries choices and does not finish the answer. A
    usage-only chunk, or one with a finish reason, holds final counts.
    """
    choices = data.get("choices")
    return bool(choices) and not choices[0].get("finish_reason")


def usage_from_litellm_chunks(chunks: List[Any]) -> Optional[ServerUsage]:
    """Server usage among the chunks a LiteLLM stream kept, or None.

    Pass the stream wrapper's ``chunks``, not the usage chunk it emits at the
    end: that one holds LiteLLM's own token estimate when the provider reported
    nothing. The first chunk is skipped because a usage there is only an opening
    count (Anthropic's ``message_start``).
    """
    for chunk in reversed(chunks[1:]):
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            return parse_openai_usage(
                usage if isinstance(usage, dict) else usage.model_dump()
            )
    return None


def server_visible_tokens(
    usage: Optional[ServerUsage], reasoning_delivered: bool
) -> Optional[int]:
    """Visible Token count according to the server, or None if it cannot tell.

    ``reasoning_delivered`` says whether reasoning text arrived in the stream.
    If it did, every output token is visible, unless that text is only a
    summary, which leaves the count to the local estimate. If it did not, the
    reasoning count is subtracted; without one (or with one exceeding the output
    count) hidden reasoning cannot be ruled out, so the caller must use its
    local estimate.
    """
    if usage is None:
        return None
    if reasoning_delivered:
        return None if usage.reasoning_is_summary else usage.output_tokens
    reasoning = usage.reasoning_tokens
    if reasoning is None or reasoning > usage.output_tokens:
        return None
    return usage.output_tokens - reasoning


def classify_response(
    error_code: Optional[Union[int, str]],
    error_msg: str,
    generated_text: str,
    usage: Optional[ServerUsage],
    truncated: bool = False,
) -> Tuple[Optional[Union[int, str]], str]:
    """``(error_code, error_msg)`` after judging how the response ended.

    An existing error code is never overwritten. Otherwise a ``truncated``
    stream (it ended without its end marker) is a ``truncated_stream`` error,
    and a complete response with no visible text is an ``empty_response``
    error. Errors stay out of the latency quantiles.
    """
    if error_code is not None:
        return error_code, error_msg
    if truncated:
        return "truncated_stream", error_msg or "stream ended without its end marker"
    if generated_text:
        return error_code, error_msg
    error_msg = error_msg or "response contained no visible text"
    if usage is not None:
        error_msg += " (server output tokens: %d)" % usage.output_tokens
    return "empty_response", error_msg


def resolve_token_counts(
    server_output: Optional[int],
    server_visible: Optional[int],
    local_tokens: int,
) -> TokenCounts:
    """Combine server usage with the local estimate of the received text.

    Server usage wins. A server count of 0 alongside received text is treated
    as missing.
    """
    if server_output is None or (server_output <= 0 and local_tokens > 0):
        return TokenCounts(local_tokens, local_tokens, TOKEN_SOURCE_LOCAL)
    visible = local_tokens if server_visible is None else server_visible
    return TokenCounts(server_output, visible, TOKEN_SOURCE_SERVER)


def inter_token_latency(e2e_s: float, ttft_s: float, visible_tokens: int) -> float:
    """``(E2E - TTFT) / (visible tokens - 1)``; 0 with at most one visible token."""
    if visible_tokens <= 1:
        return 0
    # A request that failed mid-stream has a TTFT but E2E=0.
    return max(e2e_s - ttft_s, 0) / (visible_tokens - 1)


def with_include_usage(body: Dict[str, Any]) -> Dict[str, Any]:
    """Ask an OpenAI-compatible stream for server usage, in place.

    Apply after merging user parameters into ``body``. ``"stream_options": null``
    removes the field, for gateways that reject it.
    """
    options = body.get("stream_options", {})
    if options is None:
        del body["stream_options"]
    else:
        body["stream_options"] = {"include_usage": True, **options}
    return body
