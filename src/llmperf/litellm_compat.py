"""Workarounds for what litellm does to a stream.

Some releases in the supported range (seen on 1.61.20, not on 1.61.13) discard a
chunk whose delta carries only ``reasoning_content``, unless the delta also has
``provider_specific_fields``. The text never reaches the caller, which skews TTFT
and can turn a reasoning-only answer into an empty response.

It also ends a cut-off stream with a made-up ``finish_reason="stop"``; see
``stream_was_truncated``.
"""

from typing import Any

# Providers for which the wrapper's received_finish_reason was checked to stay
# None on a cut-off stream (litellm 1.61.13 and 1.61.20).
# Other OpenAI-compatible providers (together_ai, mistral, ...) report "openai";
# the ones below keep their own name and were checked on 1.61.13 and 1.61.20.
_TRUNCATION_CHECKED_PROVIDERS = (
    "openai",
    "anthropic",
    "azure",
    "groq",
    "deepseek",
    "openrouter",
)


def stream_was_truncated(response: Any) -> bool:
    """Whether a fully read litellm stream never got the provider's finish reason.

    litellm does not show the end marker, so a stream cut off after the finish
    reason still counts as complete. False for other providers and for anything
    that is not a litellm stream.
    """
    if getattr(response, "custom_llm_provider", None) not in (
        _TRUNCATION_CHECKED_PROVIDERS
    ):
        return False
    return getattr(response, "received_finish_reason", "unknown") is None


def _mark_reasoning(chunk: Any) -> Any:
    """Set the field litellm looks at on a raw chunk that carries reasoning."""
    for choice in getattr(chunk, "choices", None) or []:
        delta = getattr(choice, "delta", None)
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning and not getattr(delta, "provider_specific_fields", None):
            delta.provider_specific_fields = {"reasoning_content": reasoning}
    return chunk


async def _mark_async(stream: Any):
    async for chunk in stream:
        yield _mark_reasoning(chunk)


def keep_reasoning_chunks(response: Any) -> Any:
    """For ``litellm.completion(stream=True)``; call before reading the response.

    Anything without an iterator in ``completion_stream`` is returned unchanged.
    """
    stream = getattr(response, "completion_stream", None)
    if hasattr(stream, "__next__"):
        response.completion_stream = (_mark_reasoning(chunk) for chunk in stream)
    return response


def akeep_reasoning_chunks(response: Any) -> Any:
    """``keep_reasoning_chunks`` for ``litellm.acompletion(stream=True)``.

    Separate because some litellm iterators support both protocols.
    """
    if hasattr(getattr(response, "completion_stream", None), "__aiter__"):
        response.completion_stream = _mark_async(response.completion_stream)
        return response
    return keep_reasoning_chunks(response)
