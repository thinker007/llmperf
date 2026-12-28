"""Workaround for litellm dropping reasoning-only stream chunks.

Some releases in the supported range (seen on 1.61.20, not on 1.61.13) discard a
chunk whose delta carries only ``reasoning_content``, unless the delta also has
``provider_specific_fields``. The text never reaches the caller, which skews TTFT
and can turn a reasoning-only answer into an empty response.
"""

from typing import Any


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
