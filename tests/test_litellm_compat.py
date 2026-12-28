"""litellm_compat：同步/异步包装各自只走自己的协议。"""

import asyncio
from types import SimpleNamespace

from llmperf.litellm_compat import akeep_reasoning_chunks, keep_reasoning_chunks


def _chunk():
    delta = SimpleNamespace(reasoning_content="think", provider_specific_fields=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class _BothProtocols:
    """同 litellm 的 Anthropic 迭代器：同步与异步协议都实现。"""

    def __init__(self):
        self._chunks = iter([_chunk()])

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        for chunk in self._chunks:
            return chunk
        raise StopAsyncIteration


def _fields(chunk):
    return chunk.choices[0].delta.provider_specific_fields


def test_sync_wrapper_stays_sync():
    response = SimpleNamespace(completion_stream=_BothProtocols())

    chunk = next(keep_reasoning_chunks(response).completion_stream)

    assert _fields(chunk) == {"reasoning_content": "think"}


def test_async_wrapper_stays_async():
    response = SimpleNamespace(completion_stream=_BothProtocols())

    async def _read():
        return [c async for c in akeep_reasoning_chunks(response).completion_stream]

    assert _fields(asyncio.run(_read())[0]) == {"reasoning_content": "think"}
