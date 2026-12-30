"""HTTP 直连模式：绕开 litellm，直接发流式请求。

支持 OpenAI 兼容 `/chat/completions`（默认）与 Anthropic `/v1/messages`；
两者只在 _Protocol 描述的五处不同，收发与计时共用 single_request_sync。

纯函数（parse_sse_line/extract_delta_text）可直接单测，不连网络；
single_request_sync 是唯一含 I/O 的入口，自洽处理全部异常——任何环节
抛出都被就地转成带 error_code/error_msg 的结果字典，绝不外抛（与
runner.py::_single_request 的 A2 契约一致，见 spec 2026-07-22 §3.4）。
"""

import json
import os
import sys
import time
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple
from urllib.parse import urlsplit

import requests
from litellm import token_counter

from llmperf import anthropic_protocol
from llmperf.benchmark.record import build_record
from llmperf.token_accounting import (
    ServerUsage,
    is_opening_usage_chunk,
    parse_openai_usage,
)


def parse_sse_line(raw_line: bytes) -> Optional[Dict[str, Any]]:
    """'data: {...}' -> dict。'data: [DONE]' / 空行 / 非 data: 行（如 ': ping'）-> None。"""
    line = raw_line.strip()
    if not line:
        return None
    stem = b"data: "
    if not line.startswith(stem):
        return None
    payload = line[len(stem) :]
    if payload == b"[DONE]":
        return None
    return json.loads(payload)


def _is_openai_end(raw_line: bytes, data: Optional[Dict[str, Any]]) -> bool:
    return raw_line.strip() == b"data: [DONE]"


def _is_anthropic_end(raw_line: bytes, data: Optional[Dict[str, Any]]) -> bool:
    return data is not None and anthropic_protocol.is_message_stop(data)


def extract_delta_text(data: Dict[str, Any]) -> Optional[str]:
    """从解析出的 chunk dict 取 delta 文本，优先 reasoning_content 其次 content。

    choices 为空列表时（include_usage 末帧）安全返回 None，不做 [0] 下标
    （H3 教训：runner.py 的 litellm 路径就是踩了这个坑才补的守卫）。
    """
    choices = data.get("choices")
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    return delta.get("reasoning_content") or delta.get("content")


def has_reasoning_delta(data: Dict[str, Any]) -> bool:
    """chunk 里是否下发了推理文本（决定可见 Token 数是否含推理）。"""
    choices = data.get("choices")
    if not choices:
        return False
    return bool((choices[0].get("delta") or {}).get("reasoning_content"))


def _build_url(api_base: str) -> str:
    address = api_base
    if not address.endswith("/"):
        address += "/"
    return address + "chat/completions"


def _read_key(api_key_env: str, header: str) -> Optional[str]:
    key = os.environ.get(api_key_env)
    if not key:
        print(
            "warning: env var '%s' not set, sending request without "
            "%s header" % (api_key_env, header),
            file=sys.stderr,
        )
    return key


def _build_headers(api_key_env: str) -> Dict[str, str]:
    key = _read_key(api_key_env, "Authorization")
    return {"Authorization": "Bearer %s" % key} if key else {}


# 一个事件里我们关心的内容：(增量文本, 是否推理文本, 服务端用量)。
_Event = Tuple[Optional[str], bool, Optional[ServerUsage]]


class _StreamError(Exception):
    """流内 error 事件；status_code 复用错误码提取逻辑。"""

    def __init__(self, error_code: Any, message: str) -> None:
        super().__init__(message)
        self.status_code = error_code


def _read_openai_event(data: Dict[str, Any]) -> _Event:
    error = data.get("error")
    if error:
        # "code": null 记 -1（同 Ray 客户端）；留 None 会被判成 empty_response。
        code = error.get("code")
        raise _StreamError(-1 if code is None else code, error.get("message", ""))
    # usage 末帧的 choices 为空，与取文本互不影响。
    return (
        extract_delta_text(data),
        has_reasoning_delta(data),
        parse_openai_usage(data.get("usage")),
    )


def _read_anthropic_event(data: Dict[str, Any]) -> _Event:
    error = anthropic_protocol.extract_error(data)
    if error is not None:
        raise _StreamError(*error)
    text = anthropic_protocol.extract_delta_text(data)
    return (
        text,
        bool(text) and anthropic_protocol.is_thinking_delta(data),
        anthropic_protocol.extract_usage(data),
    )


def _build_anthropic_headers(api_key_env: str) -> Dict[str, str]:
    return anthropic_protocol.request_headers(
        _read_key(api_key_env, "x-api-key"), os.environ
    )


class _Protocol(NamedTuple):
    url: Callable[[str], str]
    headers: Callable[[str], Dict[str, str]]
    parse_line: Callable[[bytes], Optional[Dict[str, Any]]]
    read_event: Callable[[Dict[str, Any]], _Event]
    # 该行是否为流的结束标记（没等到即截断流）。
    is_end: Callable[[bytes, Optional[Dict[str, Any]]], bool]


_PROTOCOLS = {
    "openai": _Protocol(
        _build_url,
        _build_headers,
        parse_sse_line,
        _read_openai_event,
        _is_openai_end,
    ),
    "anthropic": _Protocol(
        anthropic_protocol.messages_url,
        _build_anthropic_headers,
        anthropic_protocol.parse_data_line,
        _read_anthropic_event,
        _is_anthropic_end,
    ),
}


def single_request_sync(
    model: str,
    api_base: str,
    api_key_env: str,
    num_input_tokens: int,
    request_timeout: float,
    body: Dict[str, Any],
    llm_api: str = "openai",
) -> Dict[str, Any]:
    """完整同步实现：POST + 消费 SSE + 计费。绝不抛出，任何异常都转成失败记录。

    在专属线程池里执行（见 runner.py::run_benchmark 的 http_executor），
    因此故意保持完全同步，不做任何 asyncio 相关操作。
    """
    protocol = _PROTOCOLS[llm_api]
    url = protocol.url(api_base)
    headers = protocol.headers(api_key_env)

    ttft = 0.0
    generated_text = ""
    error_code: Optional[str] = None
    error_msg = ""
    e2e = 0.0
    local_tokens = 0
    usage = None
    reasoning_delivered = False
    completed = False
    first_chunk = True
    start = time.monotonic()

    try:
        with requests.post(
            url,
            json=body,
            headers=headers,
            stream=True,
            timeout=request_timeout,
        ) as response:
            if response.status_code != 200:
                error_msg = response.text
                error_code = str(response.status_code)
                response.raise_for_status()
            for raw_line in response.iter_lines(chunk_size=None):
                data = protocol.parse_line(raw_line)
                completed = completed or protocol.is_end(raw_line, data)
                if data is None:
                    continue
                piece, is_reasoning, event_usage = protocol.read_event(data)
                if first_chunk and is_opening_usage_chunk(data):
                    event_usage = None
                first_chunk = False
                usage = event_usage or usage
                reasoning_delivered = reasoning_delivered or is_reasoning
                if piece:
                    if ttft == 0:
                        ttft = time.monotonic() - start
                    generated_text += piece
        e2e = time.monotonic() - start
        local_tokens = token_counter(model=model, text=generated_text)
    except Exception as e:
        error_msg = error_msg or str(e)
        if error_code is None:
            sc = getattr(e, "status_code", None)
            error_code = "unknown" if sc is None else str(sc)

    # Results get shared; keep the gateway address out of them.
    host = urlsplit(api_base).hostname
    if host:
        error_msg = error_msg.replace(host, "<api_base>")

    return build_record(
        num_input_tokens=num_input_tokens,
        ttft=ttft,
        e2e=e2e,
        generated_text=generated_text,
        local_tokens=local_tokens,
        usage=usage,
        reasoning_delivered=reasoning_delivered,
        error_code=error_code,
        error_msg=error_msg,
        truncated=not completed,
    )
