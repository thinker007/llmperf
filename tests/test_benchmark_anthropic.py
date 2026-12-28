"""benchmark 直连 /v1/messages（issue #10）：CLI 驱动，假网络，无 Ray。

事件形状取自 Messages API 官方 streaming 文档。
"""

import json
import os
import subprocess
import sys

import pytest
import requests

from llmperf import common_metrics as cm
from llmperf.benchmark import __main__ as cli
from llmperf.benchmark import http_client, runner


class _FakeResponse:
    def __init__(self, lines=(), status_code=200, text=""):
        self.status_code = status_code
        self.text = text
        self._lines = list(lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self, chunk_size=None):
        return iter(self._lines)

    def raise_for_status(self):
        if self.status_code != 200:
            raise requests.exceptions.HTTPError("%s error" % self.status_code)


def _sse(event):
    return [
        ("event: %s" % event["type"]).encode(),
        ("data: %s" % json.dumps(event)).encode(),
        b"",
    ]


def _delta(kind, field, value):
    return {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": kind, field: value},
    }


def _stream(text="one two", thinking=None, output_tokens=None, thinking_tokens=None):
    events = [
        {
            "type": "message_start",
            "message": {"usage": {"input_tokens": 25, "output_tokens": 1}},
        },
        {"type": "ping"},
    ]
    if thinking is not None:
        events.append(_delta("thinking_delta", "thinking", thinking))
    if text:
        events.append(_delta("text_delta", "text", text))
    closing = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
    if output_tokens is not None:
        closing["usage"] = {"output_tokens": output_tokens}
        if thinking_tokens is not None:
            closing["usage"]["output_tokens_details"] = {
                "thinking_tokens": thinking_tokens
            }
    events += [closing, {"type": "message_stop"}]
    return [line for event in events for line in _sse(event)]


def _run(monkeypatch, tmp_path, response, extra=()):
    """跑一次 CLI，返回 (summary, records, 发出的请求)。"""
    calls = []

    def _fake_post(url, **kwargs):
        calls.append(dict(kwargs, url=url))
        return response

    async def _no_litellm(**body):
        raise AssertionError("litellm must not be called")

    monkeypatch.setattr(http_client.requests, "post", _fake_post)
    monkeypatch.setattr(runner, "acompletion", _no_litellm)
    monkeypatch.setattr(
        http_client, "token_counter", lambda model, text: len(text.split())
    )
    monkeypatch.setattr(runner, "sample_prompt", lambda *a, **k: ("hello", 2))
    monkeypatch.setattr(runner, "sample_output_len", lambda *a, **k: 50)

    cli.main(
        [
            "--model",
            "claude-x",
            "--llm-api",
            "anthropic",
            "--max-num-completed-requests",
            "3",
            "--num-concurrent-requests",
            "2",
            "--results-dir",
            str(tmp_path),
        ]
        + list(extra)
    )
    summary = json.loads(next(tmp_path.glob("*_summary.json")).read_text())
    records = json.loads(next(tmp_path.glob("*_individual_responses.json")).read_text())
    return summary, records, calls


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERSION", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak")


@pytest.mark.parametrize("extra", [[], ["--request-rate", "1000"]])
def test_closed_and_open_loop_post_to_messages(monkeypatch, tmp_path, extra):
    response = _FakeResponse(_stream(output_tokens=15))
    summary, records, calls = _run(monkeypatch, tmp_path, response, extra)

    assert summary[cm.NUM_COMPLETED_REQUESTS] == 3
    assert summary[cm.NUM_ERRORS] == 0
    assert summary["llm_api"] == "anthropic"
    assert summary["backend"] == "http"
    assert summary["api_base"] == "https://api.anthropic.com"
    assert len(calls) == 3
    call = calls[0]
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    assert call["headers"]["x-api-key"] == "ak"
    assert call["headers"]["anthropic-version"] == "2023-06-01"
    # Messages API 不接受 system 角色消息，也没有 stream_options。
    assert call["json"] == {
        "model": "claude-x",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "max_tokens": 50,
    }


@pytest.mark.parametrize(
    "extra, expected",
    [
        ([], "https://env.example"),
        (["--api-base", "https://flag.example/v1/"], "https://flag.example"),
    ],
)
def test_api_base_flag_then_env(monkeypatch, tmp_path, extra, expected):
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://env.example")
    response = _FakeResponse(_stream(output_tokens=15))
    summary, _, calls = _run(monkeypatch, tmp_path, response, extra)

    assert calls[0]["url"] == expected + "/v1/messages"
    assert summary["api_base"] == expected


def test_api_key_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("MY_KEY", "mine")
    response = _FakeResponse(_stream(output_tokens=15))
    _, _, calls = _run(monkeypatch, tmp_path, response, ["--api-key-env", "MY_KEY"])

    assert calls[0]["headers"]["x-api-key"] == "mine"


@pytest.mark.parametrize(
    "stream, output, visible, source",
    [
        (_stream(output_tokens=100, thinking_tokens=90), 100, 10, "server"),
        (
            # 下发的 thinking 通常只是摘要：可见数取下发文本的本地估算。
            _stream(thinking="hmm ", output_tokens=100, thinking_tokens=90),
            100,
            3,
            "server",
        ),
        # 没有 message_delta 用量时，message_start 的开场计数不能采用。
        (_stream(), 2, 2, "local_estimate"),
    ],
)
def test_server_usage(monkeypatch, tmp_path, stream, output, visible, source):
    _, records, _ = _run(monkeypatch, tmp_path, _FakeResponse(stream))

    assert records[0][cm.NUM_OUTPUT_TOKENS] == output
    assert records[0][cm.NUM_VISIBLE_TOKENS] == visible
    assert records[0][cm.TOKEN_SOURCE] == source
    assert records[0][cm.TTFT] > 0


def test_empty_response(monkeypatch, tmp_path):
    response = _FakeResponse(
        _stream(text="", output_tokens=64, thinking_tokens=64),
    )
    summary, records, _ = _run(monkeypatch, tmp_path, response)

    assert summary[cm.ERROR_CODE_FREQ] == {"empty_response": 3}
    assert "server output tokens: 64" in records[0][cm.ERROR_MSG]


def test_stream_error_event(monkeypatch, tmp_path):
    lines = _sse(
        {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"},
        }
    )
    _, records, _ = _run(monkeypatch, tmp_path, _FakeResponse(lines))

    assert records[0][cm.ERROR_CODE] == "overloaded_error"
    assert records[0][cm.ERROR_MSG] == "Overloaded"


def test_http_error(monkeypatch, tmp_path):
    response = _FakeResponse(status_code=401, text="bad key")
    _, records, _ = _run(monkeypatch, tmp_path, response)

    assert records[0][cm.ERROR_CODE] == "401"
    assert records[0][cm.ERROR_MSG] == "bad key"


def test_benchmark_does_not_import_ray():
    code = "import sys, llmperf.benchmark.__main__; print('ray' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        env=dict(os.environ),
        universal_newlines=True,
    ).stdout
    assert out.strip().splitlines()[-1] == "False"


@pytest.mark.parametrize("text", ["one two", ""])
def test_stream_without_message_stop_is_truncated(monkeypatch, tmp_path, text):
    # _stream 末尾 3 行是 message_stop 事件。
    response = _FakeResponse(_stream(text=text, output_tokens=15)[:-3])

    summary, records, _ = _run(monkeypatch, tmp_path, response)

    assert summary[cm.ERROR_CODE_FREQ] == {"truncated_stream": 3}
    assert summary[cm.NUM_COMPLETED_REQUESTS] == 0
