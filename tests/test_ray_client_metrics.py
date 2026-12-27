"""Characterization tests for the metrics every Ray client returns.

Each client's ``llm_request`` runs in-process (the undecorated class behind the
Ray actor) with fake transport and a fake clock, so no network or Ray runtime.
"""

import itertools
import json
import types

import pytest

from llmperf import common_metrics as cm
from llmperf.models import RequestConfig
from llmperf.ray_clients import (
    anthropic_messages_client,
    litellm_client,
    openai_chat_completions_client,
    sagemaker_client,
    vertexai_client,
)
from token_benchmark_ray import finalize_request_metrics, metrics_summary

CLIENTS = ["openai", "anthropic", "litellm", "sagemaker", "vertexai"]
EXPECTED_KEYS = {
    cm.ERROR_CODE,
    cm.ERROR_MSG,
    cm.INTER_TOKEN_LAT,
    cm.TTFT,
    cm.E2E_LAT,
    cm.REQ_OUTPUT_THROUGHPUT,
    cm.NUM_TOTAL_TOKENS,
    cm.NUM_OUTPUT_TOKENS,
    cm.NUM_INPUT_TOKENS,
}
PROMPT_LEN = 7


class _Tokenizer:
    def encode(self, text):
        return text.split()


class _Response:
    def __init__(self, status_code, lines=(), payload=None):
        self.status_code = status_code
        self.text = "boom"
        self._lines = lines
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError("HTTP %s" % self.status_code)

    def iter_lines(self, chunk_size=None):
        return iter(self._lines)

    def json(self):
        return self._payload


def _sse(*events):
    return [b"data: " + json.dumps(e).encode() for e in events]


def _fake_clock(monkeypatch, module):
    ticks = itertools.count(1)
    clock = types.SimpleNamespace(monotonic=lambda: float(next(ticks)))
    monkeypatch.setattr(module, "time", clock)


def _fake_post(monkeypatch, module, response):
    fake = types.SimpleNamespace(post=lambda *a, **k: response)
    monkeypatch.setattr(module, "requests", fake)


def run_client(
    name,
    fail,
    monkeypatch,
    texts=("one ", "two"),
    post=None,
    completion=None,
    invoke=None,
):
    """Drive one client's ``llm_request`` and return ``(metrics, text)``.

    ``post`` replaces ``requests.post`` for clients that use ``requests``,
    ``completion`` replaces ``litellm.completion`` and ``invoke`` replaces the
    SageMaker streaming call.
    """
    status = 500 if fail else 200
    if name == "openai":
        module, cls = openai_chat_completions_client, "OpenAIChatCompletionsClient"
        monkeypatch.setenv("OPENAI_API_BASE", "http://fake/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        lines = _sse(*[{"choices": [{"delta": {"content": t}}]} for t in texts])
        _fake_post(monkeypatch, module, _Response(status, lines))
    elif name == "anthropic":
        module, cls = anthropic_messages_client, "AnthropicMessagesClient"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        lines = _sse(
            *[
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": t},
                }
                for t in texts
            ]
        )
        _fake_post(monkeypatch, module, _Response(status, lines))
    elif name == "litellm":
        module, cls = litellm_client, "LiteLLMClient"
        import litellm

        def fake_completion(**kwargs):
            if fail:
                raise RuntimeError("boom")
            return [
                types.SimpleNamespace(
                    choices=[types.SimpleNamespace(delta={"content": t})]
                )
                for t in texts
            ]

        monkeypatch.setattr(litellm, "completion", completion or fake_completion)
        monkeypatch.setattr(
            litellm, "validate_environment", lambda model: {"missing_keys": []}
        )
    elif name == "sagemaker":
        module, cls = sagemaker_client, "SageMakerClient"
        for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION_NAME"):
            monkeypatch.setenv(var, "x")

        def fake_invoke(**kwargs):
            if fail:
                raise RuntimeError("boom")
            body = json.dumps([{"generation": {"content": "".join(texts)}}]).encode()
            return {"Body": [{"PayloadPart": {"Bytes": body + b"\n"}}]}

        runtime = types.SimpleNamespace(
            invoke_endpoint_with_response_stream=invoke or fake_invoke
        )
        monkeypatch.setattr(
            module, "boto3", types.SimpleNamespace(client=lambda *a, **k: runtime)
        )
    else:
        module, cls = vertexai_client, "VertexAIClient"
        for var in (
            "GCLOUD_PROJECT_ID",
            "GCLOUD_REGION",
            "VERTEXAI_ENDPOINT_ID",
            "GCLOUD_ACCESS_TOKEN",
        ):
            monkeypatch.setenv(var, "x")
        payload = {"predictions": ["Input: p\nOutput:\n" + "".join(texts)]}
        _fake_post(monkeypatch, module, _Response(status, payload=payload))

    if post is not None:
        monkeypatch.setattr(module, "requests", types.SimpleNamespace(post=post))
    _fake_clock(monkeypatch, module)
    actor_class = getattr(module, cls).__ray_metadata__.modified_class
    client = actor_class.__new__(actor_class)  # skip tokenizer download
    client.tokenizer = _Tokenizer()
    config = RequestConfig(
        model="m", prompt=("hi", PROMPT_LEN), sampling_params={}, llm_api=name
    )
    metrics, text, returned = client.llm_request(config)
    assert returned is config
    return metrics, text


@pytest.mark.parametrize("name", CLIENTS)
def test_success_metrics_shape(name, monkeypatch):
    metrics, text = run_client(name, False, monkeypatch)
    assert set(metrics) == EXPECTED_KEYS
    assert text.split() == ["one", "two"]
    assert not metrics[cm.ERROR_CODE]
    assert not metrics[cm.ERROR_MSG]
    assert metrics[cm.NUM_INPUT_TOKENS] == PROMPT_LEN
    assert metrics[cm.NUM_OUTPUT_TOKENS] == 2
    assert metrics[cm.NUM_TOTAL_TOKENS] == PROMPT_LEN + 2
    assert metrics[cm.REQ_OUTPUT_THROUGHPUT] == pytest.approx(2 / metrics[cm.E2E_LAT])


@pytest.mark.parametrize("name", CLIENTS)
def test_inter_token_latency_is_a_scalar(name, monkeypatch):
    """token_benchmark_ray divides this value in place, so a list crashes it."""
    metrics, _ = run_client(name, False, monkeypatch)
    assert isinstance(metrics[cm.INTER_TOKEN_LAT], (int, float))


@pytest.mark.parametrize("name", CLIENTS)
def test_failure_metrics_shape(name, monkeypatch):
    metrics, text = run_client(name, True, monkeypatch)
    assert set(metrics) == EXPECTED_KEYS
    assert text == ""
    assert metrics[cm.ERROR_CODE] is not None
    assert metrics[cm.REQ_OUTPUT_THROUGHPUT] == 0


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("name", CLIENTS)
def test_metrics_survive_benchmark_finalization(name, fail, monkeypatch):
    metrics, text = run_client(name, fail, monkeypatch)
    final = finalize_request_metrics(metrics, text, lambda t: len(t.split()))
    assert isinstance(final[cm.INTER_TOKEN_LAT], (int, float))


@pytest.mark.parametrize("name", CLIENTS)
def test_response_without_visible_text_is_empty_response(name, monkeypatch):
    metrics, text = run_client(name, False, monkeypatch, texts=())
    assert text == ""
    assert metrics[cm.ERROR_CODE] == "empty_response"
    assert metrics[cm.ERROR_MSG]


@pytest.mark.parametrize("name", CLIENTS)
def test_failed_request_keeps_its_error_code(name, monkeypatch):
    metrics, _ = run_client(name, True, monkeypatch)
    assert metrics[cm.ERROR_CODE] != "empty_response"


def test_vertexai_request_that_never_got_a_response_is_not_empty_response(
    monkeypatch,
):
    def post(*args, **kwargs):
        raise ConnectionError("connection refused")

    metrics, _ = run_client("vertexai", True, monkeypatch, post=post)

    assert metrics[cm.ERROR_CODE] == -1
    assert metrics[cm.ERROR_MSG] == "connection refused"


def test_openai_stream_error_with_null_code_is_not_empty_response(monkeypatch):
    lines = _sse({"error": {"message": "overloaded", "code": None}})

    metrics, _ = run_client(
        "openai", True, monkeypatch, post=lambda *a, **k: _Response(200, lines)
    )

    assert metrics[cm.ERROR_CODE] == -1
    assert metrics[cm.ERROR_MSG] == "overloaded"


def test_empty_response_counts_as_error_and_skips_latency_stats(monkeypatch):
    ok, _ = run_client("openai", False, monkeypatch)
    empty, _ = run_client("openai", False, monkeypatch, texts=())

    summary = metrics_summary([ok, empty], 0, 10)

    assert summary[cm.NUM_ERRORS] == 1
    assert summary[cm.ERROR_RATE] == 0.5
    assert "empty_response" in summary[cm.ERROR_CODE_FREQ]
    assert summary[cm.TTFT]["min"] == ok[cm.TTFT]


class _ProviderError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "error, code",
    [
        (_ProviderError("rate limited", 429), 429),
        (ConnectionError("connection refused"), -1),
    ],
)
def test_litellm_failure_records_message_and_status_code(error, code, monkeypatch):
    def completion(**kwargs):
        raise error

    metrics, _ = run_client("litellm", True, monkeypatch, completion=completion)

    assert metrics[cm.ERROR_MSG] == str(error)
    assert metrics[cm.ERROR_CODE] == code


@pytest.mark.parametrize(
    "parts, ttft",
    [
        # Fails before any line: there is no first token to time.
        ([], 0),
        # Fails after one line: fake clock ticks 1 (start), 2, 3 (first line).
        ([b"[\n"], 2.0),
    ],
)
def test_sagemaker_stream_failure_reports_relative_ttft(parts, ttft, monkeypatch):
    def body():
        for part in parts:
            yield {"PayloadPart": {"Bytes": part}}
        raise ConnectionError("stream reset")

    metrics, _ = run_client(
        "sagemaker", True, monkeypatch, invoke=lambda **kwargs: {"Body": body()}
    )

    assert metrics[cm.TTFT] == ttft
    assert metrics[cm.ERROR_MSG] == "stream reset"
