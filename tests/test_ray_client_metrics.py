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
    cm.NUM_VISIBLE_TOKENS,
    cm.TOKEN_SOURCE,
}
PROMPT_LEN = 7


class _Tokenizer:
    def encode(self, text, add_special_tokens=True):
        # Llama 分词器默认在开头加 BOS。
        bos = ["<s>"] if add_special_tokens else []
        return bos + text.split()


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
    sampling_params=None,
    completion=None,
    invoke=None,
    model="m",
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
        lines.append(b"data: [DONE]")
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
            ],
            {"type": "message_stop"},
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
        model=model,
        prompt=("hi", PROMPT_LEN),
        sampling_params=sampling_params or {},
        llm_api=name,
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


def run_openai(monkeypatch, events, sampling_params=None):
    """Run the OpenAI client over ``events``; also return the request body."""
    sent = {}

    def post(*args, **kwargs):
        sent.update(kwargs["json"])
        return _Response(200, _sse(*events) + [b"data: [DONE]"])

    metrics, text = run_client(
        "openai", False, monkeypatch, post=post, sampling_params=sampling_params
    )
    return metrics, text, sent


def _delta(**delta):
    return {"choices": [{"delta": delta}]}


@pytest.mark.parametrize(
    "sampling_params, expected",
    [
        (None, {"include_usage": True}),
        ({"stream_options": {"include_usage": False}}, {"include_usage": False}),
        (
            {"stream_options": {"include_obfuscation": False}},
            {"include_usage": True, "include_obfuscation": False},
        ),
    ],
)
def test_openai_requests_server_usage_by_default(
    sampling_params, expected, monkeypatch
):
    _, _, body = run_openai(monkeypatch, [_delta(content="a")], sampling_params)

    assert body["stream_options"] == expected


def test_openai_null_stream_options_omits_the_field(monkeypatch):
    _, _, body = run_openai(
        monkeypatch, [_delta(content="a")], {"stream_options": None}
    )

    assert "stream_options" not in body


def _usage(completion_tokens, reasoning_tokens=None):
    usage = {"prompt_tokens": 5, "completion_tokens": completion_tokens}
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return {"choices": [], "usage": usage}


def _finalize(metrics, text):
    """Finalize with a whitespace tokenizer as the local estimate."""
    return finalize_request_metrics(metrics, text, lambda t: len(t.split()))


def test_server_usage_replaces_the_local_estimate(monkeypatch):
    metrics, text, _ = run_openai(
        monkeypatch, [_delta(content="one two"), _usage(10, reasoning_tokens=0)]
    )

    final = _finalize(metrics, text)

    assert final[cm.TOKEN_SOURCE] == "server"
    assert final[cm.NUM_OUTPUT_TOKENS] == 10
    assert final[cm.NUM_TOTAL_TOKENS] == PROMPT_LEN + 10
    assert final[cm.REQ_OUTPUT_THROUGHPUT] == pytest.approx(10 / final[cm.E2E_LAT])
    assert final[cm.INTER_TOKEN_LAT] == pytest.approx(
        (final[cm.E2E_LAT] - final[cm.TTFT]) / 9
    )


def test_missing_server_usage_falls_back_to_local_estimate(monkeypatch):
    metrics, text, _ = run_openai(
        monkeypatch, [_delta(content="one two"), {"choices": [], "usage": None}]
    )

    final = _finalize(metrics, text)

    assert final[cm.TOKEN_SOURCE] == "local_estimate"
    assert final[cm.NUM_OUTPUT_TOKENS] == 2
    assert final[cm.NUM_VISIBLE_TOKENS] == 2


@pytest.mark.parametrize(
    "delta, usage, visible",
    [
        # hidden reasoning with details: subtract it
        ({"content": "a b c"}, _usage(100, reasoning_tokens=90), 10),
        # reasoning not delivered and no details: local estimate
        ({"content": "a b c"}, _usage(100), 3),
        # reasoning delivered in the stream: every output token is visible
        ({"reasoning_content": "a b c"}, _usage(100, reasoning_tokens=90), 100),
        ({"reasoning_content": "a b c"}, _usage(100), 100),
        # details that exceed the output count cannot be trusted
        ({"content": "a b c"}, _usage(10, reasoning_tokens=90), 3),
    ],
)
def test_itl_divides_by_visible_tokens(delta, usage, visible, monkeypatch):
    metrics, text, _ = run_openai(monkeypatch, [_delta(**delta), usage])

    final = _finalize(metrics, text)

    assert final[cm.NUM_OUTPUT_TOKENS] == usage["usage"]["completion_tokens"]
    assert final[cm.NUM_VISIBLE_TOKENS] == visible
    assert final[cm.INTER_TOKEN_LAT] == pytest.approx(
        (final[cm.E2E_LAT] - final[cm.TTFT]) / (visible - 1)
    )


def test_zero_server_output_with_visible_text_is_treated_as_missing(monkeypatch):
    metrics, text, _ = run_openai(monkeypatch, [_delta(content="a b"), _usage(0)])

    final = _finalize(metrics, text)

    assert final[cm.TOKEN_SOURCE] == "local_estimate"
    assert final[cm.NUM_OUTPUT_TOKENS] == 2


def test_empty_response_reports_server_output_tokens(monkeypatch):
    metrics, text, _ = run_openai(monkeypatch, [_usage(64, reasoning_tokens=64)])

    final = _finalize(metrics, text)

    assert final[cm.ERROR_CODE] == "empty_response"
    assert "server output tokens: 64" in final[cm.ERROR_MSG]
    assert final[cm.NUM_OUTPUT_TOKENS] == 64
    assert final[cm.INTER_TOKEN_LAT] == 0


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


def _anthropic_events(usage, thinking=None, text="one two"):
    """A /v1/messages stream; ``usage`` is the closing message_delta's, if any."""
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        }
    ]
    blocks = []
    if thinking is not None:
        blocks.append(("thinking", "thinking_delta", thinking))
    if text:
        blocks.append(("text", "text_delta", text))
    for index, (kind, delta_type, value) in enumerate(blocks):
        events += [
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": kind, kind: ""},
            },
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": delta_type, kind: value},
            },
            {"type": "content_block_stop", "index": index},
        ]
    if usage is not None:
        events += [
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": usage,
            },
            {"type": "message_stop"},
        ]
    return events


def _anthropic_usage(output_tokens, thinking_tokens=None):
    usage = {"output_tokens": output_tokens}
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    return usage


def run_anthropic(monkeypatch, events):
    metrics, text = run_client(
        "anthropic",
        False,
        monkeypatch,
        post=lambda *a, **k: _Response(200, _sse(*events)),
    )
    return _finalize(metrics, text)


@pytest.mark.parametrize(
    "thinking, usage, visible",
    [
        # hidden reasoning with details: subtract it
        (None, _anthropic_usage(100, thinking_tokens=90), 10),
        # an empty thinking delta delivered nothing
        ("", _anthropic_usage(100, thinking_tokens=90), 10),
        # reasoning not delivered and no details: local estimate
        (None, _anthropic_usage(100), 2),
        # delivered thinking is a summary: local estimate of the delivered text
        ("hm ", _anthropic_usage(100, thinking_tokens=90), 3),
        ("hm ", _anthropic_usage(100), 3),
    ],
)
def test_anthropic_uses_server_usage(thinking, usage, visible, monkeypatch):
    final = run_anthropic(monkeypatch, _anthropic_events(usage, thinking=thinking))

    assert final[cm.TOKEN_SOURCE] == "server"
    assert final[cm.NUM_OUTPUT_TOKENS] == 100
    assert final[cm.NUM_VISIBLE_TOKENS] == visible
    assert final[cm.REQ_OUTPUT_THROUGHPUT] == pytest.approx(100 / final[cm.E2E_LAT])
    assert final[cm.INTER_TOKEN_LAT] == pytest.approx(
        (final[cm.E2E_LAT] - final[cm.TTFT]) / (visible - 1)
    )


def test_anthropic_without_closing_usage_falls_back_to_local_estimate(monkeypatch):
    """message_start's output_tokens is only an opening placeholder."""
    final = run_anthropic(monkeypatch, _anthropic_events(None))

    assert final[cm.ERROR_CODE] == "truncated_stream"
    assert final[cm.TOKEN_SOURCE] == "local_estimate"
    assert final[cm.NUM_OUTPUT_TOKENS] == 2


def test_anthropic_empty_response_reports_server_output_tokens(monkeypatch):
    usage = _anthropic_usage(64, thinking_tokens=64)

    final = run_anthropic(monkeypatch, _anthropic_events(usage, text=""))

    assert final[cm.ERROR_CODE] == "empty_response"
    assert "server output tokens: 64" in final[cm.ERROR_MSG]


# The LiteLLM tests run the real library over a fake HTTP transport, because it
# fills in its own token estimate when the provider reports none.


def _litellm_over(monkeypatch, model, events, done=False):
    """Run the LiteLLM client with the provider answering ``events``.

    ``done`` appends the OpenAI end marker.
    """
    import httpx
    import litellm
    import openai
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    sent = {}
    sse = "".join(
        (
            "event: %s\ndata: %s\n\n" % (e["type"], json.dumps(e))
            if "type" in e
            else "data: %s\n\n" % json.dumps(e)
        )
        for e in events
    ) + ("data: [DONE]\n\n" if done else "")

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(
            200, text=sse, headers={"content-type": "text/event-stream"}
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    if model.startswith("openai/"):
        client = openai.OpenAI(
            api_key="k", base_url="http://fake/v1", http_client=http_client
        )
    else:
        client = HTTPHandler()
        client.client = http_client
    real_completion = litellm.completion

    def completion(**kwargs):
        kwargs["model"] = model
        return real_completion(client=client, api_key="k", **kwargs)

    metrics, text = run_client("litellm", False, monkeypatch, completion=completion)
    return _finalize(metrics, text), sent


def _chunk(**fields):
    return dict(id="x", object="chat.completion.chunk", created=1, model="m", **fields)


def _openai_stream(usage, **delta):
    events = [
        _chunk(choices=[{"index": 0, "delta": delta}]),
        _chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
    ]
    if usage is not None:
        events.append(_chunk(**usage))
    return events


@pytest.mark.parametrize(
    "delta, usage, visible",
    [
        ({"content": "a b c"}, _usage(100, reasoning_tokens=90), 10),
        ({"content": "a b c"}, _usage(100), 3),
        ({"reasoning_content": "a b c"}, _usage(100), 100),
    ],
)
def test_litellm_uses_server_usage(delta, usage, visible, monkeypatch):
    final, sent = _litellm_over(monkeypatch, "openai/m", _openai_stream(usage, **delta))

    assert sent["stream_options"] == {"include_usage": True}
    assert not final[cm.ERROR_CODE]
    assert final[cm.TOKEN_SOURCE] == "server"
    assert final[cm.NUM_OUTPUT_TOKENS] == 100
    assert final[cm.NUM_VISIBLE_TOKENS] == visible


def test_litellm_own_estimate_is_not_server_usage(monkeypatch):
    final, _ = _litellm_over(
        monkeypatch, "openai/m", _openai_stream(None, content="a b c d e f g")
    )

    assert final[cm.TOKEN_SOURCE] == "local_estimate"
    assert final[cm.NUM_OUTPUT_TOKENS] == 7


@pytest.mark.parametrize(
    "usage, source, output_tokens, error",
    [
        (_anthropic_usage(100), "server", 100, None),
        # cut off before message_delta: only the opening placeholder arrived
        (None, "local_estimate", 2, "truncated_stream"),
    ],
)
def test_litellm_anthropic_usage(usage, source, output_tokens, error, monkeypatch):
    final, _ = _litellm_over(
        monkeypatch, "anthropic/claude-sonnet-4-5", _anthropic_events(usage)
    )

    assert final[cm.ERROR_CODE] == error
    assert final[cm.TOKEN_SOURCE] == source
    assert final[cm.NUM_OUTPUT_TOKENS] == output_tokens


def test_litellm_empty_response_reports_server_output_tokens(monkeypatch):
    usage = _usage(64, reasoning_tokens=64)

    final, _ = _litellm_over(monkeypatch, "openai/m", _openai_stream(usage))

    assert final[cm.ERROR_CODE] == "empty_response"
    assert "server output tokens: 64" in final[cm.ERROR_MSG]


@pytest.mark.parametrize("name", ["sagemaker", "vertexai"])
@pytest.mark.parametrize("texts, expected", [(("one ", "two"), 2), (("",), 0)])
def test_local_count_excludes_special_tokens(name, texts, expected, monkeypatch):
    metrics, _ = run_client(name, False, monkeypatch, texts=texts)

    assert metrics[cm.NUM_OUTPUT_TOKENS] == expected


# Streams cut off before their end marker.

_OPENAI_TEXT = {"choices": [{"delta": {"content": "one two"}}]}
_DONE = b"data: [DONE]"


def _run_lines(name, monkeypatch, lines):
    metrics, text = run_client(
        name, False, monkeypatch, post=lambda *a, **k: _Response(200, lines)
    )
    return _finalize(metrics, text)


@pytest.mark.parametrize(
    "name, lines",
    [
        ("openai", _sse(_OPENAI_TEXT)),
        ("openai", []),
        ("anthropic", _sse(*_anthropic_events({"output_tokens": 2})[:-1])),
        ("anthropic", []),
    ],
)
def test_stream_without_end_marker_is_truncated(name, lines, monkeypatch):
    final = _run_lines(name, monkeypatch, lines)

    assert final[cm.ERROR_CODE] == "truncated_stream"
    assert final[cm.ERROR_MSG]
    assert metrics_summary([final], 0, 10)[cm.NUM_COMPLETED_REQUESTS] == 0


@pytest.mark.parametrize(
    "name, lines",
    [
        ("openai", _sse(_OPENAI_TEXT) + [_DONE]),
        ("anthropic", _sse(*_anthropic_events({"output_tokens": 2}))),
    ],
)
def test_stream_with_end_marker_succeeds(name, lines, monkeypatch):
    assert not _run_lines(name, monkeypatch, lines)[cm.ERROR_CODE]


def test_openai_in_stream_error_without_done_keeps_its_code(monkeypatch):
    lines = _sse({"error": {"message": "overloaded", "code": 529}})

    assert _run_lines("openai", monkeypatch, lines)[cm.ERROR_CODE] == 529


@pytest.mark.parametrize("content", ["one two", ""])
def test_litellm_openai_stream_without_finish_reason_is_truncated(content, monkeypatch):
    # litellm makes up finish_reason="stop" for such a stream.
    events = [_chunk(choices=[{"index": 0, "delta": {"content": content}}])]

    final, _ = _litellm_over(monkeypatch, "openai/m", events, done=True)

    assert final[cm.ERROR_CODE] == "truncated_stream"


def test_litellm_sends_no_empty_system_message(monkeypatch):
    # Some gateways answer 400 to an empty system text block.
    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return []

    run_client("litellm", False, monkeypatch, completion=fake_completion)
    assert captured["messages"] == [{"role": "user", "content": "hi"}]
