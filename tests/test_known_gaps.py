"""Regressions: gateway address in results, litellm version, usage requests,
truncation coverage and opening-chunk usage."""

import json
import types
from importlib.metadata import version

import pytest

from llmperf import common_metrics as cm
from llmperf.benchmark import __main__ as cli
from llmperf.benchmark import http_client
from llmperf.litellm_compat import stream_was_truncated
from test_ray_client_metrics import _Response, _fake_post, _sse, run_client
from llmperf.ray_clients import openai_chat_completions_client


def _summary(monkeypatch, capsys, args):
    async def _fake_run_benchmark(config):
        return ([], 0.0)

    monkeypatch.setattr(cli, "run_benchmark", _fake_run_benchmark)
    cli.main(["--model", "m"] + args)
    return capsys.readouterr().out


def test_summary_does_not_contain_the_gateway_address(monkeypatch, capsys):
    out = _summary(monkeypatch, capsys, ["--api-base", "http://secret.example/v1"])
    assert "secret.example" not in out


def test_summary_reports_the_installed_litellm_version(monkeypatch, capsys):
    summary = json.loads(_summary(monkeypatch, capsys, []))
    assert summary["litellm_version"] == version("litellm")


def test_direct_mode_error_message_hides_the_gateway_host(monkeypatch):
    def _fail(url, **kwargs):
        raise OSError("could not connect to %s" % url)

    monkeypatch.setattr(http_client.requests, "post", _fail)
    record = http_client.single_request_sync(
        "m", "http://secret.example:8443/v1", "NO_SUCH_KEY", 1, 5.0, {}
    )
    assert record[cm.ERROR_CODE]
    assert "secret.example" not in record[cm.ERROR_MSG]


def _chunk(content=None, usage=None, finish=None):
    choice = {"delta": {"content": content} if content else {}}
    if finish:
        choice["finish_reason"] = finish
    data = {"choices": [choice]}
    if usage is not None:
        data["usage"] = {"completion_tokens": usage}
    return data


# (chunks, expected source): an opening usage is a placeholder; a usage on the
# chunk that also finishes the answer, or on a usage-only chunk, is final.
USAGE_CASES = [
    ([_chunk("one ", usage=1), _chunk("two", finish="stop")], "local_estimate"),
    ([_chunk("one two", usage=9, finish="stop")], "server"),
    (
        [
            _chunk("one "),
            _chunk("two"),
            {"choices": [], "usage": {"completion_tokens": 9}},
        ],
        "server",
    ),
]


@pytest.mark.parametrize("chunks,source", USAGE_CASES)
def test_direct_mode_ignores_opening_usage(monkeypatch, chunks, source):
    response = _Response(200, _sse(*chunks) + [b"data: [DONE]"])
    monkeypatch.setattr(http_client.requests, "post", lambda url, **kw: response)
    record = http_client.single_request_sync(
        "m", "http://fake/v1", "NO_SUCH_KEY", 1, 5.0, {}
    )
    assert record[cm.TOKEN_SOURCE] == source


@pytest.mark.parametrize("chunks,source", USAGE_CASES)
def test_ray_openai_client_ignores_opening_usage(monkeypatch, chunks, source):
    response = _Response(200, _sse(*chunks) + [b"data: [DONE]"])
    metrics, _ = run_client("openai", False, monkeypatch, post=lambda *a, **k: response)
    assert metrics[cm.TOKEN_SOURCE] == source


@pytest.mark.parametrize("provider", ["azure", "groq", "deepseek", "openrouter"])
def test_truncation_is_detected_for_more_providers(provider):
    response = types.SimpleNamespace(
        custom_llm_provider=provider, received_finish_reason=None
    )
    assert stream_was_truncated(response)


@pytest.mark.parametrize(
    "model,asked",
    [
        ("openai/x", True),
        ("azure/x", True),
        ("groq/x", True),
        ("deepseek/x", True),
        ("mistral/x", False),
        ("anthropic/claude-3-haiku-20240307", False),
    ],
)
def test_litellm_asks_for_usage_where_supported(monkeypatch, model, asked):
    import litellm

    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "completion", fake_completion)
    run_client(
        "litellm",
        False,
        monkeypatch,
        completion=fake_completion,
        model=model,
    )
    assert ("stream_options" in captured) is asked
