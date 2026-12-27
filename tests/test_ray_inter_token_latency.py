"""Ray route inter-token latency: ``(E2E - TTFT) / (visible tokens - 1)``."""

import pytest

from llmperf import common_metrics as cm
from test_ray_client_metrics import run_client
from token_benchmark_ray import finalize_request_metrics


def _count_words(text):
    return len(text.split())


def _finalize(ttft, e2e, text, gap_sum):
    metrics = {
        cm.ERROR_CODE: None,
        cm.TTFT: ttft,
        cm.E2E_LAT: e2e,
        cm.INTER_TOKEN_LAT: gap_sum,
        cm.NUM_INPUT_TOKENS: 7,
    }
    return finalize_request_metrics(metrics, text, _count_words)[cm.INTER_TOKEN_LAT]


def test_first_token_latency_is_not_part_of_inter_token_latency():
    assert _finalize(ttft=2.0, e2e=5.0, text="a b c d", gap_sum=5.0) == 1.0


@pytest.mark.parametrize("text", ["", "a"])
def test_at_most_one_visible_token_gives_zero(text):
    assert _finalize(ttft=2.0, e2e=5.0, text=text, gap_sum=5.0) == 0


def test_request_cut_off_before_completion_is_not_negative():
    """A failed request keeps E2E=0 although TTFT and partial text exist."""
    assert _finalize(ttft=2.0, e2e=0, text="a b c", gap_sum=2.0) == 0


def test_non_streaming_response_keeps_the_mean_over_output_tokens():
    """VertexAI reports TTFT=-1 because it cannot measure it."""
    assert _finalize(ttft=-1, e2e=6.0, text="a b c", gap_sum=6.0) == 2.0


def test_non_streaming_response_without_tokens_gives_zero():
    assert _finalize(ttft=-1, e2e=6.0, text="", gap_sum=6.0) == 0


@pytest.mark.parametrize("name", ["openai", "anthropic", "litellm", "sagemaker"])
def test_streaming_clients_use_the_unified_formula(name, monkeypatch):
    metrics, text = run_client(name, False, monkeypatch)
    expected = metrics[cm.E2E_LAT] - metrics[cm.TTFT]  # two visible tokens
    final = finalize_request_metrics(metrics, text, _count_words)
    assert expected > 0
    assert final[cm.INTER_TOKEN_LAT] == pytest.approx(expected)


def test_vertexai_inter_token_latency_is_unchanged(monkeypatch):
    metrics, text = run_client("vertexai", False, monkeypatch)
    e2e = metrics[cm.E2E_LAT]
    final = finalize_request_metrics(metrics, text, _count_words)
    assert final[cm.INTER_TOKEN_LAT] == pytest.approx(e2e / 2)
