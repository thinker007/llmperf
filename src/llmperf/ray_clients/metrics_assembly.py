"""The two halves of a Ray request's metrics: assembly and finalization.

Clients call ``assemble_metrics``; the entry scripts call
``finalize_request_metrics`` on what comes back.
"""

from typing import Any, Callable, Dict, List, Optional, Union

from llmperf import common_metrics
from llmperf.token_accounting import (
    ServerUsage,
    TOKEN_SOURCE_LOCAL,
    TOKEN_SOURCE_SERVER,
    classify_response,
    inter_token_latency,
    resolve_token_counts,
    server_visible_tokens,
)


def assemble_metrics(
    *,
    time_to_next_token: List[float],
    ttft: float,
    total_request_time: float,
    tokens_received: int,
    prompt_len: int,
    error_code: Optional[Union[int, str]],
    error_msg: str,
    generated_text: str,
    usage: Optional[ServerUsage] = None,
    reasoning_delivered: bool = False,
    truncated: bool = False,
) -> Dict[str, Any]:
    """Build the metrics dict that every Ray client returns for one request.

    All arguments are keyword-only and, apart from the three below, required, so a
    client cannot silently leave one out. Inter-token latency is stored as the
    sum of the gaps, a placeholder that ``finalize_request_metrics`` replaces
    with the final value.

    Clients that read server usage pass ``usage`` and ``reasoning_delivered``.
    Without ``usage`` the output token count is a placeholder (``tokens_received``)
    that ``finalize_request_metrics`` replaces with the local estimate.

    Clients that can tell that a stream was cut off pass ``truncated``. The error
    rules are ``token_accounting.classify_response``.
    """
    error_code, error_msg = classify_response(
        error_code, error_msg, generated_text, usage, truncated
    )
    output_tokens = tokens_received if usage is None else usage.output_tokens
    return {
        common_metrics.ERROR_CODE: error_code,
        common_metrics.ERROR_MSG: error_msg,
        common_metrics.INTER_TOKEN_LAT: sum(time_to_next_token),
        common_metrics.TTFT: ttft,
        common_metrics.E2E_LAT: total_request_time,
        common_metrics.REQ_OUTPUT_THROUGHPUT: (
            output_tokens / total_request_time if total_request_time else 0
        ),
        common_metrics.NUM_TOTAL_TOKENS: output_tokens + prompt_len,
        common_metrics.NUM_OUTPUT_TOKENS: output_tokens,
        common_metrics.NUM_VISIBLE_TOKENS: server_visible_tokens(
            usage, reasoning_delivered
        ),
        common_metrics.TOKEN_SOURCE: (
            TOKEN_SOURCE_LOCAL if usage is None else TOKEN_SOURCE_SERVER
        ),
        common_metrics.NUM_INPUT_TOKENS: prompt_len,
    }


def finalize_request_metrics(
    request_metrics: Dict[str, Any],
    gen_text: str,
    get_token_length: Callable[[str], int],
) -> Dict[str, Any]:
    """Settle the output-token-dependent fields of a single request's metrics.

    ``token_benchmark_ray.py`` and ``llm_correctness.py`` turn a client-reported
    ``request_metrics`` dict plus the raw generated text into the same final
    shape (output and visible tokens, their source, inter-token latency, total
    tokens, throughput). Updates ``request_metrics`` in place and returns it.

    Output tokens come from server usage when the client reported it, otherwise
    from the local estimate (see ``llmperf.token_accounting``). Inter-token
    latency divides by visible tokens. A non-streaming client reports a negative
    TTFT because it cannot measure it; its latency stays the mean over all
    tokens.
    """
    server_output = None
    if request_metrics.get(common_metrics.TOKEN_SOURCE) == TOKEN_SOURCE_SERVER:
        server_output = request_metrics[common_metrics.NUM_OUTPUT_TOKENS]
    counts = resolve_token_counts(
        server_output,
        request_metrics.get(common_metrics.NUM_VISIBLE_TOKENS),
        get_token_length(gen_text),
    )
    ttft = request_metrics[common_metrics.TTFT]
    e2e_lat = request_metrics[common_metrics.E2E_LAT]
    if ttft < 0 and counts.output_tokens:
        request_metrics[common_metrics.INTER_TOKEN_LAT] /= counts.output_tokens
    elif ttft >= 0:
        request_metrics[common_metrics.INTER_TOKEN_LAT] = inter_token_latency(
            e2e_lat, ttft, counts.visible_tokens
        )
    else:
        request_metrics[common_metrics.INTER_TOKEN_LAT] = 0
    request_metrics[common_metrics.TOKEN_SOURCE] = counts.source
    request_metrics[common_metrics.NUM_VISIBLE_TOKENS] = counts.visible_tokens
    request_metrics[common_metrics.NUM_OUTPUT_TOKENS] = counts.output_tokens
    request_metrics[common_metrics.NUM_TOTAL_TOKENS] = (
        request_metrics[common_metrics.NUM_INPUT_TOKENS] + counts.output_tokens
    )
    request_metrics[common_metrics.REQ_OUTPUT_THROUGHPUT] = (
        counts.output_tokens / e2e_lat if e2e_lat else 0
    )
    return request_metrics
