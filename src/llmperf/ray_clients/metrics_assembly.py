from typing import Any, Dict, List, Optional, Union

from llmperf import common_metrics
from llmperf.token_accounting import (
    ServerUsage,
    TOKEN_SOURCE_LOCAL,
    TOKEN_SOURCE_SERVER,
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
) -> Dict[str, Any]:
    """Build the metrics dict that every Ray client returns for one request.

    All arguments are keyword-only and, apart from the two below, required, so a
    client cannot silently leave one out. Inter-token latency is stored as the
    sum of the gaps, a placeholder that ``finalize_request_metrics`` replaces
    with the final value.

    Clients that read server usage pass ``usage`` and ``reasoning_delivered``.
    Without ``usage`` the output token count is a placeholder (``tokens_received``)
    that ``finalize_request_metrics`` replaces with the local estimate.

    A request with no error code and no visible text is an ``empty_response``
    error, so it stays out of the latency quantiles. An existing error code
    is never overwritten.
    """
    if error_code is None and not generated_text:
        error_code = "empty_response"
        error_msg = error_msg or "response contained no visible text"
        if usage is not None:
            error_msg += " (server output tokens: %d)" % usage.output_tokens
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
