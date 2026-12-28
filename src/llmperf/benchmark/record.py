"""单请求记录的装配：litellm 与 HTTP 直连两条后端共用。

Token 计数规则来自 llmperf.token_accounting（与 Ray 路线同一份）。
"""

from typing import Any, Dict, Optional

from llmperf import common_metrics as cm
from llmperf.token_accounting import (
    ServerUsage,
    classify_response,
    resolve_token_counts,
    server_visible_tokens,
)


def build_record(
    *,
    num_input_tokens: int,
    ttft: float = 0.0,
    e2e: float = 0.0,
    generated_text: str = "",
    local_tokens: int = 0,
    usage: Optional[ServerUsage] = None,
    reasoning_delivered: bool = False,
    error_code: Optional[str] = None,
    error_msg: str = "",
    truncated: bool = False,
) -> Dict[str, Any]:
    """装配一条请求记录。

    错误判定见 ``token_accounting.classify_response``（``truncated_stream`` /
    ``empty_response``；已有错误码不覆盖）。
    """
    error_code, error_msg = classify_response(
        error_code, error_msg, generated_text, usage, truncated
    )
    counts = resolve_token_counts(
        None if usage is None else usage.output_tokens,
        server_visible_tokens(usage, reasoning_delivered),
        local_tokens,
    )
    return {
        cm.TTFT: ttft,
        cm.E2E_LAT: e2e,
        cm.NUM_INPUT_TOKENS: num_input_tokens,
        cm.NUM_OUTPUT_TOKENS: counts.output_tokens,
        cm.NUM_VISIBLE_TOKENS: counts.visible_tokens,
        cm.TOKEN_SOURCE: counts.source,
        cm.ERROR_CODE: error_code,
        cm.ERROR_MSG: error_msg,
    }
