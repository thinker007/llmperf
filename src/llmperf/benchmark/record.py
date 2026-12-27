"""单请求记录的装配：litellm 与 HTTP 直连两条后端共用。

Token 计数规则来自 llmperf.token_accounting（与 Ray 路线同一份）。
"""

from typing import Any, Dict, Optional

from llmperf import common_metrics as cm
from llmperf.token_accounting import (
    ServerUsage,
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
) -> Dict[str, Any]:
    """装配一条请求记录。

    无错误码且没有可见文本的请求记为 ``empty_response``；已有错误码不覆盖。
    """
    if error_code is None and not generated_text:
        error_code = "empty_response"
        error_msg = error_msg or "response contained no visible text"
        if usage is not None:
            error_msg += " (server output tokens: %d)" % usage.output_tokens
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
