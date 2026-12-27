import json
import os
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import ray
import requests

from llmperf.ray_llm_client import LLMClient
from llmperf.models import RequestConfig
from llmperf.ray_clients.metrics_assembly import assemble_metrics
from llmperf.token_accounting import parse_anthropic_usage

# Anthropic requires max_tokens; fall back to this when the caller omits it.
DEFAULT_MAX_TOKENS = 512
DEFAULT_API_BASE = "https://api.anthropic.com"


def resolve_endpoint(env: Mapping[str, str]) -> Tuple[str, str]:
    """Return ``(messages_url, api_key)`` from the environment.

    ``ANTHROPIC_API_BASE``/``ANTHROPIC_API_KEY`` win. Without them, fall back
    to ``OPENAI_API_BASE``/``OPENAI_API_KEY`` so a gateway that speaks both
    protocols needs no extra variables; a trailing ``/v1`` on that base is
    dropped to avoid ``/v1/v1/messages``.
    """
    if env.get("ANTHROPIC_API_KEY"):
        base = env.get("ANTHROPIC_API_BASE") or DEFAULT_API_BASE
        key = env["ANTHROPIC_API_KEY"]
    elif env.get("OPENAI_API_KEY") and env.get("OPENAI_API_BASE"):
        base = env["OPENAI_API_BASE"]
        key = env["OPENAI_API_KEY"]
    else:
        raise ValueError(
            "set ANTHROPIC_API_KEY (and optionally ANTHROPIC_API_BASE), "
            "or OPENAI_API_BASE + OPENAI_API_KEY for a gateway that serves /v1/messages."
        )
    base = base.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base + "/v1/messages", key


def parse_data_line(chunk: bytes) -> Optional[Dict[str, Any]]:
    """Extract the JSON payload from an Anthropic SSE line.

    The Messages API interleaves ``event:`` lines, ``data:`` lines, ``: ping``
    heartbeats and blank separators. Only ``data:`` lines carry JSON we care
    about; everything else returns ``None``.
    """
    if not chunk:
        return None
    stem = b"data: "
    if not chunk.startswith(stem):
        return None
    payload = chunk[len(stem) :]
    return json.loads(payload)


def extract_delta_text(data: Dict[str, Any]) -> Optional[str]:
    """Return the incremental text from a ``content_block_delta`` event.

    Handles both regular ``text_delta`` blocks and ``thinking_delta`` blocks
    (reasoning models), mirroring the reasoning_content handling in the OpenAI
    client so the first thinking token counts toward TTFT. Control frames
    (message_start/stop, content_block_start/stop, message_delta) return None.
    """
    if data.get("type") != "content_block_delta":
        return None
    delta = data.get("delta", {})
    if delta.get("type") == "text_delta":
        return delta.get("text")
    if delta.get("type") == "thinking_delta":
        return delta.get("thinking")
    return None


@ray.remote
class AnthropicMessagesClient(LLMClient):
    """Client for the Anthropic Messages API (POST /v1/messages)."""

    def llm_request(self, request_config: RequestConfig) -> Dict[str, Any]:
        prompt = request_config.prompt
        prompt, prompt_len = prompt

        message = [
            {"role": "user", "content": prompt},
        ]
        model = request_config.model
        body = {
            "model": model,
            "messages": message,
            "stream": True,
        }
        sampling_params = request_config.sampling_params
        body.update(sampling_params or {})
        # max_tokens is required by the Messages API; ensure it is present.
        body.setdefault("max_tokens", DEFAULT_MAX_TOKENS)

        time_to_next_token = []
        tokens_received = 0
        ttft = 0
        error_response_code = -1
        generated_text = ""
        error_msg = ""
        total_request_time = 0
        usage = None
        reasoning_delivered = False

        error_code = None

        start_time = time.monotonic()
        most_recent_received_token_time = time.monotonic()

        address, key = resolve_endpoint(os.environ)
        version = os.environ.get("ANTHROPIC_VERSION", "2023-06-01")
        headers = {
            "x-api-key": key,
            "anthropic-version": version,
            "content-type": "application/json",
        }
        try:
            with requests.post(
                address,
                json=body,
                stream=True,
                timeout=180,
                headers=headers,
            ) as response:
                if response.status_code != 200:
                    error_msg = response.text
                    error_response_code = response.status_code
                    response.raise_for_status()
                for chunk in response.iter_lines(chunk_size=None):
                    chunk = chunk.strip()
                    data = parse_data_line(chunk)
                    if data is None:
                        continue

                    if data.get("type") == "error":
                        error = data.get("error", {})
                        error_msg = error.get("message", "")
                        error_response_code = error.get("type", "")
                        raise RuntimeError(error_msg)

                    if data.get("type") == "message_delta":
                        usage = parse_anthropic_usage(data.get("usage")) or usage

                    delta_text = extract_delta_text(data)
                    if delta_text:
                        if ttft == 0:
                            ttft = time.monotonic() - start_time
                            time_to_next_token.append(ttft)
                        else:
                            time_to_next_token.append(
                                time.monotonic() - most_recent_received_token_time
                            )
                        most_recent_received_token_time = time.monotonic()
                        tokens_received += 1
                        generated_text += delta_text
                        if data["delta"]["type"] == "thinking_delta":
                            reasoning_delivered = True

            total_request_time = time.monotonic() - start_time

        except Exception as e:
            error_code = error_response_code
            tokens_received = 1
            print("-------------body-------------")
            print(body)
            print("-------------body-------------")
            print(f"Warning Or Error: {e}")
            print(error_response_code)
            print(error_msg)

        metrics = assemble_metrics(
            time_to_next_token=time_to_next_token,
            ttft=ttft,
            total_request_time=total_request_time,
            tokens_received=tokens_received,
            prompt_len=prompt_len,
            error_code=error_code,
            error_msg=error_msg,
            generated_text=generated_text,
            usage=usage,
            reasoning_delivered=reasoning_delivered,
        )

        return metrics, generated_text, request_config
