import os
import time
from typing import Any, Dict

import ray
import requests

from llmperf.anthropic_protocol import (
    DEFAULT_MAX_TOKENS,
    extract_delta_text,
    extract_error,
    extract_usage,
    is_message_stop,
    is_thinking_delta,
    parse_data_line,
    request_headers,
    resolve_endpoint,
)
from llmperf.ray_llm_client import LLMClient
from llmperf.models import RequestConfig
from llmperf.ray_clients.metrics_assembly import assemble_metrics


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
        completed = False

        error_code = None

        start_time = time.monotonic()
        most_recent_received_token_time = time.monotonic()

        address, key = resolve_endpoint(os.environ)
        headers = request_headers(key, os.environ)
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
                    data = parse_data_line(chunk)
                    if data is None:
                        continue

                    error = extract_error(data)
                    if error is not None:
                        error_response_code, error_msg = error
                        raise RuntimeError(error_msg)

                    completed = completed or is_message_stop(data)
                    usage = extract_usage(data) or usage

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
                        if is_thinking_delta(data):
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
            truncated=not completed,
        )

        return metrics, generated_text, request_config
