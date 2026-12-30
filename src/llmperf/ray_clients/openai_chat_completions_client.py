import json
import os
import time
from typing import Any, Dict

import ray
import requests

from llmperf.ray_llm_client import LLMClient
from llmperf.models import RequestConfig
from llmperf.ray_clients.metrics_assembly import assemble_metrics
from llmperf.token_accounting import (
    is_opening_usage_chunk,
    parse_openai_usage,
    with_include_usage,
)


@ray.remote
class OpenAIChatCompletionsClient(LLMClient):
    """Client for OpenAI Chat Completions API."""

    def llm_request(self, request_config: RequestConfig) -> Dict[str, Any]:
        prompt = request_config.prompt
        prompt, prompt_len = prompt

        message = [
            #   {"role": "system", "content": ""},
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
        with_include_usage(body)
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
        address = os.environ.get("OPENAI_API_BASE")
        if not address:
            raise ValueError("the environment variable OPENAI_API_BASE must be set.")
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("the environment variable OPENAI_API_KEY must be set.")
        headers = {"Authorization": f"Bearer {key}"}
        if not address:
            raise ValueError("No host provided.")
        if not address.endswith("/"):
            address = address + "/"
        address += "chat/completions"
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

                    if not chunk:
                        continue
                    stem = "data: "
                    chunk = chunk[len(stem) :]
                    if chunk == b"[DONE]":
                        completed = True
                        continue
                    tokens_received += 1
                    data = json.loads(chunk)

                    if "error" in data:
                        error_msg = data["error"]["message"]
                        error_response_code = data["error"]["code"]
                        raise RuntimeError(data["error"]["message"])
                    # The usage chunk has empty choices, so read it first.
                    if tokens_received > 1 or not is_opening_usage_chunk(data):
                        usage = parse_openai_usage(data.get("usage")) or usage
                    # Check if 'choices' exists
                    if "choices" not in data:
                        continue
                    # Check if choices array is not empty
                    if not data["choices"] or len(data["choices"]) == 0:
                        continue
                    choice = data["choices"][0]
                    if "delta" not in choice:
                        continue
                    delta = data["choices"][0]["delta"]
                    if delta.get("content", None) or delta.get(
                        "reasoning_content", None
                    ):  # 补充推理 reasoning_content
                        if ttft == 0:
                            ttft = time.monotonic() - start_time
                            time_to_next_token.append(ttft)
                        else:
                            time_to_next_token.append(
                                time.monotonic() - most_recent_received_token_time
                            )
                        if delta.get("reasoning_content", None):
                            reasoning_delivered = True
                            generated_text += delta["reasoning_content"]
                        else:
                            generated_text += delta["content"]
                        # 更新"上一个 token 到达时刻"，否则逐字延迟(ITL)会退化为
                        # 累计值（与 anthropic/litellm 客户端对齐）。
                        most_recent_received_token_time = time.monotonic()

            total_request_time = time.monotonic() - start_time

        except Exception as e:
            # 流内错误可能带 "code": null；留 None 会被判成 empty_response。
            error_code = -1 if error_response_code is None else error_response_code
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
