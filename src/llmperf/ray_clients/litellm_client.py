import time
from typing import Any, Dict, List, Optional
import ray

from llmperf.ray_llm_client import LLMClient
from llmperf.models import RequestConfig
from llmperf.ray_clients.metrics_assembly import assemble_metrics
from llmperf.token_accounting import (
    ServerUsage,
    parse_openai_usage,
    with_include_usage,
)


def server_usage_from_chunks(chunks: List[Any]) -> Optional[ServerUsage]:
    """Server usage among the chunks a LiteLLM stream kept, or None.

    Read the stream wrapper's ``chunks``, not the usage chunk it emits at the
    end: that one holds LiteLLM's own token estimate when the provider reported
    nothing. The first chunk is skipped because a usage there is only an opening
    count (Anthropic's ``message_start``).
    """
    for chunk in reversed(chunks[1:]):
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            return parse_openai_usage(
                usage if isinstance(usage, dict) else usage.model_dump()
            )
    return None


@ray.remote
class LiteLLMClient(LLMClient):
    """Client for LiteLLM Completions API."""

    def llm_request(self, request_config: RequestConfig) -> Dict[str, Any]:
        # litellm package isn't serializable, so we import it within the function
        # to maintain compatibility with ray.
        from litellm import completion, validate_environment

        prompt = request_config.prompt
        prompt, prompt_len = prompt

        message = [
            {"role": "system", "content": ""},
            {"role": "user", "content": prompt},
        ]
        assert (
            request_config.llm_api is not None
        ), "the request config's llm_api must be set."
        if request_config.llm_api == "litellm":
            model = request_config.model
        else:
            model = request_config.llm_api + "/" + request_config.model
        validation_result = validate_environment(model)
        if validation_result["missing_keys"]:
            raise ValueError(
                f"The following environment vars weren't found but were necessary for "
                f"the model {request_config.model}: {validation_result['missing_keys']}"
            )
        body = {
            "model": model,
            "messages": message,
            "stream": True,
        }
        sampling_params = request_config.sampling_params
        body.update(sampling_params or {})
        # Only OpenAI-compatible endpoints need to be asked for usage.
        if model.startswith("openai/"):
            with_include_usage(body)

        time_to_next_token = []
        tokens_received = 0
        ttft = 0
        generated_text = ""
        error_msg = ""
        total_request_time = 0
        response = None
        reasoning_delivered = False

        error_code = None

        try:
            start_time = time.monotonic()
            most_recent_received_token_time = time.monotonic()

            response = completion(**body)
            ttft = 0
            for tok in response:
                if tok.choices[0].delta:
                    delta = tok.choices[0].delta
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
                        most_recent_received_token_time = time.monotonic()
                        tokens_received += 1

            total_request_time = time.monotonic() - start_time

        except Exception as e:
            error_msg = str(e)
            # -1: the exception has no HTTP status. None would be classed
            # as empty_response by assemble_metrics.
            status_code = getattr(e, "status_code", None)
            error_code = -1 if status_code is None else status_code

            print(f"Warning Or Error: {e}")
            print(error_code)

        metrics = assemble_metrics(
            time_to_next_token=time_to_next_token,
            ttft=ttft,
            total_request_time=total_request_time,
            tokens_received=tokens_received,
            prompt_len=prompt_len,
            error_code=error_code,
            error_msg=error_msg,
            generated_text=generated_text,
            usage=server_usage_from_chunks(getattr(response, "chunks", [])),
            reasoning_delivered=reasoning_delivered,
        )

        return metrics, generated_text, request_config
