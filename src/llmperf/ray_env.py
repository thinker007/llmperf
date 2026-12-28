"""Choose which environment variables are passed to Ray's ``runtime_env``.

Ray keeps ``runtime_env`` with the job, so passing all of ``os.environ`` would
copy unrelated secrets into it. Only what the selected client needs is passed.
"""

from typing import Dict, Mapping

# Comma separated names of extra variables to pass through.
EXTRA_ENV = "LLMPERF_RAY_ENV"

_NETWORK_NAMES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)

# LiteLLM can route to any of these providers, chosen by the model name.
_LITELLM_PREFIXES = (
    "LITELLM_",
    "OPENAI_",
    "ANTHROPIC_",
    "AZURE_",
    "AWS_",
    "VERTEXAI_",
    "VERTEX_",
    "GOOGLE_",
    "GEMINI_",
    "TOGETHERAI_",
    "TOGETHER_",
    "HUGGINGFACE_",
    "ANYSCALE_",
    "COHERE_",
    "MISTRAL_",
    "GROQ_",
    "REPLICATE_",
    "DEEPSEEK_",
    "DEEPINFRA_",
    "OPENROUTER_",
    "FIREWORKS_",
    "PERPLEXITYAI_",
    "OLLAMA_",
)

_API_PREFIXES = {
    "openai": ("OPENAI_",),
    # The Messages client falls back to the OPENAI_* gateway variables.
    "anthropic": ("ANTHROPIC_", "OPENAI_"),
    "sagemaker": ("AWS_",),
    "vertexai": ("GCLOUD_", "VERTEXAI_"),
    "litellm": _LITELLM_PREFIXES,
}


def ray_env_vars(llm_api: str, env: Mapping[str, str]) -> Dict[str, str]:
    """Return the subset of ``env`` that the ``llm_api`` client needs."""
    prefixes = _API_PREFIXES.get(llm_api, ())
    names = set(_NETWORK_NAMES)
    names.update(n.strip() for n in env.get(EXTRA_ENV, "").split(",") if n.strip())
    return {
        key: value
        for key, value in env.items()
        if key.startswith(prefixes) or key in names or key.upper() in _NETWORK_NAMES
    }
