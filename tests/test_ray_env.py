from pathlib import Path

import pytest

from llmperf.common import SUPPORTED_APIS
from llmperf.ray_env import _API_PREFIXES, ray_env_vars, ray_init_kwargs

REPO_ROOT = Path(__file__).resolve().parent.parent

ENV = {
    "OPENAI_API_KEY": "k-openai",
    "OPENAI_API_BASE": "https://gw/v1",
    "ANTHROPIC_API_KEY": "k-anthropic",
    "AWS_ACCESS_KEY_ID": "k-aws",
    "GCLOUD_ACCESS_TOKEN": "k-gcloud",
    "GITHUB_TOKEN": "unrelated",
    "https_proxy": "http://proxy",
    "PATH": "/usr/bin",
}


def test_every_supported_api_has_a_rule():
    assert set(_API_PREFIXES) == set(SUPPORTED_APIS)


@pytest.mark.parametrize(
    "llm_api,expected",
    [
        ("openai", {"OPENAI_API_KEY", "OPENAI_API_BASE"}),
        ("anthropic", {"OPENAI_API_KEY", "OPENAI_API_BASE", "ANTHROPIC_API_KEY"}),
        ("sagemaker", {"AWS_ACCESS_KEY_ID"}),
        ("vertexai", {"GCLOUD_ACCESS_TOKEN"}),
    ],
)
def test_only_the_selected_client_variables_are_passed(llm_api, expected):
    assert set(ray_env_vars(llm_api, ENV)) == expected | {"https_proxy"}


def test_litellm_passes_provider_variables_but_not_unrelated_ones():
    passed = ray_env_vars("litellm", ENV)
    assert {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_ACCESS_KEY_ID"} <= set(passed)
    assert "GITHUB_TOKEN" not in passed
    assert "PATH" not in passed


def test_extra_variables_can_be_requested_by_name():
    env = dict(ENV, LLMPERF_RAY_ENV="GITHUB_TOKEN, MISSING")
    passed = ray_env_vars("openai", env)
    assert passed["GITHUB_TOKEN"] == "unrelated"
    assert "MISSING" not in passed


@pytest.mark.parametrize("script", ["token_benchmark_ray.py", "llm_correctness.py"])
def test_scripts_do_not_pass_the_whole_environment(script):
    src = (REPO_ROOT / script).read_text()
    assert "dict(os.environ)" not in src
    assert "ray.init(**ray_init_kwargs(llm_api, os.environ))" in src


@pytest.mark.parametrize("env", [{}, {"RAY_ADDRESS": "local"}])
def test_own_local_cluster_gets_no_runtime_env(env):
    # Ray logs runtime_env, and a cluster started here inherits the shell anyway.
    kwargs = ray_init_kwargs("openai", dict(ENV, **env), running_address=None)
    assert kwargs == {"address": "local"}


@pytest.mark.parametrize(
    "env,running",
    [({"RAY_ADDRESS": "10.0.0.1:6379"}, None), ({}, "127.0.0.1:6379")],
)
def test_existing_cluster_still_receives_the_client_variables(env, running):
    env = dict(ENV, **env)
    kwargs = ray_init_kwargs("openai", env, running_address=running)
    assert kwargs == {"runtime_env": {"env_vars": ray_env_vars("openai", env)}}
