"""A deployment's inference section names the runtime that forwards to a provider."""

from reef.config.parsing import service_config_from_mapping
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.startup_recipes import deployment_objects
from reef.inference.http import InferenceProxyRuntime


def deployment_settings(tmp_path, inference):
    """The settings of a deployment whose ``inference`` section is ``inference``."""
    config, _ = resolve_deployment_config({"inference": inference}, None, tmp_path / "serve.yaml")
    return service_config_from_mapping(config)


def test_the_deployment_runtime_resolves_a_provider_by_its_section(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-minimax-key")
    # A local proxy: the deployment's own endpoint. It names no model: each scenario names its own.
    local = deployment_settings(
        tmp_path, {"runtime": {"type": "inference_proxy", "base_url": "http://127.0.0.1:30000", "timeout_s": 300}}
    )
    local_runtime = deployment_objects(local, {}, runs_training=False).runtime
    assert isinstance(local_runtime, InferenceProxyRuntime)
    assert (local_runtime.base_url, local_runtime.model_path) == ("http://127.0.0.1:30000", "")

    # A hosted provider reads its key from the variable that api_key_env names.
    hosted = deployment_settings(
        tmp_path,
        {
            "runtime": {
                "type": "inference_proxy",
                "base_url": "https://api.minimax.io/anthropic",
                "api_key_env": "ANTHROPIC_AUTH_TOKEN",
                "timeout_s": 300,
            },
        },
    )
    runtime = deployment_objects(hosted, {"ANTHROPIC_AUTH_TOKEN": "test-minimax-key"}, runs_training=False).runtime
    assert isinstance(runtime, InferenceProxyRuntime)
    assert runtime.base_url == "https://api.minimax.io/anthropic"
    assert runtime.provider_key == "test-minimax-key"
