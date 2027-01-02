"""A deployment without training refuses the engine settings that only a training deployment reads."""

from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.errors import DeployConfigError
from reef.deploy.orchestrator import resolve_deployment_config

DEPLOYMENTS: dict[str, dict[str, Any]] = {
    "local engine": {"backend": "sglang"},
    "explicit runtime": {"runtime": {"type": "inference_proxy", "base_url": "http://127.0.0.1:1"}},
    "provider": {"upstream-url": "http://127.0.0.1:1"},
}
IGNORED = {
    "serving": st.sampled_from(("engines", "trainer", "none", "nonsense")),
    "serving-config": st.just({"x": 1}),
    "max-loaded-adapters": st.integers(2, 64),
    "prefix-sharing": st.booleans(),
}


@settings(deadline=None, max_examples=40)
@given(
    deployment=st.sampled_from(sorted(DEPLOYMENTS)),
    ignored=st.fixed_dictionaries({}, optional=IGNORED).filter(bool),
)
@example(deployment="local engine", ignored={"prefix-sharing": False})
def test_a_deployment_without_training_names_each_setting_that_it_cannot_follow(
    deployment: str, ignored: dict[str, Any]
) -> None:
    with pytest.raises(DeployConfigError) as refused:
        resolve_deployment_config({"inference": {**DEPLOYMENTS[deployment], **ignored}}, {}, "serve.yaml")
    named = {name for name in IGNORED if f"inference.{name}" in str(refused.value).replace(",", " ").split()}
    assert named == set(ignored)


@pytest.mark.parametrize("deployment", sorted(DEPLOYMENTS))
def test_one_loaded_adapter_asks_nothing(deployment: str) -> None:
    config = {"inference": {**DEPLOYMENTS[deployment], "max-loaded-adapters": 1}}
    assert resolve_deployment_config(config, {}, "serve.yaml")[0]["processes"]
