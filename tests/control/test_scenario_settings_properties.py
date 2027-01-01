"""Scenario inputs at creation and persisted settings read by another service."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.control.dispatcher_settings import DispatcherSettings
from reef.core.http.scenarios import ScenarioRequestError, creation_fields
from reef.core.serving_config import ServingConfig


# Fixes: e18961f1f
@given(st.text(" \n\t\r\u00a0\u2001\u3000", max_size=16), st.integers(0, 99999))
def test_creating_a_scenario_rejects_a_blank_starting_artifact(space, number):
    # The start release is now identified by artifact_id.
    name, artifact = f"scenario-{number}", f"artifact-{number}"
    with pytest.raises(ScenarioRequestError, match="artifact_id must be a non-empty string"):
        creation_fields({"name": name, "artifact_id": space})
    assert creation_fields({"name": name})[2] is None
    assert creation_fields({"name": name, "artifact_id": artifact})[2] == artifact


# Fixes: e8a377b02
@settings(max_examples=20, deadline=None)
@given(st.lists(st.none() | st.integers(0, 12), min_size=1, max_size=10))
def test_settings_resolve_the_stored_override_on_each_read_even_if_the_loaded_scenario_is_older(updates):
    work = Mock()
    current = Mock()
    current.serving_config = ServingConfig({"weights": {"min_replicas": 17}})
    current.stepping_trainers.return_value = [Mock(trainer=Mock(job_loop=None))]
    current.effective_serving_config.side_effect = lambda config: {
        "weights": {"min_replicas": 0, "temperature": 1.0, **config.component("weights")}
    }
    work.access.locked.side_effect = lambda scenario: nullcontext(current)
    registry = work.access.registry
    service = DispatcherSettings(work, Mock(registry=registry))
    for replicas in updates:
        override = {} if replicas is None else {"weights": {"min_replicas": replicas}}
        registry.storage.read_settings.return_value = Mock(serving_config=ServingConfig(override))
        response = service.scenario_settings("math")
        assert response["serving_config"] == override
        assert response["effective_serving_config"] == {"weights": {"min_replicas": replicas or 0, "temperature": 1.0}}
    assert current.serving_config.component("weights") == {"min_replicas": 17}
