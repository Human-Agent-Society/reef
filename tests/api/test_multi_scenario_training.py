"""Training scenarios on one deployment: one per process, or several on a runtime that serves each its own weights."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.coordination import memory_coordination
from tests.support.request_training import file_request, train_on_request, trained_sessions
from tests.support.runtime_stubs import VERSION_FILE, StubInferenceRuntime, StubTrainingComponent

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.protocol.base import ReefError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def training_dispatcher(
    tmp_path, runtime: StubInferenceRuntime, *, shares_scenarios: bool = False
) -> tuple[Dispatcher, StubTrainingComponent]:
    component = StubTrainingComponent(tmp_path / "checkpoints", shares_scenarios=shares_scenarios)
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(runtime=runtime, training=component),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
    ).start()
    return dispatcher, component


@pytest.mark.integration
@pytest.mark.parametrize(
    ("runtime_shares", "component_shares"),
    [(False, True), (True, False)],
    ids=["runtime-cannot-share", "training-component-cannot-share"],
)
def test_training_binds_to_one_scenario_when_either_side_cannot_share(
    tmp_path, runtime_shares: bool, component_shares: bool
) -> None:
    runtime = StubInferenceRuntime(shared_by_training_scenarios=runtime_shares)
    dispatcher, _ = training_dispatcher(tmp_path, runtime, shares_scenarios=component_shares)
    try:
        train_on_request(dispatcher, "math")
        with pytest.raises(ReefError, match="training is already bound to scenario 'math'"):
            file_request(dispatcher, "code")
        assert dispatcher.lifecycle.registry.get_or_create("math").training_component is not None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_shared_runtime_trains_each_scenario_on_the_one_training_component(tmp_path) -> None:
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher, component = training_dispatcher(tmp_path, runtime, shares_scenarios=True)
    try:
        train_on_request(dispatcher, "math", "math-t1")
        train_on_request(dispatcher, "code", "code-t1")
        # Each scenario submitted its own job of its own trajectory, and each one's checkpoint became its head.
        assert [trained_sessions(job) for job in component.submitted] == [["math-t1"], ["code-t1"]]
        for scenario, version in (("math", "w1"), ("code", "w2")):
            current = dispatcher.lifecycle.registry.get_or_create(scenario)
            head = current.repository.materialize(current.repository.require_current_artifact())
            assert (Path(head.local_path) / VERSION_FILE).read_text() == version
    finally:
        dispatcher.close()
