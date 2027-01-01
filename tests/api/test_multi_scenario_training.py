"""Training scenarios on one deployment: one per process, or several on a runtime that serves each its own weights."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.protocol.base import ReefError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.request_training import file_request, train_on_request, trained_sessions
from tests.support.runtime_stubs import VERSION_FILE, StubInferenceRuntime, StubTrainingComponent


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
@pytest.mark.parametrize("runtime_shares", [False, True])
@pytest.mark.parametrize("component_shares", [False, True])
def test_training_on_a_second_scenario_requires_both_to_share_and_never_rebinds_the_first(
    tmp_path, runtime_shares, component_shares
) -> None:
    runtime = StubInferenceRuntime(shared_by_training_scenarios=runtime_shares)
    dispatcher, component = training_dispatcher(tmp_path, runtime, shares_scenarios=component_shares)
    try:
        sessions = []
        heads = {}
        for name, item in (("math", "math-t1"), ("code", "code-t1"), ("math", "math-t2")):
            if name == "code" and not (runtime_shares and component_shares):
                with pytest.raises(ReefError, match="training is already bound to scenario 'math'"):
                    file_request(dispatcher, name)
            else:
                train_on_request(dispatcher, name, item)
                sessions.append([item])
                heads[name] = f"w{len(sessions)}"
            assert [trained_sessions(job) for job in component.submitted] == sessions
            for scenario, version in heads.items():
                current = dispatcher.lifecycle.registry.get(scenario)
                assert current.training_component is not None
                head = current.repository.materialize(current.repository.require_current_artifact())
                assert head.local_path is not None
                assert (Path(head.local_path) / VERSION_FILE).read_text() == version
    finally:
        dispatcher.close()
