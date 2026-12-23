"""Training scenarios on one deployment: one per process, or several on a runtime that serves each its own weights."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.runtime_stubs import VERSION_FILE, StubInferenceRuntime, StubTrainingComponent

from reef.artifact.artifact import ArtifactPublicationError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.core.trajectory.atif import source_record_id
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.scenario.store import ScenarioSettings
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
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()
    return dispatcher, component


def train(dispatcher: Dispatcher, scenario: str) -> None:
    """Feed one scored exchange of ``scenario``, answered by the artifact it serves, and wait until its job ends."""
    served = dispatcher.lifecycle.registry.get_or_create(scenario).serving_artifact_id()
    inference = f"{scenario}-i1"
    dispatcher.records.accept_record(
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.INFERENCE,
            payload={
                "tokens": [1, 2],
                "loss_mask": [0, 1],
                "rollout_log_probs": [-0.2],
                "artifact_id": served,
            },
            agent_record_id=inference,
        )
    )
    dispatcher.records.accept_record(
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.REPORT,
            payload={"score": 1.0, "references": [inference]},
            agent_record_id=f"{scenario}-r1",
            references=(inference,),
        )
    )
    deadline = time.monotonic() + 10
    while dispatcher.training_status.build()["scenarios"][scenario]["finished_jobs"] < 1:
        if time.monotonic() > deadline:
            raise AssertionError(f"the job of {scenario!r} did not end")
        time.sleep(0.05)


@pytest.mark.unit
def test_a_runtime_that_serves_one_model_binds_training_to_one_scenario(tmp_path) -> None:
    dispatcher, _ = training_dispatcher(tmp_path, StubInferenceRuntime())
    try:
        dispatcher.lifecycle.registry.get_or_create("math")
        with pytest.raises(ReefError, match="training is already bound to scenario 'math'"):
            dispatcher.lifecycle.registry.get_or_create("code")
        assert dispatcher.lifecycle.registry.get_or_create("math").training_component is not None
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_a_creation_that_the_training_binding_refuses_leaves_no_scenario(tmp_path) -> None:
    dispatcher, _ = training_dispatcher(tmp_path, StubInferenceRuntime())
    registry = dispatcher.lifecycle.registry
    try:
        registry.get_or_create("math")
        for _ in range(2):
            with pytest.raises(ReefError, match="training is already bound to scenario 'math'"):
                dispatcher.lifecycle.create_scenario("code", serves=False)
            assert not registry.directory.has("code") and registry.directory.names() == ("math",)
            assert registry.storage.read_settings("code") == ScenarioSettings()
        # The name stays free: it takes the training once the holder is deleted.
        dispatcher.lifecycle.delete_scenario("math")
        assert dispatcher.lifecycle.create_scenario("code")[1]
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_of_two_creations_at_once_one_gets_the_training_and_the_other_leaves_no_scenario(
    tmp_path, monkeypatch
) -> None:
    dispatcher, _ = training_dispatcher(tmp_path, StubInferenceRuntime())
    registry = dispatcher.lifecycle.registry
    both_ready = threading.Barrier(2)
    register = InMemoryRepositoryBackend.register
    created: list[str] = []
    refused: list[str] = []

    def slow_register(backend, root, *, metadata):
        # A creation that checked the training without holding it would let the other one register here too.
        time.sleep(0.2)
        return register(backend, root, metadata=metadata)

    def create(scenario: str) -> None:
        both_ready.wait(5)
        try:
            dispatcher.lifecycle.create_scenario(scenario)
        except ReefError:
            refused.append(scenario)
        else:
            created.append(scenario)

    monkeypatch.setattr(InMemoryRepositoryBackend, "register", slow_register)
    threads = [threading.Thread(target=create, args=(name,)) for name in ("math", "code")]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert len(created) == 1 and len(refused) == 1
        assert registry.directory.names() == tuple(created)
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_a_creation_that_fails_gives_the_training_back(tmp_path, monkeypatch) -> None:
    dispatcher, _ = training_dispatcher(tmp_path, StubInferenceRuntime())

    def fail(backend, root, *, metadata):
        raise ArtifactPublicationError("the artifact store did not answer")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(InMemoryRepositoryBackend, "register", fail)
            with pytest.raises(ArtifactPublicationError):
                dispatcher.lifecycle.create_scenario("math")
        assert dispatcher.lifecycle.create_scenario("code")[1]
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_a_shared_runtime_binds_one_scenario_when_the_training_component_does_not_share(tmp_path) -> None:
    dispatcher, _ = training_dispatcher(
        tmp_path, StubInferenceRuntime(shared_by_training_scenarios=True), shares_scenarios=False
    )
    try:
        dispatcher.lifecycle.registry.get_or_create("math")
        with pytest.raises(ReefError, match="training is already bound to scenario 'math'"):
            dispatcher.lifecycle.registry.get_or_create("code")
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_a_shared_runtime_trains_each_scenario_on_the_one_training_component(tmp_path) -> None:
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher, component = training_dispatcher(tmp_path, runtime, shares_scenarios=True)
    try:
        train(dispatcher, "math")
        train(dispatcher, "code")
        # Each scenario submitted its own job of its own records, and each one's checkpoint became its head.
        assert [source_record_id(job.data.read().samples[0]) for job in component.submitted] == [
            "math-i1",
            "code-i1",
        ]
        for scenario, version in (("math", "w1"), ("code", "w2")):
            current = dispatcher.lifecycle.registry.get_or_create(scenario)
            head = current.repository.materialize(current.repository.require_current_artifact())
            assert (Path(head.local_path) / VERSION_FILE).read_text() == version
    finally:
        dispatcher.close()
