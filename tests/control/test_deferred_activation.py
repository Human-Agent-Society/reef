"""Control commits artifact selections while inference prepares their serving routes."""

from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.factory import ScenarioFactory
from reef.control.training_requests import TrainingRequestQueue
from reef.core.serving import ServedArtifact
from reef.core.snapshot import RootSource
from reef.core.work.inference import ScenarioModel
from reef.observability.base import NullExperimentTracker
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot
from tests.support.coordination import memory_coordination
from tests.support.request_training import queue_request
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.stored_checkpoints import store_checkpoints


@pytest.fixture
def deferred_factory(tmp_path: Path):
    with open_deferred_factory(tmp_path) as factory:
        yield factory


@contextmanager
def open_deferred_factory(tmp_path: Path):
    runtime = StubInferenceRuntime()
    training = StubTrainingComponent(tmp_path / "checkpoints")
    with (
        closing(SQLiteScenarioStorage(tmp_path / "records")) as storage,
        closing(memory_coordination()) as coordination,
    ):
        factory = ScenarioFactory(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "snapshots"),
            live=live_objects(training, runtime),
            scenario_storage=storage,
            experiment_tracker=NullExperimentTracker(),
            served_models=coordination.served_models,
            training_requests=TrainingRequestQueue(coordination.work_queue),
        )
        yield factory, runtime, coordination


def test_load_training_activation_and_recovery_do_not_load_an_engine(deferred_factory) -> None:
    factory, runtime, coordination = deferred_factory
    lease = coordination.control_lease.acquire("test-control")
    with closing(factory.load_or_create("math")) as scenario:
        # The factory's trainer calls the component itself, with no jobs queue, so the component stores its
        # checkpoints as the training worker does.
        component = scenario.trainer.job_loop_required().component
        store_checkpoints(
            component,
            "math",
            ScenarioRoot(
                Artifact(scenario.repository.require_current_artifact(), scenario.repository), RootSource("default")
            ),
        )
        root = scenario.repository.require_current_artifact()
        assert runtime.activated == []
        queue_request(scenario)
        # Submission, checkpoint, and job completion each have their own commit.
        for _ in range(3):
            coordination.served_models.write(
                ScenarioModel("math"),
                ServedArtifact(scenario.serving_artifact_id(), "http://engine", "selected-model"),
                control_lease_number=lease.number,
            )
            result = scenario.next_commit()
            assert result is not None
            scenario.training_commits.commit(result)
        assert scenario.repository.require_current_artifact() != root
        scenario.artifact_changes.activate(scenario.repository.materialize(root).artifact_id)
        assert scenario.repository.require_current_artifact() == root
        assert runtime.activated == []

    with closing(factory.load_or_create("math")) as recovered:
        assert recovered.repository.require_current_artifact() == root
        assert runtime.activated == []


def test_a_request_trains_while_the_selected_artifact_does_not_serve(deferred_factory) -> None:
    """A request names its samples, so it does not wait for inference, also when no artifact serves."""
    factory, runtime, _ = deferred_factory
    with closing(factory.load_or_create("math")) as scenario:
        assert scenario.served_artifact_id() is None
        queue_request(scenario, request_id="t1")

        result = scenario.next_commit()
        assert result is not None
        scenario.training_commits.commit(result)
        (job,) = scenario.training_component.submitted
        assert job.request_id == "t1"
        assert runtime.activated == []


# Fixes: cde19f96b
@settings(max_examples=6, deadline=None)
@given(st.from_regex("job-[a-z]{1,8}", fullmatch=True), st.from_regex("task-[0-9]{1,4}", fullmatch=True))
def test_a_manual_request_does_not_wait_for_activation_of_its_start(request_id, name):
    with (
        TemporaryDirectory() as directory,
        open_deferred_factory(Path(directory)) as (factory, runtime, _),
        closing(factory.load_or_create(name)) as scenario,
    ):
        assert scenario.served_artifact_id() is None
        queue_request(scenario, request_id=request_id)
        result = scenario.next_commit()
        assert result is not None
        scenario.training_commits.commit(result)
        (job,) = scenario.training_component.submitted
        assert job.request_id == request_id
        assert runtime.activated == []
