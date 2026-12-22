"""Shared scenario setup for experiment reporting and commit tests."""

from __future__ import annotations

from tests.support import records
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import became_true
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.factory import FixedRecipe
from reef.observability.base import ExperimentTracker, NullExperimentLogger
from reef.protocol.records import AgentRecord
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class ImportingInference(StubInferenceRuntime):
    """Serve each snapshot under the version that its materialized ``model.txt`` names; the initial one is ``w0``.

    ``restore_order`` is shared with the training component, so a test sees which side an operation reached first.
    """

    def __init__(self, restore_order: list[str]) -> None:
        super().__init__(base_url="http://trainer")
        self.restore_order = restore_order

    def serve(self, artifact):
        return super().serve(artifact.materialize())

    def activate_checkpoint(self, artifact, *, scenario=None):
        self.restore_order.append("inference")
        return super().activate_checkpoint(artifact, scenario=scenario)


class ImportingComponent(StubTrainingComponent):
    """A component whose ``n``-th job saves ``w<n>``; ``train-from`` imports a snapshot as the next job's start.

    ``inference`` is the runtime that serves its checkpoints. ``activated`` lists the versions that it served, and
    ``trained`` counts the submitted jobs.
    """

    def __init__(self, checkpoint_dir, *, job_defaults=None) -> None:
        super().__init__(checkpoint_dir, job_defaults=job_defaults)
        self.restore_order: list[str] = []
        self.inference = ImportingInference(self.restore_order)

    @property
    def activated(self) -> list[str]:
        return self.inference.activated

    @property
    def trained(self) -> int:
        return len(self.submitted)

    def import_start(self, artifact_dir):
        self.restore_order.append("training")
        return super().import_start(artifact_dir)


class RecordingExperimentTracker(ExperimentTracker):
    def __init__(self) -> None:
        self.events = []
        self.starts = []

    def bind_scenario(self, **kwargs):
        del kwargs
        return NullExperimentLogger()

    def correlation_metrics(self, context):
        del context
        return {}

    def record(self, event):
        self.events.append(event)

    def record_train_from(self, event):
        self.starts.append(event)

    def close(self):
        pass


def inference(index: int, artifact_id: str) -> AgentRecord:
    """The inference record of job ``index``, answered by the artifact ``artifact_id``."""
    return records.token_inference(f"i{index}", artifact_id=artifact_id)


def report(index: int) -> AgentRecord:
    """The report record of job ``index``, on the inference record of that job."""
    return records.report(f"r{index}", f"i{index}")


def dispatcher(tmp_path, *, experiment_tracker=None, job_defaults=None):
    initial = tmp_path / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "model.txt").write_text("w0")
    runtime = ImportingComponent(tmp_path / "exported", job_defaults=job_defaults)
    backend_factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    value = assemble_dispatcher(
        backend_factory,
        live=live_objects(runtime, runtime.inference),
        local_artifact_dir=tmp_path / "staged",
        experiment_tracker=experiment_tracker,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()
    return value, runtime, backend_factory


def finished_jobs(dispatcher: Dispatcher) -> int:
    """The number of training jobs that scenario ``math`` finished, as ``GET /reef/status`` reports it."""
    dispatcher.lifecycle.registry.get_or_create("math")
    return dispatcher.training_status.build()["scenarios"]["math"]["finished_jobs"]


def train(dispatcher: Dispatcher, index: int) -> None:
    """Accept job ``index``'s records, answered by the artifact that scenario ``math`` serves, and wait until the
    job it submits ends.

    A job commits three times: its submission, the decision on its checkpoint, and its end.
    """
    finished = finished_jobs(dispatcher)
    dispatcher.records.accept_record(
        inference(index, dispatcher.lifecycle.registry.get_or_create("math").serving_artifact_id())
    )
    dispatcher.records.accept_record(report(index))
    # Each check builds the whole status, so a shorter interval mostly takes processor time from the job.
    if not became_true(lambda: finished_jobs(dispatcher) > finished, timeout_seconds=10.0, interval_seconds=0.02):
        raise AssertionError("async training did not finish its job")
