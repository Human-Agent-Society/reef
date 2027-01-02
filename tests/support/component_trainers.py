"""Shared setup for the tests of a scenario with one trainer per snapshot component: a scenario without a recipe on a
deployment with a weights and a harness backend, whose trainers run the jobs of training requests."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from reef.artifact.backend import DefaultStart
from reef.artifact.components import ArtifactLayout, ComponentSpec, TextFileTree
from reef.artifact.files import ArtifactFiles
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.trainer_jobs import TrainerJobs
from reef.core.snapshot import SnapshotRef
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.work.training import CHECKS_QUEUE
from reef.observability.base import ExperimentTracker, NullExperimentLogger
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import JobQueueComponent
from reef.train.types.results import TrainingCommit
from tests.support.polling import became_true
from tests.support.request_training import queue_request
from tests.support.runtime_stubs import StubFacts, StubInferenceRuntime, StubTrainingComponent

WEIGHTS = "weights"
HARNESS = "harness"


class ComponentJobs(StubTrainingComponent):
    """The training component of one snapshot component, named as the component. A dispatcher's training worker
    takes each job from the jobs queue and gives it to ``submit``, which runs it in that thread.

    Each job runs ``step``, which saves one checkpoint holding ``<component>.txt`` = ``<component> step <n>`` for the
    ``n``-th job, with the metrics ``{prepared}``. ``prepared`` counts the steps that started, a step that raised
    included; a step that raises fails the job. ``reject_next`` ends the next job without a checkpoint, with
    ``selected: False``.
    ``started`` is the text of the last start that ``import_start`` took. Its facts declare ``spec``; by default
    the ``HARNESS`` component is a tree of text files, and another component declares no part. A new scenario starts from
    ``<component>.txt`` = ``<component> seed``, or from no file when ``seeded`` is False. A subclass blocks or
    fails a step in ``step``.
    """

    def __init__(
        self, component: str, artifact_dir: Path, *, seeded: bool = True, spec: ComponentSpec | None = None
    ) -> None:
        if spec is None and component == HARNESS:
            spec = ComponentSpec(files=TextFileTree())
        super().__init__(artifact_dir, name=component, shares_scenarios=True, artifact_format=None, spec=spec)
        self.component = component
        self.artifact_dir = artifact_dir
        self.seeded = seeded
        self.prepared = 0
        self.reject_next = False
        self.started: str | None = None

    def unblock(self) -> None:
        """Let go of any step the test holds, so the dispatcher can close."""

    def stub_default_start(self) -> DefaultStart:
        return seeded_start(self.component) if self.seeded else DefaultStart()

    def import_start(self, artifact_dir: Path) -> str:
        self.started = (artifact_dir / f"{self.component}.txt").read_text(encoding="utf-8")
        return super().import_start(artifact_dir)

    def step(self, job: TrainingJob) -> JobStatus:
        """The job's end: a checkpoint of the component's file, or none when the step is rejected."""
        number = len(self.submitted) + 1
        if self.reject_next:
            # A rejected step publishes nothing: the job ends without a checkpoint.
            self.reject_next = False
            return JobStatus(job.job_id, "finished", metrics={"prepared": self.prepared, "selected": False})
        path = self.artifact_dir / self.component / uuid.uuid4().hex
        path.mkdir(parents=True)
        (path / f"{self.component}.txt").write_text(f"{self.component} step {number}", encoding="utf-8")
        checkpoint = SavedCheckpoint(0, str(path), str(path), {"prepared": self.prepared})
        return JobStatus(job.job_id, "finished", (checkpoint,))

    def submit(self, job: TrainingJob) -> None:
        if job.job_id in self.statuses:
            return
        self.prepared += 1
        try:
            status = self.step(job)
        except Exception as exc:
            status = JobStatus(job.job_id, "failed", error=f"{type(exc).__name__}: {exc}")
        self.submitted.append(job)
        self.statuses[job.job_id] = status


def checked_commit(
    scenario: Scenario, component: str | None = None, *, seconds: float = 10.0
) -> TrainingCommit | None:
    """``scenario.next_commit(component)``, called again while the trainer's reserved job waits for the check of the
    training service, as the trainer's worker polls. ``AssertionError`` when no answer comes within ``seconds``."""
    deadline = time.monotonic() + seconds
    while True:
        result = scenario.next_commit(component)
        if result is not None or not scenario.trainer_for(component).job_check_waits:
            return result
        assert time.monotonic() < deadline, "the training service did not check the job"
        time.sleep(0.01)


def accept_drafts(patch: pytest.MonkeyPatch) -> None:
    """Accept each draft of a job at once (``JobQueueComponent.check_draft``), so that a trainer writes the data of its
    request in the first cycle: for a test of the write, or of the check of the whole job."""
    patch.setattr(JobQueueComponent, "check_draft", lambda queued, draft: queued.facts.modalities)


def wait_for_job_check(scenario: Scenario, component: str | None = None, *, seconds: float = 10.0) -> None:
    """Ask the training service to check the next job of ``component``'s trainer, and wait for its answer: the
    trainer's next cycle then submits the job. ``AssertionError`` when no answer comes within ``seconds``."""
    trainer = scenario.trainer_for(component)
    queued = trainer.job_loop_required().component
    assert isinstance(queued, JobQueueComponent)
    assert scenario.next_commit(component) is None and trainer.job_check_waits
    request = trainer.job_data_required().next_request()
    assert request is not None
    prefix = f"job:{trainer.job_loop_required().job_id(request)}:"

    def answered() -> bool:
        # The first answers are about the draft of the job, before its data is written. The cycle after them asks for
        # the check of the job itself, whose answer stays unread here.
        if not any(item.id.startswith(prefix) for item in queued.queue.items(CHECKS_QUEUE)):
            assert scenario.next_commit(component) is None and trainer.job_check_waits
        checks = [item for item in queued.queue.items(CHECKS_QUEUE) if item.id.startswith(prefix)]
        return bool(checks) and all(item.final for item in checks)

    assert became_true(answered, timeout_seconds=seconds), "the training service did not check the job"


def finish_job(
    scenario: Scenario,
    component: str | None = None,
    checkpoint_metrics: Mapping[str, Any] | None = None,
    *,
    seconds: float = 10.0,
) -> None:
    """Commit the checkpoint and the end of ``component``'s running job, when the job's component is a
    ``ComponentJobs``, whose jobs end as soon as the training worker submits them: the commits that follow the
    job's submission, as the trainer's worker makes them once the training worker reported them in the jobs queue.
    Then, in a scenario with a runtime, wait until the selected artifact serves, because the next job waits for it.
    ``checkpoint_metrics`` join the checkpoint's commit. A job of another component ends when its test says so, so
    it is left alone. ``AssertionError`` when the training worker reports nothing within ``seconds``."""
    trainer = scenario.trainer_for(component)
    queued = trainer.job_loop_required().component
    assert isinstance(queued, JobQueueComponent) and isinstance(queued.facts, StubFacts)
    if not isinstance(queued.facts.component, ComponentJobs):
        return
    while trainer.job_running:
        deadline = time.monotonic() + seconds
        while (result := scenario.next_commit(component)) is None:
            assert time.monotonic() < deadline, "the training worker did not report the running job"
            time.sleep(0.01)
        if checkpoint_metrics is not None and result.metrics["training_job"]["event"] == "checkpoint":
            result = replace(result, metrics={**result.metrics, **checkpoint_metrics})
            trainer.pending_commit = replace(trainer.pending_commit, result=result)
        scenario.training_commits.commit(result, component=component)
    if scenario.runtime is not None:
        assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())


class WeightsJobComponent(StubTrainingComponent):
    """The stub training component whose ``n``-th job saves the weights tree ``weights.txt`` = ``weights job <n>``.

    The checkpoint also holds the stub's ``model.txt`` = ``w<n>``, the version
    that ``StubInferenceRuntime`` serves it under. A new scenario starts from ``weights.txt`` = ``weights seed``.
    """

    def stub_default_start(self) -> DefaultStart:
        return seeded_start(WEIGHTS)

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        checkpoints = super().train(job)
        (Path(checkpoints[-1].path) / f"{WEIGHTS}.txt").write_text(
            f"weights job {len(self.submitted)}", encoding="utf-8"
        )
        return checkpoints


def two_trainer_live(backends: Mapping[str, StubTrainingComponent]) -> LiveObjects:
    """The live objects of a deployment that trains two components: ``backends[WEIGHTS]`` as the training component
    and ``backends[HARNESS]`` as the harness component, and a stub runtime that serves the weights. A component
    that ``backends`` does not name is left out."""
    return LiveObjects(runtime=StubInferenceRuntime(), training=backends.get(WEIGHTS), harness=backends.get(HARNESS))


class _RecordingTracker(ExperimentTracker):
    """Keeps every training event the dispatcher records."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def bind_scenario(self, **kwargs):
        return NullExperimentLogger()

    def correlation_metrics(self, context):
        return {}

    def record(self, event):
        self.events.append(event)

    def record_train_from(self, event):
        pass

    def close(self):
        pass


def _scenario(dispatcher: Dispatcher, *, name: str = "agent") -> Scenario:
    """The scenario ``name``, created or loaded on first use.

    Loading a scenario wakes its workers. The call that loads it stops them again, so the test, not a worker, decides
    when a trainer prepares. A filed request, ``local_workers.start`` or ``preload_scenarios`` starts them again.
    """
    loads = dispatcher.lifecycle.registry.get_optional(name) is None
    scenario, _ = dispatcher.lifecycle.create_scenario(name)
    if loads:
        stop_workers(dispatcher, name)
    return scenario


def submit_request(scenario: Scenario, component: str, *item_ids: str, **fields: Any) -> str:
    """Queue a training request for ``component`` (``queue_request``) and commit its job's submission; the request's
    ID. No older request of the component waits."""
    request_id = queue_request(scenario, *item_ids, component=component, **fields)
    commit_submission(scenario, component)
    return request_id


def commit_submission(scenario: Scenario, component: str) -> str | None:
    """Commit the submission of ``component``'s next job; the ID of the request that it trains, or None when no
    request waits."""
    result = checked_commit(scenario, component)
    if result is None:
        return None
    assert result.metrics["training_job"]["event"] == "submitted"
    request = scenario.trainer_for(component).pending_request
    assert request is not None
    scenario.training_commits.commit(result, component=component)
    return request.id


def train(
    scenario: Scenario, component: str, *item_ids: str, checkpoint_metrics: Mapping[str, Any] | None = None
) -> str:
    """Train ``component`` on a new request (``submit_request``) and commit its job to the end (``finish_job``); the
    request's ID."""
    request_id = submit_request(scenario, component, *item_ids)
    finish_job(scenario, component, checkpoint_metrics)
    return request_id


def stop_workers(dispatcher: Dispatcher, scenario: str) -> None:
    """Stop the workers of ``scenario`` and wait for them to end; a wake starts new ones."""
    workers = dispatcher.lifecycle.local_workers
    with workers.lock:
        running = [worker for key, worker in workers.workers.items() if key[0] == scenario]
    workers.remove(scenario)
    for worker in running:
        worker.thread.join(10)


def seeded_start(component: str) -> DefaultStart:
    """The default start of one component: ``<component>.txt`` = ``<component> seed``. A snapshot of several components keeps
    the file under the component's directory."""
    return DefaultStart(files={f"{component}.txt": f"{component} seed"})


def _repository(tmp_path: Path):
    """An in-memory repository under the test's directory."""
    return InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")


def component_files(scenario: Scenario, ref: SnapshotRef) -> dict[str, str]:
    """The text of each component's ``<component>.txt`` in the snapshot ``ref``."""
    head = scenario.repository.materialize(ref)
    return {
        component: (TextFileTree().read_files(head.component(component)) or {})[f"{component}.txt"]
        for component in (WEIGHTS, HARNESS)
    }


class HarnessText(ArtifactLayout):
    """A harness layout of one ``harness.txt``."""

    def check(self, files: ArtifactFiles) -> None:
        if files.paths() != (f"{HARNESS}.txt",):
            raise ValueError(f"a harness artifact holds only {HARNESS}.txt")


#: The harness component of a deployment whose harness takes imports in the layout ``HarnessText``; its weights
#: take none.
IMPORTING_HARNESS = ComponentSpec(files=TextFileTree(), layout=HarnessText())


def _dispatcher(
    tmp_path: Path,
    *,
    backends: Mapping[str, StubTrainingComponent] | None = None,
    training: StubTrainingComponent | None = None,
    records_dir: Path | None = None,
    backend_factory: Any = None,
    live: LiveObjects | None = None,
    harness_spec: ComponentSpec | None = None,
    **assembly: Any,
) -> tuple[Dispatcher, dict[str, Any]]:
    """A dispatcher of scenarios without a recipe, which have one trainer for ``WEIGHTS`` and one for ``HARNESS``, and
    the training components of its deployment by scenario component.

    ``backends`` gives the training component of ``WEIGHTS`` and the harness component of ``HARNESS``; each one
    that it leaves out is a ``ComponentJobs``. ``training`` is another way to give the component of ``WEIGHTS``.
    ``harness_spec`` is the component that the facts of the ``HARNESS`` ``ComponentJobs`` declare, by default a tree
    of text files. ``live`` replaces the live objects that ``backends`` give (``two_trainer_live``). The dispatcher's
    own training worker runs the jobs of both components from the jobs queue. ``assembly`` holds more arguments of
    ``assemble_dispatcher``, such as ``hold_local_cycles``, or ``components``, the services that it runs."""
    repository = _repository(tmp_path) if backend_factory is None else backend_factory
    built = {
        WEIGHTS: ComponentJobs(WEIGHTS, tmp_path / "candidates") if training is None else training,
        HARNESS: ComponentJobs(HARNESS, tmp_path / "candidates", spec=harness_spec),
        **({} if backends is None else backends),
    }
    live = two_trainer_live(built) if live is None else live
    records = tmp_path / "records" if records_dir is None else records_dir
    storage = SQLiteScenarioStorage(records)
    dispatcher = assemble_dispatcher(
        repository,
        live=replace(live, data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        # The work queues live beside the records, so a restarted dispatcher finds the running job, as in a deployment.
        coordination=open_coordination("sqlite", agent_record_dir=str(records), record_database_url=None),
        **assembly,
    ).start()
    return dispatcher, built


class Dispatchers:
    """Opens a test's dispatchers over its directory and closes each at teardown, letting held backends go first."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.opened: list[tuple[Dispatcher, Mapping[str, Any]]] = []

    def make(self, **options: Any) -> tuple[Dispatcher, dict[str, Any]]:
        """``_dispatcher`` over the test's directory."""
        return _dispatcher(self.tmp_path, **options)

    def open(self, **options: Any) -> tuple[Dispatcher, dict[str, Any]]:
        """``make`` with ``options``, closed at teardown."""
        dispatcher, backends = self.make(**options)
        self.opened.append((dispatcher, backends))
        return dispatcher, backends

    def close(self) -> None:
        for dispatcher, backends in reversed(self.opened):
            for backend in backends.values():
                if isinstance(backend, ComponentJobs):
                    backend.unblock()
            dispatcher.close()


def component_id(scenario: Scenario, revision: str, component: str) -> str:
    """Read a component identity from a test's stored snapshot or composed view."""
    selection = scenario.repository.selections.get(revision)
    if selection is not None:
        return selection.components[component]
    ref = scenario.repository.backend.resolve_snapshot(revision)
    return scenario.repository.materialize(ref).component(component).artifact_id


def advance_job(jobs: TrainerJobs, *, train_from_artifact_id: str | None = None) -> TrainingCommit | None:
    """Move the trainer's jobs forward and return the next commit, if any, as ``Scenario.next_commit`` does for one
    trainer: the result that waits for its commit, else news of a running job (``poll_jobs``), else the submission of
    the next job (``reserve_job``, ``submit_job``)."""
    result = jobs.pending_result() or jobs.poll_jobs()
    if result is not None or not jobs.trainer.trains:
        return result
    request = jobs.reserve_job()
    return None if request is None else jobs.submit_job(request, train_from_artifact_id=train_from_artifact_id)
