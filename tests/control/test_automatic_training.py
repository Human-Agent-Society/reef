"""Automatic training: a mounted recipe makes samples of the reports, and the trainer starts a job of them without a
request. These tests end with the ``auto`` training mode."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Literal

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.artifact_versions import ImportingComponent, finished_jobs, inference, report
from tests.support.component_recipes import step_records
from tests.support.component_trainers import stop_workers
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import became_true
from tests.support.recipe_stages import job_sized_stages
from tests.support.runtime_stubs import StubFacts, StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.samples import made_task
from tests.support.samples_service import make_samples, without_samples_worker
from tests.support.serving import wait_for_serving
from tests.support.threshold_pipeline import ThresholdJobData

from reef.artifact.artifact import ArtifactPublicationError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import ArtifactSources, DirectorySource
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.recipe.base import Recipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.factory import RecipeLoader, ScenarioFactory
from reef.control.training_requests import TrainingRequestQueue
from reef.control.workers.training import LocalTrainingWorkers
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ScenarioModel
from reef.observability.base import NullExperimentTracker
from reef.protocol.base import ReefError
from reef.protocol.samples import Sample
from reef.samples.base import NoSamples, NoStage, SampleStage
from reef.samples.context import PipelineContext
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.samples import stage_item_id
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import JobQueueComponent


def automatic_dispatcher(tmp_path: Path) -> tuple[Dispatcher, ImportingComponent]:
    """A dispatcher whose scenarios train one job for each report (``TestPolicyRecipe``)."""
    component = ImportingComponent(tmp_path / "exported")
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(component, component.inference),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()
    return dispatcher, component


@pytest.mark.unit
def test_selecting_the_first_start_wakes_automatic_training(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(StubFacts, "trains_scenario_models", True)
    monkeypatch.setattr(StubFacts, "default_start_inputs", property(lambda self: {}))
    value, component = automatic_dispatcher(tmp_path)
    with without_samples_worker(value):
        scenario, _ = value.lifecycle.create_scenario("math")
        files, store = tmp_path / "weights", tmp_path / "store"
        files.mkdir()
        store.mkdir()
        (files / "config.json").write_text("{}")
        (files / "model.safetensors").write_bytes(b"w9")
        target = value.artifacts.import_artifact(
            "math",
            DirectorySource(files, source_version="", link=False),
            None,
            source={"uri": files.as_uri(), "version": ""},
            directory=store,
        ).artifact_id
        value.serving.set_served("math", {target: 100})
        # No later serving notification can wake the trainer in place of train-from.
        monkeypatch.setattr(value.artifacts.work, "wake_training", lambda name: None)
        wait_for_serving(value, "math")
        stop_workers(value, "math")
        scenario.records.append(inference(1, target))
        scenario.records.append(report(1))
        make_samples(scenario)
        assert not component.submitted
        value.artifacts.train_from("math", target)
        assert became_true(lambda: finished_jobs(value) == 1, timeout_seconds=5)


@pytest.mark.unit
def test_a_creation_that_the_training_binding_refuses_leaves_no_scenario(tmp_path) -> None:
    dispatcher, _ = automatic_dispatcher(tmp_path)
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
    dispatcher, _ = automatic_dispatcher(tmp_path)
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
    dispatcher, _ = automatic_dispatcher(tmp_path)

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
def test_lost_submission_acknowledgement_records_the_job_that_the_queue_took(tmp_path, monkeypatch) -> None:
    failure_timeout_seconds = 30
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    dispatcher, component = automatic_dispatcher(tmp_path)
    # Control submits a job by adding it to the jobs queue; the first addition loses its acknowledgement.
    queued_submit = JobQueueComponent.submit
    submissions: list[str] = []

    def lose_first_acknowledgement(self: JobQueueComponent, job: TrainingJob) -> None:
        # A submission that waits for the job's check raises before this line.
        queued_submit(self, job)
        submissions.append(job.job_id)
        if len(submissions) == 1:
            raise ConnectionError("lost submission acknowledgement")

    monkeypatch.setattr(JobQueueComponent, "submit", lose_first_acknowledgement)
    with dispatcher:
        served = dispatcher.lifecycle.registry.get_or_create("math").serving_artifact_id()
        dispatcher.records.accept_records((inference(1, served), report(1)))
        # Each record wakes the worker, so a retry may clear the error before a poll sees it: wait for the count.
        deadline = time.monotonic() + failure_timeout_seconds
        while dispatcher.lifecycle.errors.failure_count("math") == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert dispatcher.lifecycle.errors.failure_count("math") == 1
        dispatcher.lifecycle.local_workers.wake(dispatcher.lifecycle.registry.get_or_create("math"))
        assert became_true(lambda: finished_jobs(dispatcher) == 1)

        # The retry finds the job in the queue and records it, so the component trains it once.
        assert [job.job_id for job in component.submitted] == submissions
        history = dispatcher.lifecycle.registry.get_or_create("math").store.history()
        assert {row.training_job_id for row in history} == set(submissions)


@pytest.fixture
def automatic_factory(tmp_path: Path):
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
            recipes=FixedRecipe(TestPolicyRecipe()),
        )
        yield factory, runtime, coordination


def test_training_waits_for_the_selected_artifact_then_excludes_old_samples(automatic_factory) -> None:
    factory, runtime, coordination = automatic_factory
    with closing(factory.load_or_create("math")) as scenario:
        selected = scenario.serving_artifact_id()
        assert scenario.served_artifact_id() is None
        lease = coordination.control_lease.acquire("test-control")
        assert lease is not None
        coordination.served_models.write(
            ScenarioModel("math"),
            ServedArtifact("previous-artifact", "http://engine", "previous-model"),
            control_lease_number=lease.number,
        )
        for record in step_records(1, "previous-artifact", "math"):
            scenario.records.append(record)
        make_samples(scenario)

        before = dict(scenario.trainer.state)
        assert scenario.next_commit() is None
        assert scenario.trainer.state == before
        assert scenario.served_artifact_id() == "previous-artifact"
        assert scenario.serving_artifact_id() == selected
        assert runtime.activated == []

        coordination.served_models.write(
            ScenarioModel("math"),
            ServedArtifact(selected, "http://engine", "selected-model"),
            control_lease_number=lease.number,
        )
        for record in step_records(2, selected, "math"):
            scenario.records.append(record)
        make_samples(scenario)
        result = scenario.next_commit()
        assert result is not None
        scenario.training_commits.commit(result)
        (job,) = scenario.training_component.submitted
        assert [sample.source_agent_record_ids for sample in job.data.read().samples] == [("math-i2", "math-r2")]


class BackgroundStep(NoSamples):
    """Its stage runs one step from no record, as the rounds of generated tasks do, and makes the step's one task.

    The first look starts the step. The step runs until a look after ``finished`` is set; that look ends it, and
    the stage then makes the step's one task from no record set. ``finished`` is a class attribute, which
    ``background_step_dispatcher`` replaces for each dispatcher.
    """

    finished = Event()

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return BackgroundStepStage(self)


class BackgroundStepStage(NoStage):
    def __init__(self, samples: BackgroundStep) -> None:
        super().__init__(samples)
        self.finished = samples.finished
        self.step: Literal["not started", "running", "ended"] = "not started"
        self.made = False

    def advance(self, now: float) -> None:
        super().advance(now)
        if self.step == "not started":
            self.step = "running"
        elif self.step == "running" and self.finished.is_set():
            self.step = "ended"

    def background_jobs_running(self) -> bool:
        return self.step == "running"

    def made_samples(self) -> tuple[tuple[str, Sample], ...]:
        if self.made or self.step != "ended":
            return ()
        self.made = True
        return (("generated-task", made_task("generated-task")),)


@dataclass(frozen=True)
class BackgroundStepRecipe(TestPolicyRecipe):
    """A weights recipe that trains the task of a ``BackgroundStep``."""

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(BackgroundStep, ThresholdJobData)


def background_step_dispatcher(tmp_path: Path) -> tuple[Dispatcher, Event, StubTrainingComponent]:
    """A dispatcher of ``BackgroundStepRecipe`` with no scenario yet, the event that ends the step of its scenarios'
    ``BackgroundStep``, and the component that runs its jobs."""
    initial = tmp_path / "initial"
    initial.mkdir()
    component = StubTrainingComponent(tmp_path / "checkpoints")
    BackgroundStep.finished = Event()
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(component),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(
            BackgroundStepRecipe(pipeline_stages=job_sized_stages(BackgroundStepRecipe.pipeline_spec()))
        ),
    ).start()
    return dispatcher, BackgroundStep.finished, component


def assert_trains_the_generated_task(component: StubTrainingComponent) -> None:
    """Wait up to ten seconds for the one job, which trains the step's task: it passes the jobs queue, whose
    workers poll, so a loaded host takes longer than an idle one."""
    deadline = time.monotonic() + 10
    while not component.submitted and time.monotonic() < deadline:
        time.sleep(0.01)
    [job] = component.submitted
    assert [sample.task_path.name for sample in job.data.read().samples] == [
        stage_item_id("generated", "generated-task")
    ]


def test_a_scenario_created_after_start_trains_the_job_data_its_pipeline_makes_without_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What POST /reef/scenarios does for a recipe that needs no record, such as generated tasks: no record or
    # upload ever wakes the worker, so the worker must start with the scenario and poll while the step runs.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    dispatcher, step_finished, component = background_step_dispatcher(tmp_path)
    try:
        dispatcher.lifecycle.registry.get_or_create("generated", allow_implicit_creation=True)
        step_finished.set()
        assert_trains_the_generated_task(component)
    finally:
        dispatcher.close()


def test_a_status_read_leaves_a_finished_step_to_the_worker_which_trains_its_job_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A status read between the worker's last step and its wait does not advance the pipeline: the finished
    # step stays running until the worker's next cycle collects it, so the worker keeps polling and trains it.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    wait = LocalTrainingWorkers.wait
    waits = 0
    read_ready: list[bool] = []

    def wait_after_a_status_read(
        self: LocalTrainingWorkers, scenario: str, component: str | None, ready: Event
    ) -> bool:
        nonlocal waits
        waits += 1
        if waits == 2:
            # The worker ran its first step, which found the step running; no record wakes it again.
            ready.clear()
            step_finished.set()
            read_ready.append(dispatcher.training_status.build()["scenarios"][scenario]["job_data_ready"])
        return wait(self, scenario, component, ready)

    monkeypatch.setattr(LocalTrainingWorkers, "wait", wait_after_a_status_read)
    dispatcher, step_finished, training_component = background_step_dispatcher(tmp_path)
    try:
        dispatcher.lifecycle.registry.get_or_create("generated", allow_implicit_creation=True)
        assert_trains_the_generated_task(training_component)
        assert read_ready == [False]
    finally:
        dispatcher.close()


class MountedPolicy(RecipeLoader):
    """Loads ``TestPolicyRecipe``, which trains without a request, for each mounted recipe."""

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        return TestPolicyRecipe()


@pytest.mark.integration
def test_an_item_start_whose_recipe_cannot_get_the_training_leaves_no_scenario(tmp_path: Path) -> None:
    component = ImportingComponent(tmp_path / "exported")
    data = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(tmp_path / "task-files"))
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(component, component.inference, data_store=data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records", data=data),
        coordination=memory_coordination(),
        recipes=MountedPolicy(),
    ).start()
    recipe = {"implementation": "tests.support.policy_recipe:TestPolicyRecipe", "config": {}}
    files = tmp_path / "start"
    files.mkdir()
    (files / "config.json").write_text("{}")
    (files / "model.safetensors").write_bytes(b"start")
    content = {"source_uri": files.as_uri(), "kind": "model", "component": None}
    item = {"id": "start", "content": content, "metadata": {"kind": "artifact"}}

    async def run() -> None:
        imports = ArtifactImports(ArtifactSources.from_setting(()), tmp_path / "imports")
        async with TestClient(TestServer(create_app(dispatcher, artifact_imports=imports))) as client:
            assert (await client.post("/reef/namespaces/acme/data", json={"items": [item]})).status == 201
            start = {"owner": "acme", "artifact_id": "start", "recipe": recipe}
            created = await client.post("/reef/scenarios", json={"name": "math", **start})
            assert created.status == 201 and (await created.json())["recipe"] == recipe, await created.text()
            refused = await client.post("/reef/scenarios", json={"name": "code", **start})
            assert refused.status == 400 and "already bound to scenario 'math'" in await refused.text()
            assert [row["scenario"] for row in dispatcher.scenarios.list()] == ["math"]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
