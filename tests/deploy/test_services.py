"""``reef serve --service``: each process runs the workers of its own services on the shared store."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import Mock, patch

import hypothesis
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.files import DirectoryFiles
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import ArtifactSources, DirectorySource
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api import app as service_app
from reef.control.api.app import get_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.data_transfer import ArchiveWriters
from reef.control.operations.scenario_files import artifact_directory
from reef.control.recipe.rounds.loop import RoundActivation, RoundLoop
from reef.control.recipe.rounds.worker import RoundTrialWorker
from reef.control.scenario.live_objects import LiveObjects, close_runtimes, scenario_components
from reef.control.trainers.job_loop import JobLoopState
from reef.control.training_requests import TrainingRequestQueue
from reef.control.workers.data_sync import DataSyncWorker
from reef.control.workers.scenario_deletes import DeletedScenarioFollower
from reef.control.workers.served_models import ServedModelsPublisher
from reef.control.workers.store_changes import ROUNDS_PER_READ, TRAINING_WAKE_QUEUES, StoreChanges, StoreChangesWatcher
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import DeployConfigError
from reef.core.http.auth import create_authentication_middleware, evaluation_token_for
from reef.core.http.web import add_public_route
from reef.core.serving import ServedArtifact
from reef.core.snapshot import RootSource
from reef.core.training_jobs import JobStatus
from reef.core.training_request import TrainingRequest
from reef.core.work.inference import (
    SERVE_KIND_CONTRACT,
    SERVING_KIND,
    SERVING_QUEUE,
    ServePayload,
    ServeRequest,
    ServeResult,
)
from reef.core.work.queue import NewWork
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.core.work.training import ANSWER_READ_KEY, ASKED_AT_KEY, CHECKS_QUEUE, JOBS_QUEUE
from reef.core.work.training_requests import REQUEST_KIND_PREFIX, TRAINING_REQUESTS_QUEUE
from reef.data.app import create_data_app
from reef.data.worker import DataJob, DataWorker
from reef.deploy.cli import build_serve_parser
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server import services as service_apps
from reef.deploy.server import startup as assembly
from reef.deploy.server.services import build_service_app
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.workers import SERVICE_NAMES, QueueWorker, ServiceWorker, service_names
from reef.inference.engine_groups import AdapterGroupsRuntime
from reef.protocol.training.job_data import JobData
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.coordination.store import Coordination, open_coordination
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import JobCheckPendingError, SnapshotStart, TrainingArtifactLayout
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.service.job_queue import JobQueueComponent
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from reef.train.tinker_backend.facts import TinkerFacts
from reef.train.tinker_backend.launch import TinkerComponentFactory
from tests.support.artifact_versions import ImportingComponent
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import runtime
from tests.support.job_queue import ACCEPT_ALL, StepComponent, queued_step, registered_backends
from tests.support.polling import async_wait_until, became_true, wait_until
from tests.support.runtime_stubs import (
    VERSION_FILE,
    DeclaredFacts,
    StubInferenceRuntime,
    StubTrainingComponent,
    live_objects,
)
from tests.support.training_deployment import LocalFacts, LocalServingFactory, facts_component_factory
from tests.support.trajectories import policy_trajectory

MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"
TOKEN = "service-token"
import signal

from reef.control.assembly import assemble_dispatcher
from reef.protocol.base import ReefError
from tests.support.job_data import job_data_ref


def settings(tmp_path: Path) -> ServiceSettings:
    return ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={"module": MEMORY_BACKEND, "config": {"label": "memory"}},
        tokens=(TOKEN,),
    )


def worker_types(tmp_path: Path, components: frozenset[str]) -> set[type]:
    dispatcher = assembly.build_dispatcher(settings(tmp_path), environ={}, components=components)
    try:
        assert dispatcher.services.names == components
        workers = dispatcher.workers.snapshot()
        types = {type(worker) for worker in workers}
        assert len(types) == len(workers)
        return types
    finally:
        dispatcher.close()


@pytest.mark.property
def test_worker_ownership_for_combined_and_split_deployments_matches_the_selected_services(tmp_path: Path) -> None:
    control = {ServedModelsPublisher, StoreChangesWatcher, EndedWorkSweeper, DataSyncWorker, RoundLoop}
    evaluation = {EvaluationRolloutWorker, TaskTemplateWorker, RoundTrialWorker}
    # All nonempty combinations of the three services that contribute these workers.
    for mask in range(1, 8):
        names = frozenset(name for bit, name in enumerate(("control", "data", "evaluation")) if mask & (1 << bit))
        expected: set[type] = set(control) if "control" in names else {DeletedScenarioFollower}
        if "data" in names:
            expected.add(DataWorker)
        if "evaluation" in names:
            expected.update(evaluation)
        assert worker_types(tmp_path / str(mask), names) == expected
    with pytest.raises(ValueError, match="unknown services"):
        service_names({"control", "router"})
    with pytest.raises(ValueError, match="one or more"):
        service_names(frozenset())
    with pytest.raises(ValueError, match="has no harness section, so it has no harness service"):
        build_service_app("harness", settings(tmp_path))
    assert worker_types(tmp_path, frozenset(SERVICE_NAMES)) == control | evaluation | {DataWorker}


@pytest.mark.integration
@pytest.mark.parametrize("failing_step", ["with_service_connections", "harness_components"])
def test_refused_initialization_closes_the_store_and_runtime_and_allows_a_clean_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    class ClosingRuntime(StubInferenceRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.shut_down = False

        def shutdown(self) -> None:
            self.shut_down = True
            super().shutdown()

    coordination = memory_coordination()
    closed: list[str] = []
    close_coordination = coordination.close

    def record_close() -> None:
        closed.append("coordination")
        close_coordination()

    def refuse(*args: object, **kwargs: object) -> None:
        raise ValueError("the setting is refused")

    deployment_runtime = ClosingRuntime()
    with monkeypatch.context() as failing:
        failing.setattr(coordination, "close", record_close)
        failing.setattr(assembly, "open_service_coordination", lambda settings: coordination)
        failing.setattr(
            assembly,
            "deployment_objects",
            lambda settings, env, *, runs_training: LiveObjects(runtime=deployment_runtime),
        )
        failing.setattr(assembly, failing_step, refuse)

        with pytest.raises(ValueError, match="the setting is refused"):
            assembly.build_dispatcher(settings(tmp_path), environ={})
    assert closed == ["coordination"]
    assert deployment_runtime.shut_down
    with closing(assembly.build_dispatcher(settings(tmp_path), environ={})) as retry:
        assert not retry.lifecycle.local_workers.closed.is_set()
    assert retry.lifecycle.local_workers.closed.is_set() and closed == ["coordination"]


def test_a_failed_admission_close_still_shuts_the_runtime_down() -> None:
    class FailingAdmission(StubInferenceRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.shut_down = False

        def close_admission(self) -> None:
            raise RuntimeError("admission close failed")

        def shutdown(self) -> None:
            self.shut_down = True
            super().shutdown()

    runtime = FailingAdmission()
    errors = close_runtimes((), LiveObjects(runtime=runtime).runtime_lifecycle)
    assert [str(error) for error in errors.errors] == ["admission close failed"]
    assert runtime.shut_down


def test_the_training_service_runs_queued_jobs_without_opening_scenario_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    # The training service runs no job of a scenario that has no registration in the shared artifact store.
    config = replace(
        settings(tmp_path),
        task_file_dir=str(tmp_path / "task-files"),
        artifact_backend="git_lfs",
        artifact_repository=str(tmp_path / "artifacts.git"),
    )
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.json").write_text("{}")
    control_config = replace(config, artifact_work_dir=str(tmp_path / "control-work"))
    backend = assembly.build_artifact_backend(control_config)("math")
    backend.register(Artifact.local(root), metadata={})
    component = StubTrainingComponent(tmp_path / "checkpoints")
    deployment = LiveObjects(training=component)
    monkeypatch.setattr(service_apps, "deployment_objects", lambda settings, environ, runs_training: deployment)
    trajectory = policy_trajectory("sample", (1, 2), (1,), (-0.1,), 1.0, artifact_id="v1")
    coordination = assembly.open_service_coordination(config)
    view = JobQueueComponent(component.facts, coordination.work_queue)
    job = TrainingJob(
        "one",
        component.facts.name,
        component.base_start,
        job_data_ref(JobData("data", (trajectory,))),
        {},
        scenario="math",
    )
    # Control only asks: the job enters the queue after the training service checked it.
    with pytest.raises(JobCheckPendingError):
        view.submit(job)
    assert coordination.work_queue.read(JOBS_QUEUE, "one") is None

    async def run() -> None:
        app = build_service_app("training", config, environ={})
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/healthz")).status == 200

            def submitted() -> bool:
                with suppress(JobCheckPendingError):
                    view.submit(job)
                return coordination.work_queue.read(JOBS_QUEUE, "one") is not None

            await async_wait_until(submitted, message="the training service did not check the job")
            await async_wait_until(
                lambda: view.status("one").state == "finished", message="the training service did not finish its job"
            )
            # The service stored the checkpoint's files in the artifact store, and names that content.
            (checkpoint,) = view.status("one").checkpoints
            assert checkpoint.content and checkpoint.artifact_path is None
            assert (backend.contents.materialize(checkpoint.content) / VERSION_FILE).read_text() == "w1"
            assert coordination.control_lease.current() is None
            assert not Path(config.task_file_dir).exists()
        assert component.closed

    try:
        asyncio.run(run())
    finally:
        coordination.close()


@pytest.mark.parametrize("failure_stage", ["thread", "worker"])
def test_a_training_worker_start_failure_closes_its_component_and_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    component = StubTrainingComponent()
    deployment = LiveObjects(training=component)
    coordination = memory_coordination()
    monkeypatch.setattr(service_apps, "deployment_objects", lambda settings, environ, runs_training: deployment)
    monkeypatch.setattr(service_apps, "open_service_coordination", lambda settings: coordination)
    threads: list[Thread | None] = []
    start = TrainingJobWorker.start
    failure = RuntimeError("worker startup failed")

    def fail_start(worker: TrainingJobWorker) -> None:
        start(worker)
        threads.append(worker.thread)
        raise failure

    def fail_thread_start(thread: Thread) -> None:
        threads.append(thread)
        raise failure

    if failure_stage == "thread":
        monkeypatch.setattr(Thread, "start", fail_thread_start)
    else:
        monkeypatch.setattr(TrainingJobWorker, "start", fail_start)
    with pytest.raises(RuntimeError) as raised:
        build_service_app("training", settings(tmp_path), environ={})
    assert raised.value is failure
    assert component.closed
    assert all(thread is not None and not thread.is_alive() for thread in threads)
    with pytest.raises(ReefError, match="closed"):
        coordination.work_queue.items(JOBS_QUEUE)


@hypothesis.settings(max_examples=12, deadline=None)
@given(job_dead=st.booleans(), check_dead=st.booleans(), stopping=st.booleans())
@hypothesis.example(job_dead=True, check_dead=False, stopping=False)
def test_training_health_says_whether_its_workers_run(job_dead: bool, check_dead: bool, stopping: bool) -> None:
    """A process whose job or check worker ended by itself takes no more work, so ``/healthz`` answers 503. A worker
    that was told to stop is healthy, so a probe does not interrupt a stop."""
    workers: list[QueueWorker] = []

    def observe(worker_type: type[QueueWorker]) -> Callable[[QueueWorker], None]:
        start = worker_type.start

        def observed(worker: QueueWorker) -> None:
            workers.append(worker)
            start(worker)

        return observed

    async def health() -> tuple[int, dict[str, object]]:
        app = build_service_app("training", settings(Path(directory)), environ={})
        async with TestClient(TestServer(app)) as client:
            for worker, dead in zip(workers, (job_dead, check_dead), strict=True):
                if dead:
                    # End the thread as an error outside its handlers would: the worker was not told to stop.
                    worker.begin_stop()
                    assert worker.thread is not None
                    await asyncio.to_thread(worker.thread.join, 20)
                    if not stopping:
                        worker.stopped.clear()
            answer = await client.get("/healthz")
            return answer.status, await answer.json()

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        deployment = LiveObjects(training=StubTrainingComponent())
        monkeypatch.setattr(service_apps, "deployment_objects", lambda settings, environ, runs_training: deployment)
        for worker_type in (TrainingJobWorker, TrainingCheckWorker):
            monkeypatch.setattr(worker_type, "start", observe(worker_type))
        status, body = asyncio.run(health())
    is_healthy = stopping or not (job_dead or check_dead)
    assert status == (200 if is_healthy else 503)
    assert body["ok"] is is_healthy
    assert len(body["workers"]) == 2


@hypothesis.settings(max_examples=12, deadline=None)
@given(tokens=st.lists(st.text("abcxyz019-", min_size=1, max_size=12), max_size=3, unique=True))
@example(tokens=[])
@example(tokens=["secret"])
def test_harness_jobs_of_the_training_service_call_inference_with_the_evaluation_token(tokens: list[str]) -> None:
    """The key that a harness job gets opens the evaluation routes of the inference service, for any token list."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        assert harness_call_status(Path(directory), monkeypatch, tuple(tokens)) == 200


def harness_call_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokens: tuple[str, ...]) -> int:
    """The status of an evaluation call with the key that the training service gives its harness jobs."""
    # The deployment declares weights (a training backend) and a harness (a harness section).
    config = replace(
        settings(tmp_path),
        tokens=tokens,
        served_url="http://reef-inference:8000",
        training_backend="tests.support.training_deployment:LocalDeployment",
        harness_settings={},
    )
    # The training service builds the harness training component from the harness section, after the live
    # objects have the served endpoint.
    # No job trains the weights: each component keeps its own directory.
    deployment = LiveObjects(runtime=runtime(), training=DeclaredFacts(name="weights"))
    monkeypatch.setattr(service_apps, "deployment_objects", lambda settings, environ, runs_training: deployment)
    bindings = []
    start = TrainingJobWorker.start

    def observe_start(worker: TrainingJobWorker) -> None:
        component = worker.component
        assert isinstance(component, HarnessTrainingComponent)
        bindings.append(component.models.served("math"))
        start(worker)

    monkeypatch.setattr(TrainingJobWorker, "start", observe_start)

    async def run() -> None:
        async with TestClient(TestServer(build_service_app("training", config, environ={}))) as client:
            assert (await client.get("/healthz")).status == 200

    asyncio.run(run())
    assert len(bindings) == 1
    assert bindings[0].base_url == "http://reef-inference:8000/reef/scenarios/math/components/harness/evaluation"
    evaluation_token = evaluation_token_for(tokens)
    assert bindings[0].api_key == evaluation_token
    middleware = create_authentication_middleware(tokens, evaluation_tokens=evaluation_token)
    path = bindings[0].base_url.removeprefix("http://reef-inference:8000") + "/v1/chat/completions"

    async def call_status() -> int:
        async def answer(request: web.Request) -> web.Response:
            return web.Response()

        app = web.Application(middlewares=[middleware])
        add_public_route(app, "inference.post_component_evaluation", answer)
        headers = {} if bindings[0].api_key is None else {"Authorization": f"Bearer {bindings[0].api_key}"}
        async with TestClient(TestServer(app)) as client:
            return (await client.post(path, headers=headers)).status

    return asyncio.run(call_status())


def test_the_process_that_trains_reads_the_key_of_the_multimodal_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(
        settings(tmp_path),
        upstream_url="http://127.0.0.1:9",
        harness_settings={"state_dir": str(tmp_path / "state"), "multimodal": {"api-key-env": "MM_KEY"}},
    )
    keys: list[str | None] = []
    start = TrainingJobWorker.start

    def observe_start(worker: TrainingJobWorker) -> None:
        component = worker.component
        assert isinstance(component, HarnessTrainingComponent)
        keys.append(None if component.multimodal is None else component.multimodal.api_key)
        start(worker)

    monkeypatch.setattr(TrainingJobWorker, "start", observe_start)

    async def run() -> None:
        async with TestClient(TestServer(build_service_app("training", config, environ={"MM_KEY": "sk-mm"}))):
            pass

    asyncio.run(run())
    missing = r"harness\.multimodal\.api-key-env names MM_KEY, which has no value"
    with pytest.raises(ValueError, match=missing):
        build_service_app("training", config, environ={})
    # The one-process layout runs the training service too; the other services start without the variable.
    dispatcher = assembly.build_dispatcher(config, environ={"MM_KEY": "sk-mm"})
    dispatcher.close()
    assert keys == ["sk-mm", "sk-mm"]
    with pytest.raises(ValueError, match=missing):
        assembly.build_dispatcher(config, environ={})
    assembly.build_dispatcher(config, environ={}, components=frozenset(SERVICE_NAMES) - {"training"}).close()


@pytest.mark.parametrize("service", ["training", "control"])
def test_a_store_that_does_not_close_after_a_failed_start_keeps_the_error_of_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, service: str
) -> None:
    startup_error = RuntimeError("the queue transport is not configured")
    module = {"training": service_apps, "control": assembly}[service]
    closes: list[Callable[[], None]] = []

    def fail_configuration(coordination: Coordination, environ: Mapping[str, str], **kwargs: object) -> None:
        closes.append(coordination.close)

        def fail_close() -> None:
            raise OSError("the coordination store did not close")

        monkeypatch.setattr(coordination, "close", fail_close)
        raise startup_error

    monkeypatch.setattr(module, "configure_queue_transport", fail_configuration)
    config = replace(settings(tmp_path), training_backend="tests.support.training_deployment:LocalDeployment")
    try:
        with pytest.raises(RuntimeError) as raised:
            if service == "training":
                build_service_app("training", config, environ={})
            else:
                assembly.build_dispatcher(config, environ={}, components=frozenset({"control"}))
        assert raised.value is startup_error
        logged = [record.exc_info[1] for record in caplog.records if record.exc_info]
        assert [str(error) for error in logged] == ["the coordination store did not close"]
    finally:
        for close in closes:
            close()


@pytest.mark.parametrize("failure_stage", ["jobs", "start"])
@pytest.mark.parametrize("stop_fails", [False, True])
def test_failed_assembly_stops_workers_before_closing_their_stores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_stage: str,
    stop_fails: bool,
) -> None:
    config = settings(tmp_path)
    startup_error = RuntimeError("data worker assembly failed")
    dispatchers: list[Dispatcher] = []
    workers: list[ServiceWorker] = []
    threads: list[Thread] = []
    closed_with_running_workers: list[bool] = []
    data_jobs = assembly.data_jobs
    start_data_worker = DataWorker.start
    stop_watcher = StoreChangesWatcher.stop

    def observe_jobs(dispatcher: Dispatcher, sources: ArtifactSources, writers: ArchiveWriters) -> tuple[DataJob, ...]:
        dispatchers.append(dispatcher)
        workers.extend(dispatcher.workers.snapshot())
        publisher = dispatcher.lifecycle.publisher
        assert publisher is not None and publisher.thread is None
        close_storage = dispatcher.storage.close

        def close() -> None:
            closed_with_running_workers.append(any(thread.is_alive() for thread in threads))
            close_storage()

        monkeypatch.setattr(dispatcher.storage, "close", close)
        if failure_stage == "jobs":
            raise startup_error
        return data_jobs(dispatcher, sources, writers)

    def fail_start(worker: DataWorker) -> None:
        workers.append(worker)
        publisher = dispatchers[0].lifecycle.publisher
        assert publisher is not None and publisher.thread is not None
        threads.append(publisher.thread)
        start_data_worker(worker)
        assert worker.thread is not None
        threads.append(worker.thread)
        raise startup_error

    def fail_stop(watcher: StoreChangesWatcher) -> None:
        stop_watcher(watcher)
        raise RuntimeError("store watcher cleanup failed")

    monkeypatch.setattr(assembly, "data_jobs", observe_jobs)
    monkeypatch.setattr(DataWorker, "start", fail_start)
    if stop_fails:
        monkeypatch.setattr(StoreChangesWatcher, "stop", fail_stop)
    try:
        with pytest.raises(RuntimeError) as raised:
            assembly.build_dispatcher(config, environ={}, components=frozenset({"control", "data"}))
        assert raised.value is startup_error
        assert ("store watcher cleanup failed" in caplog.text) == stop_fails
        assert closed_with_running_workers == [False]
        assert all(not thread.is_alive() for thread in threads)
        coordination = assembly.open_service_coordination(config)
        try:
            assert coordination.control_lease.acquire("replacement-control") is not None
        finally:
            coordination.close()
    finally:
        # Also reap leaked workers when the regression runs against the old implementation.
        monkeypatch.setattr(StoreChangesWatcher, "stop", stop_watcher)
        for worker in reversed(workers):
            with suppress(Exception):
                worker.stop()
        for dispatcher in dispatchers:
            with suppress(Exception):
                dispatcher.close()


class Changes(StoreChanges):
    """Record scenario names in notification order for one watcher.

    The list starts empty. ``wake_training`` appends the name of each requested wake to ``woken``.
    """

    def __init__(self) -> None:
        self.woken: list[str] = []

    def retry_owner_copies(self) -> None:
        return

    def wake_training(self, scenario: str) -> None:
        self.woken.append(scenario)


class RefusedActivation(RoundActivation):
    """The activation of a round loop that decides nothing: each call is an error of the test."""

    def activate_round_artifact(
        self, scenario: str, artifact_id: str, component: str | None, replaces: str | None
    ) -> None:
        raise AssertionError(f"no round of {scenario} was decided")


@pytest.mark.property
@hypothesis.settings(max_examples=5, deadline=None)
@given(st.integers(1, 5), st.lists(st.booleans(), min_size=1, max_size=6))
@hypothesis.example(1, [False, True])
def test_cross_service_changes_wake_only_the_right_consumer_once_per_checkpoint_or_completed_trial(
    checkpoints: int, outcomes: list[bool]
) -> None:
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        registry = Mock(loaded_scenarios=lambda: ())
        changes = Changes()
        round_loop = RoundLoop(registry, queue, None, RefusedActivation())
        watcher = StoreChangesWatcher(registry, queue, changes, round_loop)

        watcher.run_round()
        assert changes.woken == []
        # A training request that another process queued wakes control once.
        TrainingRequestQueue(queue).of("math").file(TrainingRequest("train", "", "", id="one"))
        watcher.run_round()
        watcher.run_round()
        assert changes.woken == ["math"]
        changes.woken.clear()

        # A job that a worker takes changes nothing to commit; its checkpoint and its end each wake control.
        queue.append(NewWork(JOBS_QUEUE, "job-1", "math", "job:stub"))
        job = queue.take(JOBS_QUEUE, "training-1", ["job:stub"])
        assert job is not None
        watcher.run_round()
        assert changes.woken == []
        for step in range(checkpoints):
            queue.append_progress(JOBS_QUEUE, job.id, "training-1", {"step": step}, number=step)
            watcher.run_round()
            watcher.run_round()
            assert changes.woken == ["math"] * (step + 1)
        queue.finish(JOBS_QUEUE, job.id, "training-1", {"state": "finished", "metrics": {}})
        watcher.run_round()
        assert changes.woken == ["math"] * (checkpoints + 1)
        changes.woken.clear()

        # The answer of a job check wakes control until control read it. Control's own changes to the item do not.
        queue.append(NewWork(CHECKS_QUEUE, "job:1", "math", "check:stub"))
        queue.write_metadata(CHECKS_QUEUE, "job:1", ASKED_AT_KEY, 1.0)
        watcher.run_round()
        assert changes.woken == []
        queue.take(CHECKS_QUEUE, "training-1", ["check:stub"])
        queue.finish(CHECKS_QUEUE, "job:1", "training-1", {})
        watcher.run_round()
        assert changes.woken == ["math"]
        queue.write_metadata(CHECKS_QUEUE, "job:1", ANSWER_READ_KEY, True)
        queue.write_metadata(CHECKS_QUEUE, "job:1", ASKED_AT_KEY, 2.0)
        watcher.run_round()
        assert changes.woken == ["math"]
        changes.woken.clear()
        for index, success in enumerate(outcomes):
            name = f"round-{index}"
            result = RoundTrialResult(None if success else "the sandbox did not start")
            queue.append(NewWork(RECIPE_ROUNDS_QUEUE, name, "math", RECIPE_ROUND_KIND))
            queue.take(RECIPE_ROUNDS_QUEUE, "evaluation-1", [RECIPE_ROUND_KIND])
            watcher.run_round()
            assert not round_loop.woken.is_set()
            queue.finish(RECIPE_ROUNDS_QUEUE, name, "evaluation-1", result.to_json())
            watcher.run_round()
            assert round_loop.woken.is_set() is (result.error is None)
            round_loop.woken.clear()
            watcher.run_round()
            assert not round_loop.woken.is_set()
        assert changes.woken == []

        # Only a serving request that published routes wakes training.
        payload = ServePayload(ServeRequest("a", ArtifactSelection({"weights": "a"}), (), {}, {}))
        for name, routes in (("superseded", {}), ("published", {"active": ServedArtifact("a", "http://engine", "m")})):
            queue.append(SERVE_KIND_CONTRACT.new_work(SERVING_QUEUE, name, "math", SERVING_KIND, payload))
            serving = queue.take(SERVING_QUEUE, "inference", [SERVING_KIND])
            assert serving is not None
            queue.finish(SERVING_QUEUE, serving.id, "inference", ServeResult(routes).to_json())
            watcher.run_round()
            assert changes.woken == (["math"] if routes else [])

            watcher.run_round()
            assert changes.woken == (["math"] if routes else [])


@pytest.mark.integration
@pytest.mark.parametrize("failed_queue", [CHECKS_QUEUE, RECIPE_ROUNDS_QUEUE])
def test_failed_reads_resume_at_the_right_page_without_delaying_or_repeating_other_wakes(
    monkeypatch: pytest.MonkeyPatch, failed_queue: str
) -> None:
    # An idle trainer waits for these wakes alone. The workers that wait for a job check or a round also poll.
    registry = Mock(loaded_scenarios=lambda: ())
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queue.append(NewWork(TRAINING_REQUESTS_QUEUE, "one", "math", REQUEST_KIND_PREFIX + "math"))
        payload = ServePayload(ServeRequest("a", ArtifactSelection({"weights": "a"}), (), {}, {}))
        queue.append(SERVE_KIND_CONTRACT.new_work(SERVING_QUEUE, "published", "code", SERVING_KIND, payload))
        serving = queue.take(SERVING_QUEUE, "inference", [SERVING_KIND])
        routes = {"active": ServedArtifact("a", "http://engine", "m")}
        assert serving is not None
        queue.finish(SERVING_QUEUE, serving.id, "inference", ServeResult(routes).to_json())
        queue.append(NewWork(CHECKS_QUEUE, "job:1", "check", "check:stub"))
        queue.take(CHECKS_QUEUE, "training-1", ["check:stub"])
        queue.finish(CHECKS_QUEUE, "job:1", "training-1", {})
        round_count = 2 * ROUNDS_PER_READ + 1
        for number in range(round_count):
            queue.append(NewWork(RECIPE_ROUNDS_QUEUE, f"round-{number}", "math", RECIPE_ROUND_KIND))
            queue.take(RECIPE_ROUNDS_QUEUE, "evaluation-1", [RECIPE_ROUND_KIND])
            queue.finish(RECIPE_ROUNDS_QUEUE, f"round-{number}", "evaluation-1", RoundTrialResult(None).to_json())
        read_counts: list[int] = []
        read_changes = queue.read_changes
        store_fails = True

        def failing(name, after_sequence, **options):
            if store_fails and name == failed_queue:
                raise OSError("the store did not answer")
            items = read_changes(name, after_sequence, **options)
            if name == RECIPE_ROUNDS_QUEUE:
                read_counts.append(len(items))
            return items

        monkeypatch.setattr(queue, "read_changes", failing)
        changes = Changes()
        round_loop = RoundLoop(registry, queue, None, RefusedActivation())
        watcher = StoreChangesWatcher(registry, queue, changes, round_loop)
        with pytest.raises(OSError):
            watcher.run_round()
        assert changes.woken[:2] == ["math", "code"] and not round_loop.woken.is_set()
        # The next round after the store recovers reads what the failed read held back, once.
        store_fails = False
        watcher.run_round()
        assert changes.woken == ["math", "code", "check"] and round_loop.woken.is_set()
        for count in (ROUNDS_PER_READ, 1, 0):
            round_loop.woken.clear()
            watcher.run_round()
            assert read_counts[-1] == count
            assert round_loop.woken.is_set() == bool(count)
        assert read_counts == [ROUNDS_PER_READ, ROUNDS_PER_READ, 1, 0]
        assert changes.woken == ["math", "code", "check"]


@pytest.mark.integration
def test_inference_initializes_one_lazy_backend_and_sees_new_registrations_without_a_serving_worker(
    tmp_path: Path, monkeypatch
) -> None:
    deployment = settings(tmp_path)
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    backend = Mock(wraps=repository)
    build = Mock(return_value=backend)
    monkeypatch.setattr(service_apps, "build_artifact_backend", build)
    workers: list[object] = []
    monkeypatch.setattr(service_apps, "ServingWorker", lambda *args, **kwargs: workers.append((args, kwargs)))

    async def run() -> None:
        app = build_service_app("inference", deployment, environ={})
        assert workers == []
        build.assert_not_called()
        async with TestClient(TestServer(app)) as client:
            auth = {"Authorization": f"Bearer {TOKEN}"}
            assert (await client.get("/healthz")).status == 200
            assert (await client.post("/v1/chat/completions", json={})).status == 401
            assert (await client.post("/v1/chat/completions", headers=auth, json={})).status == 400
            missing = await client.post(
                "/v1/chat/completions", headers={**auth, "x-reef-scenario": "math"}, json={"model": "m"}
            )
            assert missing.status == 404
            missing = await client.get("/reef/scenarios/missing/inference/status", headers=auth)
            assert missing.status == 404
            assert (await missing.json())["error"]["code"] == "scenario_not_found"
            root = tmp_path / "root"
            root.mkdir()
            repository("math").register(Artifact.local(root), metadata={})
            known = await client.get("/reef/scenarios/math/inference/status", headers=auth)
            assert known.status == 200
            assert (await known.json())["state"] == "not_serving"
            build.assert_called_once_with(deployment)
            assert all(call.kwargs["fresh"] for call in backend.has_registration.call_args_list)
        lazy = service_apps.LazyRegisteredScenarios(deployment)
        assert build.call_count == 1
        assert lazy.has("math") and not lazy.has("missing")
        assert build.call_count == 2 and not workers

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("layout", "model_status", "report_status"),
    [("one process", 400, 400), ("control", 404, 400), ("inference", 400, 404), ("data", 404, 404)],
)
def test_http_routes_match_service_boundaries_for_model_report_and_data_requests(
    tmp_path: Path, layout: str, model_status: int, report_status: int
) -> None:
    # 400 is the route's answer to a body without a scenario; 404 is a route that the app does not serve.
    auth = {"Authorization": f"Bearer {TOKEN}"}
    config = settings(tmp_path)
    if layout == "one process":
        app = assembly.build_app(config, environ={})
    elif layout == "control":
        app = assembly.build_app(config, environ={}, components=frozenset({"control"}))
    else:
        app = build_service_app(layout, config)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/v1/chat/completions", headers=auth, json={})).status == model_status
            assert (await client.post("/reef/report", headers=auth, json={})).status == report_status
            if layout == "data":
                assert (await client.get("/reef/scenarios", headers=auth)).status == 200
                assert (await client.get("/reef/namespaces/o/data", headers=auth)).status == 200
                # Writes to a scenario and the trainer's buffer are control's.
                assert (await client.post("/reef/scenarios", headers=auth, json={"name": "s"})).status == 405
                assert (await client.get("/reef/scenarios/s/buffer", headers=auth)).status == 404
            elif layout == "control":
                assert (await client.get("/reef/namespaces/o/data", headers=auth)).status == 404
            assert (await client.get("/healthz")).status == 200

    asyncio.run(run())


def weight_settings(tmp_path: Path, training: dict, inference: dict | None = None) -> ServiceSettings:
    """The settings of a deployment that trains weights on the ``training`` section's backend, with its stores
    under ``tmp_path``."""
    raw = {"inference": inference or {}, "training": training}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    stores = settings(tmp_path)
    return replace(
        service_config_from_mapping(config),
        agent_record_dir=stores.agent_record_dir,
        artifact_work_dir=stores.artifact_work_dir,
        artifact_cache_dir=stores.artifact_cache_dir,
        artifact_backend=stores.artifact_backend,
        tokens=stores.tokens,
    )


@pytest.mark.integration
@pytest.mark.parametrize("service", sorted(set(SERVICE_NAMES) - {"training", "inference"}))
def test_services_can_restart_from_backend_facts_after_rejecting_training_and_control_can_move_the_start(
    tmp_path: Path, service: str
) -> None:
    # The factory of this deployment raises when it builds a component: only its facts work.
    deployment = weight_settings(tmp_path, {"backend": "tests.support.training_deployment:FactsOnlyDeployment"})
    with pytest.raises(AssertionError, match="builds no training component"):
        assembly.build_dispatcher(deployment, environ={}, components=frozenset({service, "training"}))
    if service != "control":
        with closing(assembly.build_dispatcher(deployment, environ={}, components=frozenset({service}))) as dispatcher:
            assert dispatcher.job_components == ()
            view = dispatcher.live.training_component
            assert isinstance(view, JobQueueComponent) and isinstance(view.facts, LocalFacts)
        return
    app = assembly.build_app(deployment, environ={}, components=frozenset({"control"}))
    auth = {"Authorization": f"Bearer {TOKEN}"}
    dispatcher = get_dispatcher(app)
    assert dispatcher.job_components == ()
    view = dispatcher.live.training_component
    assert isinstance(view, JobQueueComponent) and isinstance(view.facts, LocalFacts)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=auth, json={"name": "math"})
            assert created.status == 201, await created.text()
            # The root holds the default start that the facts write, and the trainer's start names that root.
            scenario = get_dispatcher(app).lifecycle.registry.get_or_create("math")
            assert scenario is not None
            default_start = JobLoopState.from_dict(scenario.trainer.state).start
            assert default_start is not None
            start = SnapshotStart.from_text(default_start)
            assert start == SnapshotStart(
                scenario.repository.start_artifact.revision, RootSource("default", inputs={"model": "stub"})
            )
            contract = await client.get("/reef/scenarios/math/contract", headers=auth)
            assert contract.status == 200 and (await contract.json())["parameters_schema"] == {}
            listed = await (await client.get("/reef/scenarios/math/artifacts", headers=auth)).json()
            [root] = listed["artifacts"]
            # A train-from asks the facts, records the start by name, and imports nothing in control.
            moved = await client.post(
                "/reef/scenarios/math/train-from", headers=auth, json={"artifact_id": root["artifact_id"]}
            )
            assert moved.status == 200, await moved.text()
            named_start = JobLoopState.from_dict(scenario.trainer.state).start
            assert named_start is not None
            named = SnapshotStart.from_text(named_start)
            assert named == SnapshotStart(scenario.repository.start_artifact.revision)
            assert (await client.get("/reef/scenarios/math/settings", headers=auth)).status == 200

    asyncio.run(run())


@pytest.mark.integration
def test_split_inference_activates_only_on_its_worker_and_reuses_the_route_between_pollers(
    tmp_path: Path, monkeypatch
) -> None:
    deployment = weight_settings(tmp_path, {"backend": "tests.support.training_deployment:FactsDeployment"})
    # The two processes reach the same artifact repository.
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    monkeypatch.setattr(service_apps, "build_artifact_backend", lambda settings: repository)
    runtimes: list[StubInferenceRuntime] = []
    build_runtime = LocalServingFactory.__call__

    def keep_runtime(factory, config, model_path, environ):
        # The deployment names no model, and the stub runtime serves one: the model of the facts' default start.
        runtimes.append(build_runtime(factory, config, model_path or "stub", environ))
        return runtimes[-1]

    monkeypatch.setattr(LocalServingFactory, "__call__", keep_runtime)
    control = assembly.build_dispatcher(deployment, environ={}, components=frozenset({"control"}))
    built_before = facts_component_factory.built

    async def run() -> None:
        app = build_service_app("inference", deployment, environ={})
        # The inference service built the runtime from the backend's facts, and no component.
        assert facts_component_factory.built == built_before
        control_runtime, inference_runtime = runtimes
        async with TestClient(TestServer(app)) as client:
            auth = {"Authorization": f"Bearer {TOKEN}"}
            path = "/reef/scenarios/math/inference/status"
            assert (await client.get(path, headers=auth)).status == 404
            requests = control.coordination.serving_requests
            assert requests.current_requests(["math"]) == {}
            created, _ = await asyncio.to_thread(control.lifecycle.create_scenario, "math")
            artifact_id = created.serving_artifact_id()
            deadline = asyncio.get_running_loop().time() + 20
            while True:
                status = await (await client.get("/reef/scenarios/math/inference/status", headers=auth)).json()
                if status["state"] == "ready":
                    break
                assert status["state"] in ("pending", "starting"), status
                assert asyncio.get_running_loop().time() < deadline, status
                await asyncio.sleep(0.05)
            assert status["artifact_id"] == artifact_id
            published = requests.current_request("math")
            assert published is not None
            publisher = control.lifecycle.publisher
            assert publisher is not None
            # A watcher can have taken its snapshot before creation. Its late publication is idempotent.
            await asyncio.to_thread(publisher.publish_in_round, created, None)
            assert requests.current_request("math") == published
            replies = await asyncio.gather(*(client.get(path, headers=auth) for _ in range(3)))
            for reply in replies:
                assert reply.status == 200 and (await reply.json())["artifact_id"] == artifact_id
        assert inference_runtime.activated_ids == [artifact_id]
        assert control_runtime.activated_ids == []
        assert facts_component_factory.built == built_before

    try:
        asyncio.run(run())
    finally:
        control.close()


@pytest.mark.property
@hypothesis.settings(max_examples=5, deadline=None)
@given(st.sampled_from([8, 16, 32]), st.integers(1, 4))
@hypothesis.example(16, 2)
def test_tinker_engines_load_external_weights_from_facts_while_local_components_resolve_references(
    rank: int, gpus: int
) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(folder)
        for name in ("TINKER_API_KEY", "REEF_REMOTE_CONTROL_TOKEN", "REEF_REMOTE_INFERENCE_TOKEN"):
            monkeypatch.setenv(name, "test-key")
        built: list[object] = []
        monkeypatch.setattr(TinkerComponentFactory, "__call__", lambda *arguments: built.append(arguments))
        training = {"backend": "tinker", "options": {"state-dir": str(tmp_path / "state"), "lora-rank": rank}}
        inference = {"backend": "sglang", "num-gpus": gpus, "remote": {"url": "https://gpu.example"}}
        deployment = weight_settings(tmp_path, training, inference)
        from reef.deploy.server import startup_objects

        live = startup_objects.deployment_objects(deployment, {}, runs_training=False)
        try:
            assert built == [] and live.training_component is None
            assert isinstance(live.training_facts, TinkerFacts)
            assert live.training_facts.lora_rank == rank and deployment.inference_num_gpus == gpus
            # Tinker's snapshots hold no weight files, so the engines load what the deployment's weights plugin fetches.
            assert isinstance(live.runtime, AdapterGroupsRuntime)
            weights = scenario_components(live).components["weights"]
            assert weights.loaded and isinstance(weights.layout, TrainingArtifactLayout)
            assert not weights.layout.resolves_references
            # The facts refuse files that are no Tinker artifact; nothing here asks the training service.
            assert weights.layout.backend is live.training_facts
            with pytest.raises(ValueError, match="a Tinker artifact holds"):
                weights.layout.check(DirectoryFiles(tmp_path))
            root = tmp_path / "base"
            root.mkdir()
            foreign = replace(live.training_facts, lora_rank=rank + 1)
            for name, text in foreign.model_start("tiny").files.items():
                (root / name).write_text(text)
            with pytest.raises(ValueError, match="lora_rank"):
                weights.layout.check(DirectoryFiles(root))
            for name, text in live.training_facts.model_start("tiny").files.items():
                (root / name).write_text(text)
            weights.layout.check(DirectoryFiles(root))
        finally:
            assert live.runtime is not None
            live.runtime.shutdown()
        assert not built
    component = StubTrainingComponent()
    with_component = LiveObjects(training=component)
    assert with_component.training_component is component and with_component.training_facts is component.facts
    assert with_component.job_components() == (component,)
    facts = LocalFacts()
    facts_alone = LiveObjects(training=facts)
    assert facts_alone.training_component is None and facts_alone.training_facts is facts
    assert facts_alone.job_components() == ()
    with pytest.raises(TypeError, match="training must be a TrainingComponent or TrainingBackendFacts"):
        LiveObjects(training=json.loads("{}"))
    with pytest.raises(DeployConfigError, match="inference runtime"):
        scenario_components(LiveObjects(training=LocalFacts()))
    from_facts = scenario_components(LiveObjects(runtime=runtime(), training=LocalFacts()))
    from_component = scenario_components(live_objects())
    assert from_facts.loaded_component == from_component.loaded_component == "weights"
    assert from_facts.components["weights"].kind == from_component.components["weights"].kind
    # Full weights resolve a reference in both.
    for exposed in (from_facts, from_component):
        layout = exposed.components["weights"].layout
        assert layout is not None and layout.resolves_references


@pytest.mark.integration
@pytest.mark.parametrize("split", [False, True], ids=["combined", "evaluation"])
def test_the_first_shutdown_hook_starts_the_rollout_deadline_and_cleanup_retires_the_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: bool
) -> None:
    built: list[Dispatcher] = []

    def build_dispatcher(*args, **kwargs) -> Dispatcher:
        dispatcher = assembly.build_dispatcher(*args, **kwargs)
        built.append(dispatcher)
        return dispatcher

    monkeypatch.setattr(service_apps, "build_dispatcher", build_dispatcher)
    config = replace(settings(tmp_path), evaluation_on_stop="finish", evaluation_finish_timeout_s=600.0)
    if split:
        app = build_service_app("evaluation", config)
        [dispatcher] = built
    else:
        app = assembly.build_app(config, environ={})
        dispatcher = get_dispatcher(app)
    [worker] = [worker for worker in dispatcher.workers.snapshot() if isinstance(worker, EvaluationRolloutWorker)]
    assert (worker.on_stop, worker.finish_timeout_s) == ("finish", 600.0)
    at_shutdown: list[bool] = []

    async def observe(app) -> None:
        # The service's own shutdown hook ran first: the worker takes no new rollout, and its timer runs.
        timer = worker.cancel_timer
        at_shutdown.append(worker.stopped.is_set() and timer is not None and timer.is_alive())

    app.on_shutdown.insert(1, observe)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/healthz")).status == 200

    asyncio.run(run())
    assert at_shutdown == [True]
    # The cleanup stopped the worker and its timer, though the timeout had not ended.
    assert worker.cancel_timer is None and not worker.rollouts_cancelled.is_set()
    assert dispatcher.workers.snapshot() == ()


@pytest.mark.property
def test_reef_serve_names_one_service_with_service() -> None:
    from reef.execution.workers import SERVICE_NAMES

    parser = build_serve_parser()
    assert "evaluation" in SERVICE_NAMES
    for name in SERVICE_NAMES:
        assert parser.parse_args(["--service", name]).service == name
    assert parser.parse_args([]).service is None
    with pytest.raises(SystemExit):
        parser.parse_args(["--service", "router"])


def _control_and_data(tmp_path: Path) -> tuple[Dispatcher, Dispatcher]:
    """The control dispatcher and the data dispatcher of one deployment: they share its artifact repository, its
    scenario storage and its coordination store."""
    component = ImportingComponent(tmp_path / "checkpoints")
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def dispatcher(components: frozenset[str]) -> Dispatcher:
        return assemble_dispatcher(
            repository,
            live=live_objects(component, component.inference),
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=open_coordination("sqlite", agent_record_dir=str(tmp_path), record_database_url=None),
            components=components,
        ).start()

    return dispatcher(frozenset({"control"})), dispatcher(frozenset({"data"}))


def _import_weights(control: Dispatcher, tmp_path: Path, content: bytes = b"w9") -> str:
    """Control's commit of an imported weights artifact to scenario ``math``; the artifact ID."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(content)
    directory = tmp_path / "store"
    directory.mkdir()
    imported = control.artifacts.import_artifact(
        "math",
        DirectorySource(weights, source_version="", link=False),
        None,
        source={"uri": weights.as_uri(), "version": ""},
        directory=directory,
    )
    return imported.artifact_id


@pytest.mark.property
@hypothesis.settings(max_examples=4, deadline=None)
@given(st.binary(min_size=1, max_size=16), st.booleans(), st.integers(1, 3))
@hypothesis.example(b"w9", False, 2)
@hypothesis.example(b"w9", True, 2)
def test_waiting_reads_retry_failed_worker_and_repository_startup_and_observe_deletion_or_the_new_commit(
    content: bytes, delete: bool, attempts: int
) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(folder)
        control, data = _control_and_data(tmp_path)
        try:
            control.lifecycle.create_scenario("math")
            assert data.artifacts.serving_artifacts("math") is not None
            _listed(data)
            artifact_id = _import_weights(control, tmp_path, content)

            class UnavailableWorker(Thread):
                def start(self) -> None:
                    raise RuntimeError("cannot start worker")

            with monkeypatch.context() as patch:
                patch.setattr("reef.control.scenario.access.Thread", UnavailableWorker)
                for _ in range(attempts):
                    with (
                        pytest.raises(RuntimeError, match="cannot start worker"),
                        data.lifecycle.access.locked("math", wait_for_newest_commit=False),
                    ):
                        pytest.fail("the read reused a load that never started")
            factory = data.lifecycle.registry.factory
            load_or_create = factory.load_or_create
            failures = [OSError("the repository is not reachable")]

            def failing_load(scenario: str, start=None):
                if failures:
                    raise failures.pop()
                if delete:
                    control.lifecycle.delete_scenario(scenario)
                return load_or_create(scenario, start)

            monkeypatch.setattr(factory, "load_or_create", failing_load)
            with pytest.raises(OSError, match="not reachable"):
                data.artifacts.serving_artifacts("math")
            if delete:
                assert data.artifacts.serving_artifacts("math") is None
                assert not control.scenarios.has("math")
            else:
                assert artifact_id in {row["artifact_id"] for row in data.artifacts.list_artifacts("math")}
                assert data.artifacts.serving_artifacts("math") is not None
        finally:
            data.close()
            control.close()


@hypothesis.settings(max_examples=5, deadline=None)
@hypothesis.example(b"w9")
@given(st.binary(min_size=1, max_size=32))
def test_a_reader_that_straddles_the_scenario_swap_reuses_the_completed_load(content):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        control, data = _control_and_data(root)
        release = threading.Event()
        try:
            control.lifecycle.registry.get_or_create("math")
            _listed(data)
            artifact = _import_weights(control, root, content)
            access = data.lifecycle.access
            factory = access.registry.factory
            original = factory.load_or_create

            def load(scenario):
                assert release.wait(10)
                return original(scenario)

            with (
                patch.object(factory, "load_or_create", side_effect=load) as reload,
                access.locked("math", wait_for_newest_commit=False) as previous,
            ):
                with access.lock:
                    pending = access.loads["math"]
                history = previous.store.history

                def finish_during_read():
                    records = history()
                    release.set()
                    pending.result(timeout=10)
                    return records

                # The second reader already holds the old instance when the first load swaps it out.
                with patch.object(previous.store, "history", finish_during_read):
                    rows = data.artifacts.list_artifacts("math")
                assert artifact in {row["artifact_id"] for row in rows}
                assert reload.call_count == 1
            model = artifact_directory(data, "math", artifact, None) / "model.safetensors"
            assert model.read_bytes() == content
        finally:
            release.set()
            data.close()
            control.close()


def _listed(dispatcher: Dispatcher) -> tuple[dict[str, object], ...]:
    """The data service's artifact list. It loads the scenario on its first read."""
    dispatcher.lifecycle.registry.get_or_create("math")
    return dispatcher.artifacts.list_artifacts("math")


@pytest.mark.integration
def test_data_maintenance_uses_one_dedicated_thread_during_four_concurrent_http_requests(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(service_app, "DATA_STORE_MAINTENANCE_SECONDS", 0.01)
    dispatcher = assembly.build_dispatcher(settings(tmp_path), environ={}, components=frozenset({"data"}))
    maintenance_threads: list[int] = []
    monkeypatch.setattr(dispatcher.data.store, "maintain", lambda: maintenance_threads.append(threading.get_ident()))

    at_once = threading.Barrier(4)

    def route_work() -> int:
        # A thread waits here until all four calls run, so no thread runs two of them.
        at_once.wait(20)
        return threading.get_ident()

    async def thread_route(request: web.Request) -> web.Response:
        return web.json_response(await asyncio.to_thread(route_work))

    async def run() -> set[int]:
        app = create_data_app(dispatcher, tokens=(TOKEN,))
        app.router.add_get("/thread", thread_route)
        async with TestClient(TestServer(app)) as client:
            auth = {"Authorization": f"Bearer {TOKEN}"}
            responses = await asyncio.gather(*(client.get("/thread", headers=auth) for _ in range(4)))
            assert all(response.status == 200 for response in responses)
            route_threads = {await response.json() for response in responses}
            calls = len(maintenance_threads)
            while len(maintenance_threads) < calls + 8:
                await asyncio.sleep(0.01)
        return route_threads

    route_threads = asyncio.run(asyncio.wait_for(run(), timeout=30))
    assert len(route_threads) == 4
    assert len(set(maintenance_threads)) == 1 and not route_threads & set(maintenance_threads)


@pytest.mark.integration
def test_only_one_control_owns_the_lease_and_a_new_controller_can_start_after_shutdown(
    tmp_path: Path, monkeypatch
) -> None:
    def start() -> Dispatcher:
        coordination = open_coordination("sqlite", agent_record_dir=str(tmp_path), record_database_url=None)
        return assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=coordination).start()

    dispatcher = start()
    signals: list[int] = []
    monkeypatch.setattr(assembly.signal, "raise_signal", signals.append)
    try:
        with pytest.raises(ReefError, match="holds the control lease"):
            start()
        dispatcher.lifecycle.control_lease_lost()
        # An embedded dispatcher ends no process: it only says that the lease is lost.
        assert (
            dispatcher.lifecycle.lease_lost.is_set()
            and not dispatcher.lifecycle.local_workers.cycles_run()
            and signals == []
        )
        asyncio.run(assembly.EndOnLeaseLoss(dispatcher, poll_seconds=0.01).watch())
        assert signals == [signal.SIGTERM]
    finally:
        dispatcher.close()
    with closing(start()) as successor:
        assert not successor.lifecycle.lease_lost.is_set()
        assert signals == [signal.SIGTERM]


# Fixes: 7fec461c9, 7c3a516be
@pytest.mark.property
@hypothesis.settings(max_examples=5, deadline=None)
@hypothesis.example(b"w9", 2)
@given(st.binary(min_size=1, max_size=32), st.integers(1, 4))
def test_control_commit_reloads_once_for_all_readers_and_does_not_block_evaluation(content, readers):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        control, data = _control_and_data(root)
        try:
            control.lifecycle.registry.get_or_create("math")
            before = _listed(data)
            access = data.lifecycle.access
            with access.locked("math") as loaded:
                previous = loaded
            artifact = _import_weights(control, root, content)
            assert artifact not in {row["artifact_id"] for row in before}
            factory = data.lifecycle.registry.factory
            original = factory.load_or_create
            started, release = threading.Event(), threading.Event()

            def load(scenario, start=None):
                started.set()
                assert release.wait(15)
                return original(scenario, start)

            def evaluation_read():
                with access.locked("math", wait_for_newest_commit=False) as current:
                    return current

            with (
                patch.object(factory, "load_or_create", side_effect=load) as reload,
                ThreadPoolExecutor(readers + 1) as pool,
            ):
                requests = [pool.submit(data.artifacts.list_artifacts, "math") for _ in range(readers)]
                try:
                    assert started.wait(10)
                    assert pool.submit(data.evaluation_reads.summaries_json, "math").result(timeout=5) == []
                    assert pool.submit(evaluation_read).result(timeout=5) is previous
                    assert not any(request.done() for request in requests)
                finally:
                    release.set()
                for request in requests:
                    assert artifact in {row["artifact_id"] for row in request.result(timeout=10)}
                assert became_true(lambda: previous._closed)
                assert artifact in {row["artifact_id"] for row in _listed(data)}
                assert reload.call_count == 1 and reload.call_args.args[0] == "math"
                assert evaluation_read() is not previous
                model = artifact_directory(data, "math", artifact, None) / "model.safetensors"
                assert model.read_bytes() == content
        finally:
            data.close()
            control.close()


# Fixes: b7347d652
@pytest.mark.property
@hypothesis.settings(max_examples=5, deadline=None)
@given(
    st.binary(min_size=1, max_size=32),
    st.lists(st.sampled_from(["snapshot", "catalog", "selection"]), min_size=1, max_size=6),
)
def test_committed_snapshot_reads_never_take_the_preparation_lock(content, reads):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        control, data = _control_and_data(root)
        try:
            scenario = control.lifecycle.registry.get_or_create("math")
            artifact = _import_weights(control, root, content)
            queries = {
                "snapshot": lambda: scenario.artifact_snapshot(artifact),
                "catalog": scenario.artifact_catalog.artifact_rows,
                "selection": scenario.artifact_selection,
            }
            expected = {kind: read() for kind, read in queries.items()}
            assert artifact in {row["artifact_id"] for row in expected["catalog"]}
            # Training holds the operation lock throughout preparation, including calls to a remote trainer.
            with ThreadPoolExecutor(3) as pool, scenario.commits.lock:
                pending = [(kind, pool.submit(queries[kind])) for kind in [*queries, *reads]]
                for kind, request in pending:
                    assert request.result(timeout=5) == expected[kind]
            assert {kind: read() for kind, read in queries.items()} == expected
        finally:
            data.close()
            control.close()


# Fixes: 6af7583b8
@hypothesis.settings(max_examples=6, deadline=None)
@given(st.integers(1, 3), st.booleans())
def test_failed_assembly_releases_the_lease_before_each_retry(count, after_start):
    with TemporaryDirectory() as temporary:
        config = settings(Path(temporary))
        threads = []
        real_start = DataWorker.start

        def fail(worker):
            if after_start:
                real_start(worker)
                threads.append(worker.thread)
            raise RuntimeError("start refused")

        with patch.object(DataWorker, "start", fail):
            for i in range(count):
                with pytest.raises(RuntimeError, match="start refused"):
                    assembly.build_dispatcher(config, environ={}, components=frozenset({"control", "data"}))
                assert all(t is not None and not t.is_alive() for t in threads)
                coordination = assembly.open_service_coordination(config)
                try:
                    lease = coordination.control_lease.acquire(f"successor-{i}")
                    assert lease is not None
                    assert coordination.control_lease.release(f"successor-{i}")
                finally:
                    coordination.close()


@pytest.mark.integration
def test_inference_app_wires_serving_priority_listener_before_starting_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone ``InferenceApp.build`` attaches ``ServingPriorityListener`` to the replica before starting the
    worker."""
    runtime = StubInferenceRuntime()
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(
        service_apps, "deployment_objects", lambda cfg, env, *, runs_training: LiveObjects(runtime=runtime)
    )
    monkeypatch.setattr(service_apps, "build_artifact_backend", lambda _: repository)
    captured: list[tuple[object, bool]] = []
    original_replica = service_apps.deployment_replica

    def recording_replica(*args, **kwargs):
        on_starting = kwargs.get("on_starting")
        started = (
            isinstance(on_starting, service_apps.ServingPriorityListener) and on_starting.worker.thread is not None
        )
        captured.append((on_starting, started))
        return original_replica(*args, **kwargs)

    monkeypatch.setattr(service_apps, "deployment_replica", recording_replica)
    prioritized: list[str] = []
    monkeypatch.setattr(
        service_apps.ServingWorker,
        "prioritize_scenario",
        lambda self, scenario: prioritized.append(scenario),
    )

    async def run() -> None:
        app = build_service_app("inference", settings(tmp_path), environ={})
        async with TestClient(TestServer(app)):
            assert len(captured) == 1
            listener, started_before_replica = captured[0]
            assert not started_before_replica
            assert isinstance(listener, service_apps.ServingPriorityListener)
            worker = listener.worker.thread
            assert worker is not None and worker.is_alive()
            listener.scenario_starting("late")
            assert prioritized == ["late"]
        assert not worker.is_alive()

    asyncio.run(run())


@pytest.mark.integration
def test_a_checkpoint_reaches_control_when_it_is_stored_and_waits_for_no_interval(tmp_path: Path) -> None:
    """Both workers would look again only after a minute."""
    woken = threading.Event()

    class WaitingWatcher(StoreChangesWatcher):
        """Tells for which announcements it read the queues when it starts to wait."""

        read: Mapping[str, int] | None = None

        def wait_for_round(self) -> None:
            self.read = self.seen
            super().wait_for_round()

        def waits(self) -> bool:
            """Whether it read the queues after every announcement so far, so only another one wakes it."""
            return self.read == queue.arrivals.counts(TRAINING_WAKE_QUEUES)

    class WokenChanges(Changes):
        def wake_training(self, scenario: str) -> None:
            woken.set()

    class LateSteps(StepComponent):
        """Saves its checkpoints after both workers looked and wait, and ends the job only after ``released``."""

        looked, released = threading.Event(), threading.Event()

        def status(self, job_id: str) -> JobStatus:
            status = super().status(job_id)
            self.looked.set()
            return status

        def run(self, job: TrainingJob, directory: Path) -> Mapping[str, object]:
            assert self.looked.wait(20)
            wait_until(watcher.waits)
            result = super().run(job, directory)
            assert self.released.wait(40)
            return result

    with closing(memory_coordination(lease_seconds=300)) as coordination:
        queue = coordination.work_queue
        round_loop = RoundLoop(Mock(loaded_scenarios=lambda: ()), queue, None, RefusedActivation())
        watcher = WaitingWatcher(round_loop.registry, queue, WokenChanges(), round_loop, interval_seconds=60)
        worker = TrainingJobWorker(
            LateSteps(tmp_path / "jobs"),
            queue,
            SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files")),
            registered_backends(tmp_path / "artifacts"),
            checks=ACCEPT_ALL,
            worker_id="training-1",
            poll_seconds=60,
        )
        watcher.start()
        worker.start()
        try:
            queue.append(queued_step())
            assert woken.wait(20)
            (item,) = queue.items(JOBS_QUEUE)
            assert item.progress
            assert item.state == "running"
        finally:
            LateSteps.released.set()
            watcher.stop()
            worker.stop()
