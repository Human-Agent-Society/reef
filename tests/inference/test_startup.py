"""Inference startup runs independently of control and reports the selected artifact's result."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.artifact_backend_plugin import TestArtifactBackend
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.polling import wait_until
from tests.support.queue_transport import expire_lease
from tests.support.runtime_stubs import (
    DeclaredFacts,
    RunningEngines,
    StubInferenceRuntime,
    StubTrainingComponent,
    live_objects,
)
from tests.support.serving import Engines, publish_loaded, take_inference_owner

from reef.artifact.artifact import Artifact
from reef.artifact.backend import RepositoryBackend
from reef.artifact.components import ComponentSpec, TextFileTree
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.live_objects import LiveObjects, close_runtimes
from reef.control.scenario.registration import ModelStart
from reef.control.workers import serving
from reef.control.workers.serving import ServingWorker
from reef.core.errors import ScenarioDeletedError
from reef.core.http.wire import ARTIFACT_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, candidate_item_id, rollout_item_id
from reef.core.work.inference import (
    INFERENCE_OWNER_QUEUE,
    REDEPLOY,
    REPLACED,
    SERVE_ARTIFACT_KIND,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    ScenarioModel,
    ScheduledStop,
)
from reef.core.work.queue import NewWork
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.startup_status import RegisteredScenarios
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_clients import DeploymentEngineClients
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engine_groups import EngineGroupLauncher, EngineGroupsRuntime, GroupBinding, engine_group_name
from reef.inference.http import InferenceProxyRuntime
from reef.inference.lifecycle import RuntimeLifecycle
from reef.inference.null import NullInferenceRuntime
from reef.inference.serving import FullWeightServingRuntime, OpenedEngines
from reef.inference.startup import StartupFailedError, StartupStoppedError, redeploying, report_startup, stopping
from reef.inference.types import InferenceOwnerLostError, InferenceStream, RuntimeContractError
from reef.protocol.base import MessageError
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

STATUS = "/reef/scenarios/math/inference/status"
CHAT = {"model": "reef", "messages": [{"role": "user", "content": "hello"}]}


def full(number: int) -> str:
    """The name of the full-weight engine group ``number`` of the test model."""
    return engine_group_name("full", number, "test-model")


class PausedRuntime(StubInferenceRuntime):
    """A named engine whose activation waits for the test to release it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.fail_start = False
        self.opens = 0
        self.shutdowns = 0
        self.stops = []
        self.binding_known = True

    def open(self) -> None:
        self.opens += 1

    def shutdown(self) -> None:
        self.shutdowns += 1

    def stop_serving(self, served) -> None:
        assert self.opens > 0
        self.stops.append(served)

    def activate_checkpoint(self, artifact, *, scenario=None):
        report_startup("prepare", "Deploying the engine")
        report_startup("start", "Waiting for a GPU", estimate_seconds=300.0)
        self.entered.set()
        if not self.release.wait(120):
            raise TimeoutError("the test did not release startup")
        if self.fail_start:
            raise ValueError("the selected model cannot load")
        result = super().activate_checkpoint(artifact, scenario=scenario)
        self.binding_known = True
        return result

    def served_artifact(self, artifact_id, scenario):
        if not self.binding_known:
            return None
        return super().served_artifact(artifact_id, scenario)

    def served_model_name(self, scenario: str) -> str:
        return "test-model"


class Answer(InferenceHandler):
    async def inference(self, artifact, path, payload):
        return {"choices": [{"message": {"content": "ready"}}]}


@pytest.mark.integration
def test_one_lease_opens_once_and_only_its_owner_can_close():
    runtime = PausedRuntime()
    owner = RuntimeLifecycle(runtime)
    stopped, lost = threading.Event(), threading.Event()
    barrier = threading.Barrier(2)

    def start():
        barrier.wait(timeout=60)
        return owner.open(7, stopped, lost)

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [pool.submit(start) for _ in range(2)]
        assert sorted(attempt.result() for attempt in attempts) == [False, True]
    owner.shutdown(6)
    owner.shutdown()
    assert runtime.opens == 1 and runtime.shutdowns == 0
    owner.shutdown(7)
    owner.shutdown(7)
    assert runtime.shutdowns == 1


def test_service_copies_close_each_runtime_once():
    first = PausedRuntime()
    second = PausedRuntime()
    live = LiveObjects(runtime=first)
    shared = replace(live)
    replacement = replace(live, runtime=second)

    for service in (shared, live, replacement):
        assert close_runtimes((), service.runtime_lifecycle).errors == []
    assert first.shutdowns == second.shutdowns == 1


@pytest.fixture
def startup(tmp_path):
    runtime = PausedRuntime()
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=storage,
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    inference = build_inference_app(
        coordination, storage, FixedEngineClients(Answer()), tokens=None, scenarios=RegisteredScenarios(backends)
    )
    try:
        yield control, worker, runtime, inference
    finally:
        runtime.release.set()
        worker.stop()
        control.close()


@pytest.mark.integration
@pytest.mark.parametrize("lost_binding", [False, True])
def test_cached_activation_is_reused_only_while_the_runtime_still_has_its_route(startup, lost_binding):
    control, worker, runtime = startup[:3]
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    item = control.coordination.serving_requests.current_request("math")
    assert item.state == "finished"
    runtime.entered.clear()
    runtime.binding_known = not lost_binding

    # A serving-config or alias update can select the same artifact again.
    result = worker.run_item(item, threading.Event())
    assert runtime.entered.is_set() is lost_binding
    assert result["active"]["artifact_id"] == item.payload["artifact_id"]


class HeldOpens(TestArtifactBackend):
    """Builds in-memory backends. The open of the scenario ``held`` waits for ``release`` at ``step``: "build" while
    the factory builds its backend, "fetch" while the backend reads the current snapshot. ``started`` is set once it
    waits. ``fetches`` counts the reads of the current snapshot by scenario."""

    def __init__(self, step: str) -> None:
        super().__init__()
        self.step = step
        self.started, self.release = threading.Event(), threading.Event()
        self.fetches: Counter[str] = Counter()

    def wait_at(self, step: str, scenario: str) -> None:
        if (step, scenario) == (self.step, "held"):
            self.started.set()
            assert self.release.wait(60)

    def build_backend(self, scenario: str) -> RepositoryBackend:
        self.wait_at("build", scenario)
        factory = self

        class Backend(InMemoryRepositoryBackend):
            def current(self) -> SnapshotRef:
                factory.fetches[scenario] += 1
                factory.wait_at("fetch", scenario)
                return SnapshotRef("root", None)

        return Backend(scenario)


@pytest.mark.integration
@pytest.mark.parametrize("step", ["build", "fetch"])
def test_the_open_of_one_scenarios_repository_holds_up_no_other_scenario(startup, step):
    worker = startup[1]
    worker.backends = backends = HeldOpens(step)
    with ThreadPoolExecutor(3) as pool:
        waiting = [pool.submit(worker.repository, "held")]
        try:
            assert backends.started.wait(60)
            # A second slot asks for the scenario that opens.
            waiting.append(pool.submit(worker.repository, "held"))
            other = pool.submit(worker.repository, "other").result(60)
            assert pool.submit(worker.repository, "other").result(60) is other
            assert not any(call.done() for call in waiting)
        finally:
            backends.release.set()
        opened = [call.result(60) for call in waiting]
    # Both slots have the one repository that the worker keeps, after one read of the snapshot.
    assert opened == [worker.repository("held")] * 2 and other is not opened[0]
    assert backends.fetches == {"held": 1, "other": 1}
    # The factory dropped the backend of a deleted scenario, so the worker opens the new one.
    backends.archive_registration("other")
    assert worker.repository("other") is not other and worker.repository("held") is opened[0]


@pytest.mark.integration
def test_an_activation_that_leaves_no_weight_binding_fails_despite_an_endpoint_model(startup, monkeypatch):
    control, worker, runtime = startup[:3]
    # The activation returns, but the runtime holds no weight binding for the artifact afterwards.
    monkeypatch.setattr(runtime, "served_artifact", lambda artifact_id, scenario: None)
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    while worker.run_once():
        pass
    routes = control.coordination.served_models
    failed = control.coordination.serving_requests.current_request("math")
    assert runtime.activated and runtime.endpoint_model_name("math") == "test-model"
    assert failed.state == "failed" and "provides no route for the selected artifact" in failed.error
    assert routes.read_scenario("math") == {}


@pytest.mark.integration
@pytest.mark.parametrize("with_harness", [False, True])
def test_full_weight_worker_restores_its_component_after_a_failed_load_and_takeover(tmp_path, with_harness):
    class AttachedEngines(RunningEngines):
        """Attach to the same backend and signal ``checked_twice`` after two healthy ticks."""

        def __init__(self, backend):
            super().__init__(backend)
            self.checks = 0
            self.checked_twice = threading.Event()

        def open(self):
            return OpenedEngines(self.backend, attached=True)

        def check_health(self):
            self.checks += 1
            if self.checks >= 2:
                self.checked_twice.set()

    class WaitingRuntime(FullWeightServingRuntime):
        """A full-weight runtime whose activation waits for ``release`` after signaling ``activating``."""

        def __init__(self, engines):
            super().__init__(engines, Answer(), model_path="test-model", health_interval_s=0.01)
            self.activating = threading.Event()
            self.release = threading.Event()

        def activate_checkpoint(self, artifact, *, scenario=None):
            self.activating.set()
            if not self.release.wait(60):
                raise TimeoutError("the test did not release activation")
            return super().activate_checkpoint(artifact, scenario=scenario)

    engines = Engines()
    runtime = FullWeightServingRuntime(RunningEngines(engines), Answer(), model_path="test-model")
    # Control and inference hold the facts of the training backend, and no training component. A composite's
    # deployment also declares a harness, which no job trains.
    live = LiveObjects(
        runtime=runtime,
        training=StubTrainingComponent().facts,
        harness=DeclaredFacts(ComponentSpec(files=TextFileTree()), name="harness") if with_harness else None,
    )
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    try:
        control.lifecycle.create_scenario("math")
        assert worker.run_once()
        item = coordination.serving_requests.current_request("math")
        assert item.state == "finished"
        selected = item.payload["selection"]["weights"]
        assert item.payload["artifact_id"] == runtime.served_artifact_id == selected
        original_path = engines.loads()[-1][-1]

        candidate = tmp_path / "failed-candidate"
        candidate.mkdir()
        engines.misreport = "unexpected-load"
        with pytest.raises(RuntimeContractError):
            runtime.activate_checkpoint(
                Artifact(SnapshotRef("candidate", None), None, local_path=candidate, artifact_id="artifact:candidate")
            )
        assert runtime.served_artifact(selected, "math") is None

        # The worker cached this selection before the failed load. It must still restore the weights.
        engines.misreport = None
        result = worker.run_item(item, threading.Event())
        assert engines.loads()[-1][-1] == original_path
        assert engines.events[-1] == "resume"
        assert result["active"]["artifact_id"] == selected
        assert runtime.served_artifact(selected, "math") is not None

        worker.stop()
        engines.events.clear()
        attached = AttachedEngines(engines)
        restarted = WaitingRuntime(attached)
        worker = ServingWorker(
            replace(live, runtime=restarted),
            backends,
            coordination,
            worker_id="restarted-inference",
            local_artifact_dir=tmp_path / "restarted-inference",
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            started = executor.submit(worker.run_once)
            try:
                assert restarted.activating.wait(60)
                assert attached.checked_twice.wait(60)
                assert restarted.recovery_pending
                assert "pause" in engines.events and "resume" not in engines.events
                assert coordination.served_models.read_scenario("math") == {}
            finally:
                restarted.release.set()
            assert started.result(timeout=60)
        assert engines.events[-1] == "resume"
        assert coordination.served_models.read_scenario("math")["active"].artifact_id == selected
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
@pytest.mark.parametrize("fails", [False, True])
def test_slow_start_reports_its_result_without_blocking_control(startup, fails, caplog):
    control, worker, runtime, inference_app = startup
    runtime.fail_start = fails
    caplog.set_level(logging.WARNING, logger="reef.execution.workers")

    async def run() -> None:
        async with (
            TestClient(TestServer(create_app(control))) as control_client,
            TestClient(TestServer(inference_app)) as inference_client,
        ):
            created = await asyncio.wait_for(control_client.post("/reef/scenarios", json={"name": "math"}), 60)
            assert created.status == 201
            assert runtime.opens == 0 and not runtime.entered.is_set()
            pending = await (await inference_client.get(STATUS)).json()
            assert pending["state"] == "pending" and pending["error"] is None

            work = asyncio.create_task(asyncio.to_thread(worker.run_once))
            try:
                assert await asyncio.to_thread(runtime.entered.wait, 30)
                status = await (await inference_client.get(STATUS)).json()
                startup = status.pop("startup")
                assert status == {
                    **{key: value for key, value in pending.items() if key != "startup"},
                    "state": "starting",
                }
                # RFC #1283: the runtime's reports are the phases of this artifact's startup.
                prepare, start = startup["steps"]
                assert (prepare["phase"], prepare["detail"], start["phase"], start["detail"]) == (
                    "prepare",
                    "Deploying the engine",
                    "start",
                    "Waiting for a GPU",
                )
                assert prepare["ended_at"] == start["started_at"] and start["ended_at"] is None
                assert startup["estimate_seconds"] == 300.0
                settings = await asyncio.wait_for(control_client.get("/reef/scenarios/math/settings"), 60)
                assert settings.status == 200
                waiting = await inference_client.post(
                    "/v1/chat/completions", headers={"x-reef-scenario": "math"}, json=CHAT
                )
                assert waiting.status == 503 and waiting.headers["Retry-After"] == "30"
                assert (await waiting.json())["error"]["type"] == "inference_starting"
            finally:
                runtime.release.set()
                assert await asyncio.wait_for(work, 60)

            result = await (await inference_client.get(STATUS)).json()
            assert result["artifact_id"] == pending["artifact_id"]
            assert result["state"] == ("failed" if fails else "ready")
            assert (result["error"] is not None) == fails
            response = await inference_client.post(
                "/v1/chat/completions", headers={"x-reef-scenario": "math"}, json=CHAT
            )
            assert response.status == (503 if fails else 200)
            if fails:
                assert (await response.json())["error"]["type"] == "inference_start_failed"
                failed = control.coordination.serving_requests.current_request("math")
                warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
                assert warnings == [
                    f"work item serving/{failed.id} of scenario math failed: ValueError: the selected model cannot load"
                ]
            assert (await control_client.get("/reef/scenarios/math/settings")).status == 200
            assert runtime.opens == 1

    asyncio.run(run())


@pytest.mark.integration
def test_a_deleted_scenario_rejects_the_old_startup_result_and_its_id_is_not_created_again(startup):
    control, worker, runtime, inference_app = startup

    async def run() -> None:
        async with TestClient(TestServer(inference_app)) as client:
            control.lifecycle.create_scenario("math")
            work = asyncio.create_task(asyncio.to_thread(worker.run_once))
            try:
                assert await asyncio.to_thread(runtime.entered.wait, 30)
                await asyncio.wait_for(asyncio.to_thread(control.lifecycle.delete_scenario, "math"), 60)
                deleted = await client.get(STATUS)
                assert deleted.status == 404
                assert (await deleted.json())["error"]["code"] == "scenario_not_found"
                with pytest.raises(ScenarioDeletedError):
                    control.lifecycle.create_scenario("math")
            finally:
                runtime.release.set()
                assert await asyncio.wait_for(work, 60)

            assert control.coordination.served_models.read_scenario("math") == {}
            assert control.serving.published_routes("math") is None
            assert (await client.get(STATUS)).status == 404

    asyncio.run(run())


@pytest.mark.integration
def test_an_inference_worker_resumes_expired_startup_and_keeps_completed_work_ready(startup):
    control, worker, runtime, inference_app = startup
    assert control.serving.published_routes("math") is None
    control.lifecycle.create_scenario("math")
    assert control.serving.published_routes("math") == ()
    queue = control.coordination.work_queue
    previous_owner = take_inference_owner(queue, "previous-process")
    abandoned = queue.take(SERVING_QUEUE, "previous-process", [SERVING_KIND])
    assert abandoned is not None
    queue.start(SERVING_QUEUE, abandoned.id, "previous-process")
    expired = queue.maintenance.requeue_expired(now=abandoned.lease_expires_at + 1)
    recovered = {(item.queue, item.id): item.state for item in expired}
    assert recovered == {
        (INFERENCE_OWNER_QUEUE, previous_owner.id): "queued",
        (SERVING_QUEUE, abandoned.id): "queued",
    }
    runtime.release.set()

    async def run() -> None:
        async with TestClient(TestServer(inference_app)) as client:
            assert (await (await client.get(STATUS)).json())["state"] == "starting"
            assert await asyncio.to_thread(worker.run_once)
            ready = await (await client.get(STATUS)).json()
            assert ready["state"] == "ready"
            completed = control.coordination.serving_requests.current_request("math")
            assert completed.id == abandoned.id and completed.attempt_count == 2
            assert completed.result and control.serving.published_routes("math")
            with pytest.raises(WorkLeaseLostError):
                control.coordination.serving_requests.complete_request(
                    abandoned, "previous-process", {}, owner=previous_owner, serving_config={}, stop_delay_seconds=0
                )
            assert not await asyncio.to_thread(worker.run_once)
            assert await (await client.get(STATUS)).json() == ready
            assert runtime.opens == 1

    asyncio.run(run())


@pytest.mark.integration
def test_a_standby_recovers_completed_selections_after_the_owner_stops(startup, tmp_path):
    control, worker, runtime, inference_app = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    replacement = PausedRuntime()
    live = live_objects(StubTrainingComponent(tmp_path / "replacement"), replacement)
    standby = ServingWorker(live, worker.backends, control.coordination, worker_id="standby")

    async def run() -> None:
        async with TestClient(TestServer(inference_app)) as client:
            assert (await (await client.get(STATUS)).json())["state"] == "ready"
            assert not await asyncio.to_thread(standby.run_once)
            assert replacement.opens == 0
            worker.stop()
            assert runtime.shutdowns == 1
            work = asyncio.create_task(asyncio.to_thread(standby.run_once))
            try:
                assert await asyncio.to_thread(replacement.entered.wait, 30)
                assert (await (await client.get(STATUS)).json())["state"] == "starting"
                assert control.coordination.served_models.read_scenario("math") == {}
            finally:
                replacement.release.set()
                assert await asyncio.wait_for(work, 60)
            assert (await (await client.get(STATUS)).json())["state"] == "ready"
            assert replacement.opens == 1

    try:
        asyncio.run(run())
    finally:
        replacement.release.set()
        standby.stop()


@pytest.mark.integration
def test_a_new_owner_removes_the_routes_at_another_url_before_it_opens_its_runtime(startup, tmp_path, monkeypatch):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    routes = control.coordination.served_models
    assert {served.url for served in routes.read_scenario("math").values()} == {runtime.base_url}
    worker.stop()
    # A restart gives the engines of the new stack another port.
    replacement = StubInferenceRuntime("http://replacement-runtime")
    opening, opened = threading.Event(), threading.Event()

    def open_slowly():
        opening.set()
        assert opened.wait(60)

    monkeypatch.setattr(replacement, "open", open_slowly)
    live = live_objects(StubTrainingComponent(tmp_path / "replacement"), replacement)
    standby = ServingWorker(live, worker.backends, control.coordination, worker_id="standby")
    # As in production, the replica reaches a row at a URL that its runtime does not serve through a plain proxy.
    clients = DeploymentEngineClients(replacement, provider_key=None, timeout_seconds=5)
    inference_app = build_inference_app(control.coordination, control.storage, clients, tokens=None)

    async def run() -> None:
        async with TestClient(TestServer(inference_app)) as client:
            work = asyncio.create_task(asyncio.to_thread(standby.run_once))
            try:
                assert await asyncio.to_thread(opening.wait, 2)
                assert (await (await client.get(STATUS)).json())["state"] == "starting"
                waiting = await client.post("/v1/chat/completions", headers={"x-reef-scenario": "math"}, json=CHAT)
                assert waiting.status == 503 and waiting.headers["Retry-After"] == "30"
                assert (await waiting.json())["error"]["type"] == "inference_starting"
                assert routes.read_scenario("math") == {}
            finally:
                opened.set()
                assert await asyncio.wait_for(work, 60)
            assert {served.url for served in routes.read_scenario("math").values()} == {replacement.base_url}

    try:
        asyncio.run(run())
    finally:
        opened.set()
        standby.stop()


@pytest.mark.integration
@pytest.mark.parametrize("adopts", [True, False])
def test_a_new_owner_offers_its_runtime_only_the_routes_at_its_url(startup, tmp_path, monkeypatch, adopts):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    routes = control.coordination.served_models
    own = routes.read_scenario("math")["active"]
    # The selection also has a row under its artifact ID; move that row to another URL.
    foreign = replace(own, url="http://other-engine")
    routes.write(
        ScenarioModel("math", own.artifact_id), foreign, control_lease_number=control.lifecycle.publisher.lease_number
    )
    worker.stop()
    replacement = StubInferenceRuntime(runtime.base_url)
    during_open, offered, at_activation = [], [], []
    activate = replacement.activate_checkpoint

    def activate_checkpoint(artifact, *, scenario=None):
        at_activation.append(dict(routes.read_scenario("math")))
        return activate(artifact, scenario=scenario)

    monkeypatch.setattr(replacement, "open", lambda: during_open.append(dict(routes.read_scenario("math"))))
    monkeypatch.setattr(replacement, "adopt", lambda served: offered.append(served) or adopts)
    monkeypatch.setattr(replacement, "activate_checkpoint", activate_checkpoint)
    live = live_objects(StubTrainingComponent(tmp_path / "replacement"), replacement)
    standby = ServingWorker(live, worker.backends, control.coordination, worker_id="standby")
    try:
        assert standby.run_once()
    finally:
        standby.stop()
    # The route at another URL went before the open; the runtime got the other one after it.
    assert during_open == [{"active": own}] and offered == [own]
    # A route that the runtime did not take over went after the open.
    assert at_activation == [{"active": own} if adopts else {}]
    assert foreign in {stop.served for stop in routes.due_stops(float("inf"))}
    items = control.coordination.work_queue.items(SERVING_QUEUE, scenario="math", kind=SERVING_KIND)
    assert sum(item.metadata.get("recovery") is True for item in items) == 1


@pytest.mark.integration
def test_a_fresh_owner_opens_the_runtime_before_cleanup(startup, tmp_path):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    [served] = set(control.coordination.served_models.read_scenario("math").values())
    control.lifecycle.delete_scenario("math")
    control.coordination.served_models.schedule_stop(
        ScheduledStop(served, 0), control_lease_number=control.lifecycle.publisher.lease_number
    )
    worker.stop()
    replacement = PausedRuntime()
    live = live_objects(StubTrainingComponent(tmp_path / "replacement"), replacement)
    standby = ServingWorker(live, worker.backends, control.coordination, worker_id="standby")
    try:
        assert standby.run_once()
        assert replacement.opens == 1 and replacement.stops == [served]
    finally:
        standby.stop()


@pytest.mark.integration
def test_a_due_stop_runs_when_the_queue_time_goes_back_before_its_item_starts(startup, monkeypatch):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    [served] = set(control.coordination.served_models.read_scenario("math").values())
    control.lifecycle.delete_scenario("math")
    routes = control.coordination.served_models
    stop = ScheduledStop(served, time.time() - 1)
    routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
    append_many = worker.queue.append_many

    def append_and_go_back(works):
        appended = append_many(works)
        monkeypatch.setattr(worker.queue, "current_time", lambda: stop.stop_after - 1)
        return appended

    monkeypatch.setattr(worker.queue, "append_many", append_and_go_back)
    assert worker.run_once()
    assert runtime.stops == [served] and routes.due_stops(float("inf")) == ()


@pytest.mark.integration
def test_a_stop_item_whose_stop_after_is_no_number_fails_before_it_stops_an_engine(startup):
    # A stored true once equalled the due stop's 1.0: the worker stopped the engine and then failed the item.
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    [served] = set(control.coordination.served_models.read_scenario("math").values())
    control.lifecycle.delete_scenario("math")
    routes = control.coordination.served_models
    routes.schedule_stop(ScheduledStop(served, 1.0), control_lease_number=control.lifecycle.publisher.lease_number)
    pending = routes.due_stops(float("inf"))
    assert pending
    for index, value in enumerate((True, False, "1", None, [1], {"time": 1})):
        payload = {"served": served.to_json(), "stop_after": value}
        item = worker.queue.append(NewWork(SERVING_QUEUE, f"stop:bad-{index}", "serving", STOP_SERVING_KIND, payload))
        with pytest.raises(MessageError, match="stop_after must be a finite number"):
            worker.run_item(item, threading.Event())
        assert runtime.stops == []
        assert routes.due_stops(float("inf")) == pending


@pytest.mark.integration
def test_owner_lease_loss_stops_the_runtime_and_prevents_reacquisition(startup):
    control, worker, runtime, _ = startup
    # The owner renews its lease every third of it, so it sees the takeover within a second. A shorter lease can
    # expire on a loaded host before the owner starts its item, and the test then fails before the takeover.
    control.coordination.work_queue.lease_seconds = 3.0
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    owner = worker.owner
    assert owner is not None
    control.coordination.work_queue.cancel(owner.item.queue, owner.item.id, "test takeover")
    # The bound is for a loaded host; the wait ends when the owner sees the loss.
    assert owner.lease_lost.wait(30)
    owner.stop()
    assert runtime.shutdowns == 1 and worker.stopped.is_set()
    assert not worker.run_once()


@pytest.mark.integration
def test_a_late_slot_cannot_close_the_runtime_while_an_activation_drains(startup):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    with ThreadPoolExecutor(max_workers=1) as executor:
        active = executor.submit(worker.run_once)
        try:
            assert runtime.entered.wait(60)
            owner = worker.owner
            assert owner is not None
            worker.begin_stop()
            with pytest.raises(WorkLeaseLostError):
                owner.open_runtime()
            assert runtime.shutdowns == 0
        finally:
            runtime.release.set()
        active.result(timeout=60)
    worker.stop()
    assert runtime.shutdowns == 1


@pytest.mark.integration
def test_a_stalled_start_cannot_keep_renewing_after_the_worker_drain_deadline(startup, monkeypatch):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    worker.queue.lease_seconds = 3.0
    opening, resume, closed = threading.Event(), threading.Event(), threading.Event()

    def stalled_open():
        opening.set()
        assert resume.wait(15)

    monkeypatch.setattr(runtime, "open", stalled_open)
    monkeypatch.setattr(runtime, "shutdown", closed.set)
    worker.start()
    try:
        assert opening.wait(60)
        assert not worker.drain(0)
        owner = worker.owner
        assert owner is not None
        owner.thread.join(timeout=3)
        assert not owner.thread.is_alive()
        assert not closed.is_set()
        after_expiry = time.time() + worker.queue.lease_seconds + 1
        worker.queue.maintenance.requeue_expired(now=after_expiry)
        replacement = take_inference_owner(worker.queue, "replacement", now=after_expiry)
        assert replacement.changed_sequence > owner.item.changed_sequence
    finally:
        resume.set()
        worker.stop()
    assert closed.is_set()
    assert not control.coordination.served_models.read_scenario("math")


@pytest.mark.integration
def test_idle_lease_loss_closes_admission_before_the_first_open(startup):
    _, worker, runtime, _ = startup
    worker.queue.lease_seconds = 3.0
    worker.run_once()
    owner = worker.owner
    assert owner is not None
    worker.queue.cancel(owner.item.queue, owner.item.id, "test takeover")
    assert owner.lease_lost.wait(60)
    owner.stop()
    assert runtime.inference_admission_status["open"] is False
    assert runtime.opens == 0 and runtime.shutdowns == 0


@pytest.mark.integration
def test_dispatcher_retries_runtime_cleanup_while_renewing_the_claim(startup, monkeypatch):
    control, worker, runtime, _ = startup
    worker.queue.lease_seconds = 3.0
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    owner = worker.owner
    assert owner is not None
    shutdowns = []

    def shutdown():
        shutdowns.append(time.monotonic())
        claim = worker.queue.read(owner.item.queue, owner.item.id)
        wait_until(
            lambda: worker.queue.read(owner.item.queue, owner.item.id).lease_expires_at > claim.lease_expires_at,
            timeout_seconds=2.5,
            message="the owner stopped renewing during shutdown",
        )
        if len(shutdowns) == 1:
            raise OSError("cleanup interrupted")

    monkeypatch.setattr(runtime, "shutdown", shutdown)
    control.workers.add(worker)
    control.close()
    assert worker.owner is None
    assert len(shutdowns) == 2


@pytest.mark.integration
def test_failed_cleanup_leaves_the_claim_unfinished_for_a_later_stop(startup, monkeypatch):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    owner = worker.owner
    assert owner is not None

    def unavailable():
        raise OSError("engines unreachable")

    with monkeypatch.context() as failure:
        failure.setattr(runtime, "shutdown", unavailable)
        with pytest.raises(OSError, match="engines unreachable"):
            worker.stop()
    assert worker.queue.read(owner.item.queue, owner.item.id).state == "running"
    assert not owner.thread.is_alive()
    worker.stop()
    assert runtime.shutdowns == 1
    assert worker.queue.read(owner.item.queue, owner.item.id).state == "finished"


@pytest.mark.integration
def test_owner_loss_during_open_closes_the_started_runtime_before_any_activation(startup, monkeypatch):
    control, worker, runtime, _ = startup
    control.coordination.work_queue.lease_seconds = 3.0
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    events = []

    def open_during_takeover():
        owner = worker.owner
        assert owner is not None
        worker.queue.cancel(owner.item.queue, owner.item.id, "test takeover")
        assert worker.stopped.wait(30)
        events.append("opened")

    monkeypatch.setattr(runtime, "open", open_during_takeover)
    monkeypatch.setattr(runtime, "shutdown", lambda: events.append("shutdown"))
    assert worker.run_once()
    worker.stop()
    assert events == ["opened", "shutdown"]
    assert not control.coordination.served_models.read_scenario("math")


@pytest.mark.integration
def test_receiver_ownership_loss_preserves_the_selection_even_when_cleanup_is_fenced(startup, monkeypatch):
    control, worker, runtime = startup[:3]
    control.lifecycle.create_scenario("math")

    def fenced(*args, **kwargs):
        raise InferenceOwnerLostError("the receiver accepted another owner")

    monkeypatch.setattr(runtime, "activate_checkpoint", fenced)
    monkeypatch.setattr(runtime, "shutdown", fenced)
    assert worker.run_once()
    item = control.coordination.serving_requests.current_request("math")
    assert item.state == "running" and item.error is None
    assert item.attempt_count == 1
    assert worker.owner.lease_lost.is_set() and worker.stopped.is_set()
    assert not worker.run_once()
    worker.stop()
    assert worker.owner is None


@pytest.mark.integration
def test_an_owner_retries_recovery_before_opening_its_runtime(startup, monkeypatch):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    recover = worker.requests.recover_completed
    attempts = []

    def interrupted(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("coordination temporarily unavailable")
        return recover(*args, **kwargs)

    monkeypatch.setattr(worker.requests, "recover_completed", interrupted)
    with pytest.raises(OSError):
        worker.run_once()
    assert runtime.opens == 0
    assert worker.run_once()
    assert len(attempts) == 2 and runtime.opens == 1


@pytest.mark.integration
def test_a_stop_shuts_down_a_runtime_whose_open_failed(startup, monkeypatch):
    control, worker, runtime = startup[:3]
    control.lifecycle.create_scenario("math")

    def refuse_open():
        raise RuntimeError("one engine group did not open")

    monkeypatch.setattr(runtime, "open", refuse_open)
    assert worker.run_once()
    # The failed open can have started engines, so the stop shuts down the runtime that never opened.
    assert runtime.shutdowns == 0
    worker.stop()
    assert runtime.shutdowns == 1


@pytest.mark.integration
def test_an_idle_owner_releases_what_no_route_and_no_scheduled_stop_uses(startup, monkeypatch):
    control, worker, runtime = startup[:3]
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    [published] = set(control.coordination.served_models.read_scenario("math").values())
    retiring = ServedArtifact("retiring", "http://inference-runtime", "sampler:retiring")
    control.coordination.served_models.schedule_stop(
        ScheduledStop(retiring, time.time() + 3600), control_lease_number=control.lifecycle.publisher.lease_number
    )
    calls = []

    def release(retained):
        calls.append(set(retained))
        if len(calls) == 1:
            raise RuntimeError("the engines did not pause")

    monkeypatch.setattr(runtime, "release_unreferenced_artifacts", release)
    # A serving work ran. The next round keeps the published route and the stop that is due in an hour, and a
    # release that fails runs again in the round after it.
    with pytest.raises(RuntimeError, match="did not pause"):
        worker.run_once()
    worker.run_once()
    assert calls == [{published, retiring}, {published, retiring}]
    # No serving work ran since the release, so an idle round releases nothing again.
    worker.run_once()
    assert len(calls) == 2 and runtime.stops == []


@pytest.mark.integration
@pytest.mark.parametrize("stoppable", [2], indirect=True)
def test_multi_slot_serving_worker_releases_unreferenced_only_when_all_slots_are_idle(stoppable, monkeypatch):
    control, worker, runtime = stoppable
    control.lifecycle.create_scenario("math")
    control.lifecycle.create_scenario("code")
    calls = []
    monkeypatch.setattr(runtime, "release_unreferenced_artifacts", lambda retained: calls.append(set(retained)))

    # Take both items into the two slots; while either slot is running, release_unreferenced does not run.
    assert worker.run_once()
    assert runtime.entered.wait(30)
    assert worker.run_once()
    assert worker.has_running_work()
    assert calls == []

    # Release both items and wait for their threads to commit routes and finish.
    runtime.release.set()
    for thread in list(worker.item_threads):
        thread.join(30)
    assert not worker.has_running_work()

    # The next idle round releases unreferenced artifacts with both committed routes retained.
    assert not worker.run_once()
    expected = {
        *control.coordination.served_models.read_scenario("math").values(),
        *control.coordination.served_models.read_scenario("code").values(),
    }
    assert calls == [expected]
    # A subsequent idle round does not release again.
    assert not worker.run_once()
    assert len(calls) == 1


@pytest.mark.integration
def test_a_release_that_the_receiver_fences_stops_the_owner(startup, monkeypatch):
    control, worker, runtime = startup[:3]
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()

    def fenced(retained):
        raise InferenceOwnerLostError("the receiver accepted another owner")

    monkeypatch.setattr(runtime, "release_unreferenced_artifacts", fenced)
    with pytest.raises(WorkLeaseLostError, match="newer owner"):
        worker.run_once()
    assert worker.owner.lease_lost.is_set() and worker.stopped.is_set() and runtime.shutdowns == 1
    assert not worker.run_once()


@pytest.mark.integration
def test_an_offline_training_runtime_has_no_startup_request(tmp_path):
    runtime = NullInferenceRuntime()
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    coordination = memory_coordination()
    control = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=coordination,
        components=frozenset({"control"}),
    ).start()
    try:
        control.lifecycle.create_scenario("math")
        request = coordination.serving_requests.current_request("math")
        assert request is not None and not request.payload
        assert coordination.served_models.read_scenario("math") == {}
    finally:
        control.close()


@contextmanager
def served_scenarios(tmp_path, live, *scenarios, models=None):
    """Create ``scenarios`` on a control dispatcher over ``live``, each with its model of ``models``
    when that names one, and run an inference worker until no serving work is left; yield coordination, the record
    storage and an inference app that answers each route with ``Answer``."""
    models = models or {}
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=storage,
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    try:
        for scenario in scenarios:
            control.lifecycle.create_scenario(
                scenario, None if scenario not in models else ModelStart(models[scenario])
            )
        while worker.run_once():
            pass
        inference = build_inference_app(
            coordination, storage, FixedEngineClients(Answer()), tokens=None, scenarios=RegisteredScenarios(backends)
        )
        yield coordination, storage, inference
    finally:
        worker.stop()
        control.close()


def chat(app, scenario):
    """The status, headers and JSON body of one chat request to ``scenario`` through ``app``."""

    async def send():
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/v1/chat/completions", headers={"x-reef-scenario": scenario}, json=CHAT)
            return response.status, response.headers, await response.json()

    return asyncio.run(send())


@pytest.mark.integration
def test_a_proxy_routes_each_snapshot_without_weights_to_its_configured_model(tmp_path):
    """A record-only snapshot loads no weights, so it gets no activation: its route names the scenario's own selected
    artifact at the proxy's configured model. The proxy still binds no weights to any artifact."""
    runtime = InferenceProxyRuntime(base_url="http://provider.invalid", model_path="configured-model")
    live = LiveObjects(runtime=runtime)
    models = {"language": "provider/small"}
    with served_scenarios(tmp_path, live, "math", "code", "language", models=models) as (
        coordination,
        storage,
        inference,
    ):
        selected = {
            scenario: coordination.serving_requests.current_request(scenario).payload["artifact_id"]
            for scenario in ("math", "code", "language")
        }
        assert len(set(selected.values())) == 3
        for scenario, artifact_id in selected.items():
            assert coordination.serving_requests.current_request(scenario).payload.get("model") == models.get(scenario)
            route = ServedArtifact(artifact_id, "http://provider.invalid", models.get(scenario, "configured-model"))
            published = coordination.served_models.read_scenario(scenario)
            assert published["active"] == route and set(published.values()) == {route}
            assert runtime.served_artifact(artifact_id, scenario) is None
        assert runtime.served_artifact("an-arbitrary-artifact", "math") is None

        async def verify():
            async with TestClient(TestServer(inference)) as client:
                for scenario, artifact_id in selected.items():
                    response = await client.post(
                        "/v1/chat/completions", headers={"x-reef-scenario": scenario}, json=CHAT
                    )
                    await response.read()
                    status, headers = response.status, response.headers
                    assert (status, headers[ARTIFACT_HEADER]) == (200, artifact_id)
                    store = storage.open(scenario)
                    try:
                        [record] = store.records.replay(scenario)
                    finally:
                        store.close()
                    assert (record.agent_record_id, record.artifact_id) == (headers[RECORD_HEADER], artifact_id)

        asyncio.run(verify())


@pytest.mark.integration
def test_a_proxy_refuses_weights_even_with_a_configured_model(tmp_path):
    runtime = InferenceProxyRuntime(base_url="http://provider.invalid", model_path="configured-model")
    live = LiveObjects(runtime=runtime, training=StubTrainingComponent().facts)
    with served_scenarios(tmp_path, live, "math") as served:
        coordination, inference = served[0], served[2]
        failed = coordination.serving_requests.current_request("math")
        # The weights cannot load, and the configured model is no route for them.
        assert failed.state == "failed" and "an inference proxy loads no weights" in failed.error
        assert coordination.served_models.read_scenario("math") == {}
        answer = chat(inference, "math")
        assert (answer[0], answer[2]["error"]["type"]) == (503, "inference_start_failed")


@pytest.mark.integration
def test_a_weight_runtime_gives_no_route_to_a_snapshot_without_weights(tmp_path):
    runtime = FullWeightServingRuntime(RunningEngines(Engines()), Answer(), model_path="test-model")
    with served_scenarios(tmp_path, LiveObjects(runtime=runtime), "math") as served:
        coordination = served[0]
        failed = coordination.serving_requests.current_request("math")
        assert failed.state == "failed" and "provides no route for the selected artifact" in failed.error
        assert coordination.served_models.read_scenario("math") == {}
    assert runtime.endpoint_model_name("math") is None


class StoppableRuntime(PausedRuntime):
    """An engine whose start waits until the test releases it or the serving work must stop (RFC #1299)."""

    def __init__(self, slots: int = 1) -> None:
        super().__init__()
        self.slots = slots
        self.redeploys: list[bool] = []
        self.running = 0
        self.most_running = 0
        self.lock = threading.Lock()

    @property
    def serving_slots(self) -> int:
        return self.slots

    @property
    def shared_by_training_scenarios(self) -> bool:
        return True

    def activate_checkpoint(self, artifact, *, scenario=None):
        self.redeploys.append(redeploying())
        with self.lock:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        self.entered.set()
        try:
            while not self.release.wait(0.02):
                if stopping():
                    raise StartupStoppedError
        finally:
            with self.lock:
                self.running -= 1
        if self.fail_start:
            raise StartupFailedError("--language-model-only does not support this model")
        return StubInferenceRuntime.activate_checkpoint(self, artifact, scenario=scenario)


@pytest.fixture
def stoppable(tmp_path, monkeypatch, request):
    monkeypatch.setattr(serving, "REPLACED_CHECK_SECONDS", 0.05)
    runtime = StoppableRuntime(getattr(request, "param", 1))
    training = StubTrainingComponent(tmp_path / "checkpoints", shares_scenarios=True)
    live = live_objects(training, runtime)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    try:
        yield control, worker, runtime
    finally:
        runtime.release.set()
        worker.stop()
        control.close()


@pytest.mark.integration
def test_a_redeploy_stops_the_held_start_and_the_next_control_round_keeps_it(stoppable):
    control, worker, runtime = stoppable
    control.lifecycle.create_scenario("math")
    routes = control.coordination.served_models
    first = control.coordination.serving_requests.current_request("math")
    held = threading.Thread(target=worker.run_once)
    held.start()
    assert runtime.entered.wait(30)
    control.serving.redeploy("math")
    redeploy = control.coordination.serving_requests.current_request("math")
    assert redeploy.id != first.id and REDEPLOY in redeploy.payload
    # The held start stops within seconds, not when the engine would have started.
    held.join(30)
    assert not held.is_alive()
    stopped = control.coordination.work_queue.read(SERVING_QUEUE, first.id)
    assert (stopped.state, stopped.error) == ("failed", REPLACED)
    # A control round compares the payloads without the redeploy number, so it keeps the redeploy request.
    publish_loaded(control.lifecycle.publisher)
    assert control.coordination.serving_requests.current_request("math").id == redeploy.id
    runtime.release.set()
    assert worker.run_once()
    assert runtime.redeploys == [False, True]
    assert control.coordination.serving_requests.current_request("math").state == "finished" and routes.read_scenario(
        "math"
    )


@pytest.mark.integration
@pytest.mark.parametrize("stoppable", [1, 2], indirect=True)
def test_the_runtime_s_slots_start_that_many_scenarios_at_once(stoppable):
    control, worker, runtime = stoppable
    control.lifecycle.create_scenario("math")
    control.lifecycle.create_scenario("code")
    worker.start()
    deadline = time.monotonic() + 60
    wait_until(
        lambda: runtime.most_running >= runtime.slots,
        timeout_seconds=max(deadline - time.monotonic(), 0.0),
        interval_seconds=0.02,
        message="runtime did not reach full concurrency",
    )
    time.sleep(0.2)
    assert runtime.most_running == runtime.slots
    runtime.release.set()
    routes = control.coordination.served_models
    wait_until(
        lambda: all(routes.read_scenario(name) for name in ("math", "code")),
        timeout_seconds=max(deadline - time.monotonic(), 0.0),
        interval_seconds=0.02,
        message="scenarios did not publish served routes",
    )


@pytest.mark.integration
@pytest.mark.parametrize("stoppable", [2], indirect=True)
@pytest.mark.parametrize("standalone", [False, True], ids=["selection", "evaluation"])
def test_retirement_preserves_an_endpoint_that_another_slot_serves(stoppable, monkeypatch, standalone):
    control, worker, runtime = stoppable
    runtime.release.set()
    control.lifecycle.create_scenario("math")
    assert worker.run_once()
    worker.item_threads[-1].join(5)
    routes = control.coordination.served_models
    served = routes.read_scenario("math")["active"]
    selection = control.coordination.serving_requests.current_request("math").payload["selection"]
    control.serving.set_served("math", {})
    if standalone:
        monkeypatch.setattr(runtime, "serve_artifact", lambda artifact, scenario, serving_config: served)
        worker.queue.append(
            NewWork(
                SERVING_QUEUE,
                "evaluation-candidate",
                "math",
                SERVE_ARTIFACT_KIND,
                {"selection": selection, "component": "weights"},
            )
        )
    else:
        control.serving.set_served("math", {served.artifact_id: 100})

    finishing = threading.Event()
    publish = threading.Event()
    retirement_waiting = threading.Event()
    retired = threading.Event()
    finish = worker.finish_item
    wait = worker.serving_work_changed.wait

    def wait_for_result(timeout=None):
        retirement_waiting.set()
        return wait(timeout)

    def finish_item(item, result):
        if item.kind != STOP_SERVING_KIND:
            finishing.set()
            assert publish.wait(15)
        finish(item, result)
        if item.kind == STOP_SERVING_KIND:
            retired.set()

    monkeypatch.setattr(worker, "finish_item", finish_item)
    monkeypatch.setattr(worker.serving_work_changed, "wait", wait_for_result)
    assert worker.run_once()
    try:
        assert finishing.wait(60)
        routes.schedule_stop(ScheduledStop(served, 0), control_lease_number=control.lifecycle.publisher.lease_number)
        assert worker.run_once()
        assert retirement_waiting.wait(60)
    finally:
        publish.set()
    assert retired.wait(60)
    if standalone:
        item = worker.queue.read(SERVING_QUEUE, "evaluation-candidate")
        assert item.result == {"served": served.to_json()}
    else:
        assert routes.read_scenario("math")["active"] == served
    assert routes.due_stops(time.time()) == ()
    assert runtime.stops == []


@pytest.mark.integration
@pytest.mark.parametrize("lost_queue", [SERVING_QUEUE, INFERENCE_OWNER_QUEUE])
def test_lease_loss_stops_the_start_of_a_candidate(tmp_path, monkeypatch, lost_queue):
    # Two slots, so that each item runs on its own thread.
    runtime = StoppableRuntime(2)
    runtime.release.set()
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints", shares_scenarios=True), runtime)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    # A lease short enough that the worker finds the cancellation within the test, and long enough that a
    # renewal on a busy CI machine does not miss it: at 0.3 s the owner lost its lease and the test failed.
    coordination = memory_coordination(lease_seconds=2.0)
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    started, stopped, release = threading.Event(), threading.Event(), threading.Event()

    def serve_artifact(artifact, scenario, serving_config):
        started.set()
        while not stopping():
            if release.wait(0.02):
                return
        stopped.set()
        raise StartupStoppedError

    try:
        control.lifecycle.create_scenario("math")
        assert worker.run_once()
        worker.item_threads[-1].join(5)
        monkeypatch.setattr(runtime, "serve_artifact", serve_artifact)
        selection = coordination.serving_requests.current_request("math").payload["selection"]
        payload = {"selection": selection, "component": "weights"}
        worker.queue.append(NewWork(SERVING_QUEUE, "evaluation-candidate", "math", SERVE_ARTIFACT_KIND, payload))
        assert worker.run_once()
        assert started.wait(60)
        item_id = "evaluation-candidate" if lost_queue == SERVING_QUEUE else worker.owner.item.id
        worker.queue.cancel(lost_queue, item_id, "the claim ended")
        assert stopped.wait(60)
        worker.item_threads[-1].join(5)
        item = worker.queue.read(SERVING_QUEUE, "evaluation-candidate")
        if lost_queue == SERVING_QUEUE:
            assert (item.state, item.error) == ("failed", "the claim ended")
        else:
            assert item.state != "finished"
    finally:
        release.set()
        worker.stop()
        control.close()


@pytest.mark.integration
@pytest.mark.parametrize("cancel_at", ["queued", "starting", "resumed"])
def test_only_the_current_rollout_attempt_can_start_a_candidate(stoppable, monkeypatch, cancel_at):
    control, worker, runtime = stoppable
    runtime.release.set()
    control.lifecycle.create_scenario("math")
    assert worker.run_once()
    queue = worker.queue
    selection = control.coordination.serving_requests.current_request("math").payload["selection"]
    payload = {"selection": selection, "component": "weights", "evaluation_id": "eval"}
    rollout = rollout_item_id("eval", 0, 0)
    queue.append(NewWork(EVALUATIONS_QUEUE, rollout, "math", EVALUATION_ROLLOUT_KIND, {}))
    starts = []

    def take_rollout():
        claim = queue.take(EVALUATIONS_QUEUE, "evaluation", [EVALUATION_ROLLOUT_KIND])
        queue.start(EVALUATIONS_QUEUE, claim.id, "evaluation")
        return claim.attempt_count

    def serve_artifact(artifact, scenario, serving_config):
        # The first attempt can lose its rollout while it waits for the runtime's server lock.
        if cancel_at == "starting" and queue.read(EVALUATIONS_QUEUE, rollout).attempt_count == 1:
            queue.cancel(EVALUATIONS_QUEUE, rollout, "cancelled")
        if stopping():
            raise StartupStoppedError
        starts.append(scenario)

    monkeypatch.setattr(runtime, "serve_artifact", serve_artifact)
    first = candidate_item_id(rollout, take_rollout())
    queue.append(NewWork(SERVING_QUEUE, first, "math", SERVE_ARTIFACT_KIND, payload))
    if cancel_at != "starting":
        queue.cancel(EVALUATIONS_QUEUE, rollout, "cancelled")
    if cancel_at == "resumed":
        queue.retry(EVALUATIONS_QUEUE, rollout)
        assert take_rollout() == 2
    assert worker.run_once()
    assert starts == []
    assert queue.read(SERVING_QUEUE, first).state == "failed"

    if cancel_at != "resumed":
        queue.retry(EVALUATIONS_QUEUE, rollout)
        assert take_rollout() == 2
    queue.append(NewWork(SERVING_QUEUE, candidate_item_id(rollout, 2), "math", SERVE_ARTIFACT_KIND, payload))
    assert worker.run_once()
    assert starts == ["math"]


@pytest.mark.integration
@pytest.mark.parametrize("reason", ["expired", "missing", "other-scenario", "unavailable"])
def test_candidate_requires_a_live_rollout_lease(stoppable, monkeypatch, reason):
    control, worker, runtime = stoppable
    runtime.release.set()
    control.lifecycle.create_scenario("math")
    assert worker.run_once()
    queue = worker.queue
    selection = control.coordination.serving_requests.current_request("math").payload["selection"]
    payload = {"selection": selection, "component": "weights", "evaluation_id": "eval"}
    rollout = rollout_item_id("eval", 0, 0)
    scenario = "code" if reason == "other-scenario" else "math"
    if reason != "missing":
        queue.append(NewWork(EVALUATIONS_QUEUE, rollout, scenario, EVALUATION_ROLLOUT_KIND, {}))
        queue.take(EVALUATIONS_QUEUE, "evaluation", [EVALUATION_ROLLOUT_KIND])
        queue.start(EVALUATIONS_QUEUE, rollout, "evaluation")
    if reason == "expired":
        # The lease ends only now: control returns an expired item at any moment, also between a take and a start.
        expire_lease(queue, queue.read(EVALUATIONS_QUEUE, rollout))

    read_items = queue.read_items
    reads = 0

    def unavailable(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 2:
            raise OSError("queue unavailable")
        return read_items(*args, **kwargs)

    if reason == "unavailable":
        monkeypatch.setattr(queue, "read_items", unavailable)
    starts = []
    monkeypatch.setattr(runtime, "serve_artifact", lambda *args, **kwargs: starts.append("started"))
    candidate = candidate_item_id(rollout, 1)
    queue.append(NewWork(SERVING_QUEUE, candidate, "math", SERVE_ARTIFACT_KIND, payload))
    assert worker.run_once()
    assert starts == []
    if reason == "unavailable":
        assert queue.read(SERVING_QUEUE, candidate).state == "queued"
        assert worker.run_once()
        assert starts == ["started"]
    else:
        assert queue.read(SERVING_QUEUE, candidate).state == "failed"


@pytest.mark.integration
@pytest.mark.parametrize("stoppable", [2], indirect=True)
def test_one_candidate_start_serves_the_items_made_before_it(stoppable, monkeypatch):
    control, worker, runtime = stoppable
    runtime.release.set()
    control.lifecycle.create_scenario("math")
    assert worker.run_once()
    worker.item_threads[-1].join(5)
    routes = control.coordination.served_models
    served = routes.read_scenario("math")["active"]
    starts = []
    monkeypatch.setattr(
        runtime, "serve_artifact", lambda artifact, scenario, serving_config: starts.append(scenario) or served
    )
    payload = {
        "selection": control.coordination.serving_requests.current_request("math").payload["selection"],
        "component": "weights",
    }

    def serve(item_id):
        assert worker.run_once()
        worker.item_threads[-1].join(5)
        return worker.queue.read(SERVING_QUEUE, item_id)

    def request(repeat):
        rollout = rollout_item_id("eval", 0, repeat)
        worker.queue.append(NewWork(EVALUATIONS_QUEUE, rollout, "math", EVALUATION_ROLLOUT_KIND, {}))
        claim = worker.queue.take(EVALUATIONS_QUEUE, "evaluation", [EVALUATION_ROLLOUT_KIND])
        worker.queue.start(EVALUATIONS_QUEUE, claim.id, "evaluation")
        item_id = candidate_item_id(rollout, claim.attempt_count)
        worker.queue.append(NewWork(SERVING_QUEUE, item_id, "math", SERVE_ARTIFACT_KIND, payload))
        return item_id

    first_id, second_id = request(0), request(1)
    first, second = serve(first_id), serve(second_id)
    # The second rollout asked before the first start began, so that start serves it.
    assert first.result == second.result == {"served": served.to_json()}
    assert starts == ["math"]
    worker.queue.append(NewWork(SERVING_QUEUE, "third", "math", SERVE_ARTIFACT_KIND, payload))
    assert serve("third").result == {"served": served.to_json()}
    assert starts == ["math", "math"]


@pytest.mark.integration
def test_the_status_gives_the_message_of_a_startup_failure(stoppable, tmp_path):
    control, worker, runtime = stoppable
    runtime.fail_start = True
    runtime.release.set()
    control.lifecycle.create_scenario("math")
    assert worker.run_once()
    inference = build_inference_app(
        control.coordination,
        SQLiteScenarioStorage(tmp_path / "records"),
        FixedEngineClients(Answer()),
        tokens=None,
    )

    async def run() -> None:
        async with TestClient(TestServer(inference)) as client:
            status = await (await client.get(STATUS)).json()
            assert (status["state"], status["error"]) == (
                "failed",
                "--language-model-only does not support this model",
            )

    asyncio.run(run())


def stop_all_serving(control, worker, runtime):
    """Serve scenario ``math``, then stop all its serving; return the artifact and the endpoint that served it."""
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    artifact_id = control.lifecycle.registry.get_or_create("math").serving_artifact_id()
    [served] = set(control.coordination.served_models.read_scenario("math").values())
    assert control.serving.set_served("math", {}) == {"served": {}}
    return artifact_id, served


@pytest.mark.integration
@pytest.mark.parametrize("tracked,enabled", [(True, True), (False, False), (True, False), (False, True)])
def test_only_an_idle_tracked_endpoint_stops_before_its_deadline(startup, monkeypatch, tracked, enabled):
    control, worker, runtime, _ = startup
    runtime.handler.tracks_requests = tracked
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: enabled)
    _, served = stop_all_serving(control, worker, runtime)
    routes = control.coordination.served_models
    [pending] = routes.due_stops(float("inf"))
    assert pending.stop_after > worker.queue.current_time()
    early = tracked and enabled
    assert worker.run_once() is early
    assert runtime.stops == ([served] if early else [])
    assert routes.due_stops(float("inf")) == (() if early else (pending,))


@pytest.mark.integration
def test_a_queued_early_stop_rechecks_the_owners_policy(startup, monkeypatch):
    control, worker, runtime, _ = startup
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    _, served = stop_all_serving(control, worker, runtime)
    routes = control.coordination.served_models
    now = worker.queue.current_time()
    stop = ScheduledStop(served, now + 2)
    routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
    monkeypatch.setattr(worker.queue.database, "current_time", lambda: now)
    with monkeypatch.context() as no_take:
        no_take.setattr(worker.queue, "take", lambda *args, **kwargs: None)
        assert not worker.run_once()
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: False)
    assert worker.run_once() and not runtime.stops
    assert routes.due_stops(float("inf")) == (stop,)
    assert not worker.run_once()
    monkeypatch.setattr(worker.queue.database, "current_time", lambda: stop.stop_after)
    assert worker.run_once() and runtime.stops == [served]


@pytest.mark.integration
@pytest.mark.parametrize(
    "attempts,crosses_deadline", [(3, False), (1, True)], ids=["before-deadline", "across-deadline"]
)
def test_failed_early_stops_leave_the_deadline_stop_its_attempts(startup, monkeypatch, attempts, crosses_deadline):
    control, worker, runtime, _ = startup
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    monkeypatch.setitem(worker.queue.max_attempts, SERVING_QUEUE, attempts)
    monkeypatch.setattr(worker, "first_deferral_seconds", 1.0)
    _, served = stop_all_serving(control, worker, runtime)
    routes = control.coordination.served_models
    now = worker.queue.current_time()
    stop = ScheduledStop(served, now + 4)
    routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
    monkeypatch.setattr(worker.queue.database, "current_time", lambda: now)

    def unavailable(served):
        nonlocal now
        if crosses_deadline:
            now = stop.stop_after  # The first attempt fails just as the deadline arrives.
        raise RuntimeError("the engine is unavailable")

    with monkeypatch.context() as outage:
        outage.setattr(runtime, "stop_serving", unavailable)
        # With three attempts, backoff puts the early calls at seconds 0, 1 and 3.
        for _ in range(attempts):
            assert now < stop.stop_after and worker.run_once()
            [item] = worker.queue.items(SERVING_QUEUE, kind=STOP_SERVING_KIND)
            assert item.state == "queued"
            now = item.available_at
        assert now == stop.stop_after
        for _ in range(attempts - 1):
            assert worker.run_once()
    # Recover only on the last allowed attempt at the deadline.
    assert worker.run_once() and runtime.stops == [served]
    assert not worker.run_once() and routes.due_stops(float("inf")) == ()
    [item] = worker.queue.items(SERVING_QUEUE, kind=STOP_SERVING_KIND)
    assert item.state == "finished" and item.attempt_count == 2 * attempts


@pytest.mark.integration
def test_an_early_stop_first_taken_at_the_deadline_has_one_retry_budget(startup, monkeypatch):
    control, worker, runtime, _ = startup
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    _, served = stop_all_serving(control, worker, runtime)
    routes = control.coordination.served_models
    now = worker.queue.current_time()
    monkeypatch.setattr(worker.queue.database, "current_time", lambda: now)
    stop = ScheduledStop(served, now + 2)
    routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
    with monkeypatch.context() as no_take:
        no_take.setattr(worker.queue, "take", lambda *args, **kwargs: None)
        assert not worker.run_once()

    def unavailable(served):
        raise RuntimeError("the engine is unavailable")

    monkeypatch.setattr(runtime, "stop_serving", unavailable)
    now = stop.stop_after
    for _ in range(3):
        assert worker.run_once()
    assert not worker.run_once()
    [item] = worker.queue.items(SERVING_QUEUE, kind=STOP_SERVING_KIND)
    assert item.state == "failed" and item.attempt_count == 3


@pytest.mark.integration
def test_a_round_selects_stops_of_many_endpoints_without_a_lookup_for_each(startup, monkeypatch):
    control, worker, runtime, _ = startup
    routes = control.coordination.served_models
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(runtime, "handler_for", lambda url: None if url == "http://unknown" else runtime.handler)
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: url != "http://disabled")
    now = worker.queue.current_time()
    for name, url, stop_after in (
        ("due", "http://disabled", now - 1),
        ("idle", "http://one", now + 3600),
        ("other-idle", "http://two", now + 3600),
        ("disabled", "http://disabled", now + 3600),
        ("unknown", "http://unknown", now + 3600),
    ):
        stop = ScheduledStop(ServedArtifact(name, url, name), stop_after)
        routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
    queued = []
    monkeypatch.setattr(worker.queue, "append_many", queued.extend)
    monkeypatch.setattr(routes, "has_requests", lambda served: pytest.fail("looked up one endpoint"))
    assert not worker.run_once()
    selected = {work.payload["served"]["artifact_id"]: work.serial_key for work in queued}
    assert selected == {"due": SERVING_QUEUE, "idle": None, "other-idle": None}


@pytest.mark.integration
def test_a_call_that_begins_after_the_early_selection_defers_the_stop(startup, monkeypatch):
    control, worker, runtime, _ = startup
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    _, served = stop_all_serving(control, worker, runtime)
    routes = control.coordination.served_models
    [stop] = routes.due_stops(float("inf"))
    now = worker.queue.current_time()
    monkeypatch.setattr(worker.queue.database, "current_time", lambda: now)
    append_many = worker.queue.append_many
    key, lease_number = ScenarioModel("math"), control.lifecycle.publisher.lease_number
    calls = []

    def append_and_begin_call(works):
        appended = append_many(works)
        routes.write(key, served, control_lease_number=lease_number)
        calls.append(routes.begin_request("math", served))
        routes.delete(key, control_lease_number=lease_number)
        return appended

    monkeypatch.setattr(worker.queue, "append_many", append_and_begin_call)
    assert worker.run_once() and not runtime.stops
    # Neither a route nor a new schedule protects the endpoint: only the new call does.
    assert not routes.is_referenced(served) and routes.due_stops(float("inf")) == (stop,)
    [call] = calls
    assert call is not None
    routes.end_request(call)
    later = now + worker.first_deferral_seconds
    assert later < stop.stop_after
    monkeypatch.setattr(worker.queue.database, "current_time", lambda: later)
    assert worker.run_once() and runtime.stops == [served]
    assert routes.due_stops(float("inf")) == () and len(calls) == 1


@pytest.mark.integration
@pytest.mark.parametrize("fails", [True, False])
def test_tracking_covers_a_call_until_its_answer_or_failure(startup, monkeypatch, fails):
    control, worker, runtime, app = startup
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(Answer, "tracks_requests", True)
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    routes = control.coordination.served_models
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    served = routes.read(ScenarioModel("math"))
    original = Answer.inference

    async def answer(self, artifact, path, payload):
        assert routes.has_requests(served)
        control.serving.set_served("math", {})
        assert not worker.run_once() and not runtime.stops
        if fails:
            raise TimeoutError
        return await original(self, artifact, path, payload)

    monkeypatch.setattr(Answer, "inference", answer)

    async def run():
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/v1/chat/completions", headers={"x-reef-scenario": "math"}, json=CHAT)
            assert response.status == (504 if fails else 200)

    asyncio.run(run())
    assert not routes.has_requests(served)
    assert worker.run_once() and runtime.stops == [served]


@pytest.mark.integration
def test_withdrawal_waits_for_the_last_stream_across_replicas(startup, monkeypatch):
    control, worker, runtime, app = startup
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(Answer, "tracks_requests", True)
    routes = control.coordination.served_models
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    served = routes.read(ScenarioModel("math"))

    async def run():
        closing, finish = asyncio.Event(), asyncio.Event()

        async def stream(self, artifact, path, payload):
            async def chunks():
                yield b'data: {"choices":[{"index":0,"delta":{"content":"yes"},"finish_reason":"stop"}]}\n\n'
                yield b"data: [DONE]\n\n"

            async def close():
                closing.set()
                await finish.wait()

            return InferenceStream(
                status=200, headers={"Content-Type": "text/event-stream"}, chunks=chunks(), close=close
            )

        monkeypatch.setattr(Answer, "inference_stream", stream)
        async with TestClient(TestServer(app)) as client, asyncio.timeout(15):
            other = routes.begin_request("math", served)
            request = asyncio.ensure_future(
                client.post("/v1/chat/completions", headers={"x-reef-scenario": "math"}, json={**CHAT, "stream": True})
            )
            await closing.wait()
            control.serving.set_served("math", {})
            assert routes.begin_request("math", served) is None
            routes.end_request(other)
            assert routes.has_requests(served)
            assert not worker.run_once() and not runtime.stops
            finish.set()
            response = await request
            assert response.status == 200
            await response.read()
        assert not routes.has_requests(served)

    asyncio.run(run())
    assert worker.run_once() and runtime.stops == [served]


@pytest.mark.integration
def test_lost_replica_registration_expires_at_the_existing_stop_deadline(startup, monkeypatch):
    control, worker, runtime, _ = startup
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    runtime.handler.tracks_requests = True
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    routes = control.coordination.served_models
    served = routes.read(ScenarioModel("math"))
    assert routes.begin_request("math", served)
    control.serving.set_served("math", {})
    assert not worker.run_once()
    [stop] = routes.due_stops(float("inf"))
    monkeypatch.setattr(worker.queue, "current_time", lambda: stop.stop_after)
    assert worker.run_once() and runtime.stops == [served]
    assert not routes.has_requests(served)


def deployment(tmp_path, runtime, backends=None):
    """Control and an inference worker on the record and coordination files of ``tmp_path``, as one start of the
    service has them. ``backends`` is the artifact store that a start before this one left."""
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    if backends is None:
        backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = open_coordination("sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None)
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    return control, worker


@pytest.mark.integration
def test_a_restart_of_a_scenario_that_serves_nothing_starts_no_engine(tmp_path):
    runtime = PausedRuntime()
    control, worker = deployment(tmp_path, runtime)
    try:
        _, served = stop_all_serving(control, worker, runtime)
        withdrawn = control.coordination.serving_requests.current_request("math")
        assert withdrawn.state == "finished" and not withdrawn.payload
        control.serving.redeploy("math")
        publish_loaded(control.lifecycle.publisher)
        assert control.coordination.serving_requests.current_request("math").id == withdrawn.id
        assert not worker.run_once()
        assert len(runtime.activated) == 1 and runtime.opens == 1
        assert control.coordination.served_models.read_scenario("math") == {}
        assert control.settings.scenario_settings("math")["served"] == {"weights": {}}
    finally:
        worker.stop()
        control.close()

    restarted_runtime = PausedRuntime()
    restarted_runtime.release.set()
    restarted, restarted_worker = deployment(tmp_path, restarted_runtime, worker.backends)
    try:
        routes = restarted.coordination.served_models
        assert not restarted.lifecycle.registry.get_or_create("math").serves
        publish_loaded(restarted.lifecycle.publisher)
        assert not restarted_worker.run_once()
        restarted.serving.redeploy("math")
        assert not restarted_worker.run_once()
        assert restarted.coordination.serving_requests.current_request("math").id == withdrawn.id
        assert restarted_runtime.opens == 0 and restarted_runtime.activated == []

        # The stop of the endpoint from before the restart comes due: the new runtime stops it and starts nothing.
        routes.schedule_stop(ScheduledStop(served, 0), control_lease_number=restarted.lifecycle.publisher.lease_number)
        assert restarted_worker.run_once()
        assert restarted_runtime.stops == [served] and restarted_runtime.activated == []
        assert routes.due_stops(time.time()) == ()
        publish_loaded(restarted.lifecycle.publisher)
        assert not restarted_worker.run_once()
        assert restarted.coordination.serving_requests.current_request("math").id == withdrawn.id
        assert routes.read_scenario("math") == {}
    finally:
        restarted_worker.stop()
        restarted.close()


@pytest.mark.integration
def test_a_scenario_that_stopped_all_serving_activates_the_same_artifact_again(startup):
    control, worker, runtime, _ = startup
    artifact_id, served = stop_all_serving(control, worker, runtime)
    routes = control.coordination.served_models

    # Before the stop of its endpoint is due, the engine still serves the artifact: the route comes back, and the
    # runtime loads nothing.
    assert control.serving.set_served("math", {artifact_id: 100}) == {"served": {artifact_id: 100}}
    assert worker.run_once()
    assert routes.read_scenario("math")["active"] == served
    assert len(runtime.activated) == 1 and runtime.stops == []

    # After the runtime stopped the endpoint, the same artifact needs a new activation.
    control.serving.set_served("math", {})
    routes.schedule_stop(ScheduledStop(served, 0), control_lease_number=control.lifecycle.publisher.lease_number)
    assert worker.run_once()
    assert runtime.stops == [served]
    control.serving.set_served("math", {artifact_id: 100})
    assert worker.run_once()
    assert len(runtime.activated) == 2
    assert routes.read_scenario("math")["active"] == served


@pytest.mark.integration
def test_engine_groups_keep_a_withdrawn_checkpoint_until_its_stop_and_then_load_it_again(tmp_path):
    class GroupEngines(RunningEngines):
        """Running engines at ``url``: each engine group has its own base URL."""

        def __init__(self, url):
            super().__init__(Engines())
            self.url = url

        @property
        def base_url(self):
            return self.url

    class Launcher(EngineGroupLauncher):
        """Engine groups at ``http://components.example/groups/<name>`` on running engines; ``stopped`` lists the
        groups that stopped."""

        def __init__(self):
            self.engines = {}
            self.stopped = []

        capacity = 2
        model_path = "test-model"
        inference_timeout_s = 300.0
        base_url = "http://components.example"
        inference_handler = Answer()

        def handler_for(self, url):
            return self.inference_handler if url.startswith(f"{self.base_url}/groups/") else None

        def set_owner_sequence(self, sequence):
            return

        def stop_all(self):
            return

        def start_group(self, name, model):
            engines = GroupEngines(f"{self.base_url}/groups/{name}")
            self.engines[name] = engines
            group = FullWeightServingRuntime(engines, self.inference_handler, model_path=model)
            group.open()
            return group

        def stop_group(self, name, group):
            self.stopped.append(name)
            group.shutdown()

    launcher = Launcher()
    runtime = EngineGroupsRuntime(launcher)
    control, worker = deployment(tmp_path, runtime)
    routes = control.coordination.served_models
    try:
        control.lifecycle.create_scenario("math")
        assert worker.run_once()
        artifact_id = control.lifecycle.registry.get_or_create("math").serving_artifact_id()
        [served] = set(routes.read_scenario("math").values())
        assert runtime.bindings == {full(1): GroupBinding("math", artifact_id, served)}
        assert served.url == f"http://components.example/groups/{full(1)}"

        # The scenario serves nothing. Its withdrawn route waits for its stop, so the release of what no route uses
        # runs and keeps the checkpoint in its group.
        assert control.serving.set_served("math", {}) == {"served": {}}
        assert not worker.run_once()
        assert not worker.release_due and list(runtime.bindings) == [full(1)]

        # The stop releases the group, and the worker forgets its activation. The same artifact then loads again
        # into the idle group, under the route of the new load.
        routes.schedule_stop(ScheduledStop(served, 0), control_lease_number=control.lifecycle.publisher.lease_number)
        assert worker.run_once()
        assert runtime.bindings == {} and worker.activated == {} and list(runtime.idle) == [full(1)]
        control.serving.set_served("math", {artifact_id: 100})
        assert worker.run_once()
        restored = routes.read_scenario("math")["active"]
        assert restored == runtime.bindings[full(1)].route and restored.url == served.url
        assert restored.model_name != served.model_name
        assert len(launcher.engines[full(1)].backend.loads()) == 2 and launcher.stopped == []
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
def test_standby_serving_worker_throttles_requeue_expired_and_skips_existing_due_stops(startup, monkeypatch):
    control, worker, runtime = startup[:3]
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    [served] = set(control.coordination.served_models.read_scenario("math").values())
    control.coordination.served_models.schedule_stop(
        ScheduledStop(served, 0.0), control_lease_number=control.lifecycle.publisher.lease_number
    )
    appends: list[list[NewWork]] = []
    original_append_many = worker.queue.append_many

    def tracked_append_many(items):
        appends.append(list(items))
        return original_append_many(items)

    monkeypatch.setattr(worker.queue, "append_many", tracked_append_many)
    # The worker takes no item in these rounds, so the stop stays due and its queue item stays queued.
    with monkeypatch.context() as no_take:
        no_take.setattr(worker.queue, "take", lambda *args, **kwargs: None)
        worker.run_once()
        assert len(appends) == 1 and len(appends[0]) == 1
        [stop_item] = appends[0]
        assert control.coordination.served_models.due_stops(time.time()) == (ScheduledStop(served, 0.0),)
        assert worker.queue.read(SERVING_QUEUE, stop_item.id) is not None
        # Running again while the stop is still due skips append_many because read_items(..., payload=False) finds it.
        appends.clear()
        worker.run_once()
        assert appends == []
    assert worker.run_once()

    # A standby worker without ownership throttles requeue_expired() to once per 5 seconds.
    standby = ServingWorker(
        live_objects(StubTrainingComponent(worker.local_artifact_dir), PausedRuntime()),
        worker.backends,
        control.coordination,
        worker_id="standby-throttle",
    )
    requeues = 0

    def counted_requeue():
        nonlocal requeues
        requeues += 1

    monkeypatch.setattr(standby, "requeue_expired", counted_requeue)
    try:
        assert not standby.run_once()
        assert not standby.run_once()
        assert requeues == 1
    finally:
        standby.stop()


@pytest.mark.integration
def test_serving_worker_withdraws_dropped_scenario_keeps_healthy_peer_and_acknowledges(tmp_path, monkeypatch):
    class PerScenarioDroppingRuntime(PausedRuntime):
        """A shared adapter runtime whose recovery can drop individual scenarios."""

        def __init__(self) -> None:
            super().__init__()
            self.release.set()
            self.loads: dict[str, tuple[str, str]] = {}
            self.dropped: dict[str, int] = {}
            self.drop_sequence = 0
            self.fail_scenarios: set[str] = set()
            self.acknowledged: list[dict[str, int]] = []
            self.activation_calls: list[str] = []

        @property
        def per_scenario_adapters(self) -> bool:
            return True

        @property
        def shared_by_training_scenarios(self) -> bool:
            return True

        def activate_checkpoint(self, artifact, *, scenario=None):
            assert scenario is not None
            self.activation_calls.append(scenario)
            if scenario in self.fail_scenarios:
                raise ValueError(f"scenario {scenario} adapter files missing")
            version = f"{scenario}-v{len(self.activation_calls)}"
            self.loads[scenario] = (artifact.artifact_id, version)
            self.dropped.pop(scenario, None)
            return version

        def serving_adapter_runtime_load_id(self, scenario: str) -> str | None:
            bound = self.loads.get(scenario)
            return None if bound is None else bound[1]

        def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
            bound = self.loads.get(scenario)
            if bound is None or bound[0] != artifact_id:
                return None
            return ServedArtifact(artifact_id, self.base_url, f"{scenario}:{bound[1]}")

        def drop_scenario(self, scenario: str) -> int:
            self.loads.pop(scenario, None)
            self.drop_sequence += 1
            self.dropped[scenario] = self.drop_sequence
            return self.drop_sequence

        def dropped_scenarios(self) -> dict[str, int]:
            return dict(self.dropped)

        def acknowledge_dropped_scenarios(self, acknowledged) -> None:
            self.acknowledged.append(dict(acknowledged))
            for scenario, generation in acknowledged.items():
                if self.dropped.get(scenario) == generation:
                    self.dropped.pop(scenario, None)

    runtime = PerScenarioDroppingRuntime()
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=storage,
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    try:
        control.lifecycle.create_scenario("alpha")
        control.lifecycle.create_scenario("beta")
        while worker.run_once():
            pass
        routes = coordination.served_models
        requests = coordination.serving_requests
        alpha_routes = dict(routes.read_scenario("alpha"))
        beta_routes = dict(routes.read_scenario("beta"))
        alpha_route = alpha_routes["active"]
        beta_route = beta_routes["active"]
        assert worker.activated == {"alpha": alpha_route.artifact_id, "beta": beta_route.artifact_id}

        # Recovery drops alpha while beta remains resident; alpha stays broken on subsequent activation.
        drop_gen = runtime.drop_scenario("alpha")
        runtime.fail_scenarios.add("alpha")
        runtime.activation_calls.clear()

        recover_calls = 0
        original_recover = worker.requests.recover_completed

        def flaky_recover(*args, **kwargs):
            nonlocal recover_calls
            recover_calls += 1
            if recover_calls == 1:
                raise OSError("coordination temporarily unavailable")
            return original_recover(*args, **kwargs)

        monkeypatch.setattr(worker.requests, "recover_completed", flaky_recover)
        with pytest.raises(OSError, match="temporarily unavailable"):
            worker.run_once()
        # Drop is not acknowledged until recover_completed succeeds.
        assert runtime.acknowledged == []
        assert runtime.dropped_scenarios() == {"alpha": drop_gen}
        assert routes.read_scenario("alpha") == alpha_routes

        # Next run_once retries recover_completed, withdraws alpha, keeps beta live, clears alpha's cached
        # activation, acknowledges the drop, and runs one requeued item.
        assert worker.run_once()
        assert recover_calls == 2
        assert routes.read_scenario("alpha") == {}
        assert routes.read_scenario("beta") == beta_routes
        assert "alpha" not in worker.activated
        assert worker.activated["beta"] == beta_route.artifact_id
        assert runtime.acknowledged == [{"alpha": drop_gen}]
        assert runtime.dropped_scenarios() == {}

        # Drain remaining requeued items; alpha fails permanently and beta short-circuits without reloading.
        while worker.run_once():
            pass
        assert requests.current_request("alpha").state == "failed"
        assert routes.read_scenario("alpha") == {}
        assert requests.current_request("beta").state == "finished"
        assert routes.read_scenario("beta") == beta_routes
        assert runtime.activation_calls == ["alpha"]
        # Subsequent idle run_once is a no-op and does not invoke recover_completed again.
        assert not worker.run_once()
        assert recover_calls == 2
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
def test_cancel_during_registration_releases_the_late_request(startup, monkeypatch):
    control, worker, runtime, _ = startup
    routes = control.coordination.served_models
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    served = routes.read(ScenarioModel("math"))
    register = routes.begin_request
    resume = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def delayed_registration(scenario, artifact):
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(10)
            request_id = register(scenario, artifact)
            assert request_id is not None
            return request_id

        monkeypatch.setattr(routes, "begin_request", delayed_registration)

        async def request():
            async with ServedModelsCache(routes).hold("math", served, tracked=True):
                pytest.fail("A cancelled request reached the engine")

        async with asyncio.timeout(15):
            task = asyncio.create_task(request())
            try:
                await started.wait()
                task.cancel()
                await asyncio.sleep(0)
            finally:
                resume.set()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    assert not routes.has_requests(served)


@pytest.mark.unit
@pytest.mark.parametrize("prioritize_before_recovery", [False, True])
def test_serving_worker_prioritizes_requested_scenario_ahead_of_recovery_queue(
    tmp_path, monkeypatch: pytest.MonkeyPatch, prioritize_before_recovery: bool
) -> None:
    """After a restart, ``on_starting`` for a late scenario claims and publishes its route ahead of earlier recovery
    items, whether demand arrives before or after ``recover_completed()`` runs, and skips scenarios with no queued
    serving work."""
    from aiohttp import web

    from reef.control.api.app import PreloadPriorityListener
    from reef.deploy.server.services import ServingPriorityListener
    from reef.inference.api.row_selection import RowSelection
    from reef.inference.api.startup_status import StartupStatus

    runtime = PausedRuntime()
    runtime.release.set()
    monkeypatch.setattr(runtime, "adopt", lambda served: False)
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=storage,
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    restarted_runtime = PausedRuntime()
    restarted_runtime.release.set()
    monkeypatch.setattr(restarted_runtime, "adopt", lambda served: False)
    restarted_live = live_objects(StubTrainingComponent(tmp_path / "checkpoints-restarted"), restarted_runtime)
    initial_worker = ServingWorker(
        live, backends, coordination, worker_id="inference-1", local_artifact_dir=tmp_path / "inference-1"
    )
    restarted_worker = ServingWorker(
        restarted_live, backends, coordination, worker_id="inference-2", local_artifact_dir=tmp_path / "inference-2"
    )
    try:
        for name in ("s0", "s1", "s2"):
            control.lifecycle.create_scenario(name)
        while initial_worker.run_once():
            pass
        routes = coordination.served_models
        requests = coordination.serving_requests
        for name in ("s0", "s1", "s2"):
            assert routes.read_scenario(name)
            assert requests.current_request(name).state == "finished"
        initial_worker.stop()

        def published_order(worker: ServingWorker) -> list[str]:
            order: list[str] = []
            for _ in range(3):
                assert worker.run_once()
                published = [name for name in ("s0", "s1", "s2") if name not in order and routes.read_scenario(name)]
                assert len(published) == 1
                order.append(published[0])
            assert not worker.run_once()
            return order

        if prioritize_before_recovery:
            before_announcements = coordination.work_queue.announcements(SERVING_QUEUE)
            restarted_worker.prioritize_scenario("missing")
            restarted_worker.prioritize_scenario("s2")
            restarted_worker.prioritize_scenario("s2")
            assert coordination.work_queue.announcements(SERVING_QUEUE) > before_announcements
            assert list(restarted_worker.priority_scenarios) == ["missing", "s2"]
            assert published_order(restarted_worker) == ["s2", "s0", "s1"]
        else:
            # Run recovery first so s0, s1, s2 sit queued in FIFO order with routes cleared.
            restarted_worker.owner = serving.ServingLease.acquire(
                coordination.work_queue,
                restarted_worker.worker_id,
                restarted_live.runtime_lifecycle,
                restarted_worker.stopped,
            )
            assert restarted_worker.owner is not None
            requests.recover_completed(
                restarted_worker.owner.item,
                restarted_worker.worker_id,
                stop_delay_seconds=restarted_worker.stop_delay_seconds,
                kept=(),
            )
            restarted_worker.recovered = True
            for name in ("s0", "s1", "s2"):
                assert routes.read_scenario(name) == {}

            cache = ServedModelsCache(routes)
            status = StartupStatus(cache, requests, FixedEngineClients(Answer()), RegisteredScenarios(backends))
            listener = PreloadPriorityListener(None, restarted_worker)
            selection = RowSelection(cache, status, on_starting=listener)
            before_announcements = coordination.work_queue.announcements(SERVING_QUEUE)
            listener.scenario_starting("missing")
            with pytest.raises(web.HTTPServiceUnavailable) as exc_info:
                asyncio.run(selection.resolve("s2", CHAT, name=None, refresh=True))
            assert exc_info.value.headers["Retry-After"] == "30"
            assert "inference_starting" in (exc_info.value.text or "")
            ServingPriorityListener(restarted_worker).scenario_starting("s2")
            assert coordination.work_queue.announcements(SERVING_QUEUE) > before_announcements
            assert list(restarted_worker.priority_scenarios) == ["missing", "s2"]
            assert published_order(restarted_worker) == ["s2", "s0", "s1"]
    finally:
        restarted_worker.stop()
        initial_worker.stop()
        control.close()


@pytest.mark.unit
def test_serving_worker_preserves_priority_while_serial_key_blocks_claim(tmp_path) -> None:
    """A prioritized scenario stays ahead of background queue order when its queued item is blocked by a running
    predecessor sharing its serial key, and scenarios with no queued items are discarded."""
    from reef.core.work.inference import serving_serial_key

    runtime = PausedRuntime()
    runtime.release.set()
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    queue = coordination.work_queue
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    try:
        queue.append(NewWork(SERVING_QUEUE, "s2-running", "s2", SERVING_KIND, {}, serial_key=serving_serial_key("s2")))
        running_s2 = queue.take(SERVING_QUEUE, "other-worker", [SERVING_KIND])
        assert running_s2 is not None and running_s2.id == "s2-running"

        queue.append(NewWork(SERVING_QUEUE, "s0-queued", "s0", SERVING_KIND, {}, serial_key=serving_serial_key("s0")))
        queue.append(NewWork(SERVING_QUEUE, "s1-queued", "s1", SERVING_KIND, {}, serial_key=serving_serial_key("s1")))
        queue.append(NewWork(SERVING_QUEUE, "s2-queued", "s2", SERVING_KIND, {}, serial_key=serving_serial_key("s2")))

        worker.prioritize_scenario("missing")
        worker.prioritize_scenario("s2")

        first = worker.take_next()
        assert first is not None and first.scenario == "s0"
        assert list(worker.priority_scenarios) == ["s2"]
        assert "s2" in worker.priority_scenarios_set
        assert "missing" not in worker.priority_scenarios_set

        queue.finish(SERVING_QUEUE, running_s2.id, "other-worker", {}, claim=running_s2)

        second = worker.take_next()
        assert second is not None and second.scenario == "s2" and second.id == "s2-queued"
        assert list(worker.priority_scenarios) == []
        assert "s2" not in worker.priority_scenarios_set

        third = worker.take_next()
        assert third is not None and third.scenario == "s1"
    finally:
        worker.stop()
