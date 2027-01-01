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
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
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
        self.stops: list[ServedArtifact] = []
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


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(sequence=st.integers(1, 10000), slots=st.integers(2, 5))
@example(sequence=7, slots=2)
def test_competing_slots_share_one_open_and_only_the_owning_lease_can_close(sequence, slots):
    runtime = PausedRuntime()
    owner = RuntimeLifecycle(runtime)
    stopped, lost = threading.Event(), threading.Event()
    barrier = threading.Barrier(slots)

    def start():
        barrier.wait(timeout=60)
        return owner.open(sequence, stopped, lost)

    with ThreadPoolExecutor(max_workers=slots) as pool:
        attempts = [pool.submit(start) for _ in range(slots)]
        assert sorted(attempt.result() for attempt in attempts) == [False] * (slots - 1) + [True]
    for stale in (sequence - 1, sequence + 1):
        with pytest.raises(InferenceOwnerLostError):
            owner.open(stale, stopped, lost)
        owner.shutdown(stale)
    owner.shutdown()
    assert owner.running(sequence) and runtime.opens == 1 and runtime.shutdowns == 0
    owner.shutdown(sequence)
    owner.shutdown(sequence)
    with pytest.raises(InferenceOwnerLostError):
        owner.open(sequence, stopped, lost)
    assert not owner.running(sequence) and runtime.shutdowns == 1


def test_service_copies_close_each_runtime_once():
    first = PausedRuntime()
    second = PausedRuntime()
    live = LiveObjects(runtime=first)
    shared = replace(live)
    replacement = replace(live, runtime=second)

    for service in (shared, live, replacement):
        assert close_runtimes((), service.runtime_lifecycle).errors == []
    assert first.shutdowns == second.shutdowns == 1


def start_services(tmp_path, live, *, backends=None, coordination=None):
    if backends is None:
        backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    if coordination is None:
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
    return control, worker


def inference_app_for(control, worker):
    return build_inference_app(
        control.coordination,
        control.storage,
        FixedEngineClients(Answer()),
        tokens=None,
        scenarios=RegisteredScenarios(worker.backends),
    )


@contextmanager
def startup_history(*, slots=None, lease_seconds=60.0):
    """Each generated history has its own queue, repository and worker threads."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = PausedRuntime() if slots is None else StoppableRuntime(slots)
        live = live_objects(StubTrainingComponent(root / "checkpoints", shares_scenarios=slots is not None), runtime)
        control, worker = start_services(root, live, coordination=memory_coordination(lease_seconds=lease_seconds))
        try:
            yield control, worker, runtime, inference_app_for(control, worker)
        finally:
            runtime.release.set()
            worker.stop()
            control.close()


@pytest.fixture
def startup():
    with startup_history() as services:
        yield services


def serve_math(control, worker, runtime):
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    return control.coordination.served_models.read(ScenarioModel("math"))


def standby_worker(control, worker, runtime):
    return ServingWorker(
        live_objects(StubTrainingComponent(worker.local_artifact_dir / "replacement"), runtime),
        worker.backends,
        control.coordination,
        worker_id="standby",
    )


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(actions=st.lists(st.sampled_from(["reuse", "lose", "withdraw", "stop"]), min_size=1, max_size=6))
@example(actions=["reuse", "lose", "reuse"])
@example(actions=["withdraw", "stop", "stop"])
def test_activation_history_reuses_a_live_binding_and_reloads_after_binding_loss_or_stop(actions):
    with startup_history() as (control, worker, runtime, _):
        served = serve_math(control, worker, runtime)
        routes = control.coordination.served_models
        item = control.coordination.serving_requests.current_request("math")
        assert item.state == "finished"
        artifact = item.payload["artifact_id"]
        assert control.lifecycle.registry.get_or_create("math").serving_artifact_id() == artifact
        loads, stops = 1, 0
        for action in actions:
            runtime.entered.clear()
            if action in ("withdraw", "stop"):
                assert control.serving.set_served("math", {}) == {"served": {}}
                if action == "stop":
                    # The deadline distinguishes successive stop requests for the same endpoint.
                    routes.schedule_stop(
                        ScheduledStop(served, stops), control_lease_number=control.lifecycle.publisher.lease_number
                    )
                    assert worker.run_once()
                    stops += 1
                assert control.serving.set_served("math", {artifact: 100}) == {"served": {artifact: 100}}
                assert worker.run_once()
                item = control.coordination.serving_requests.current_request("math")
            else:
                runtime.binding_known = action != "lose"
                result = worker.run_item(item, threading.Event())
                assert result["active"]["artifact_id"] == artifact
            reloaded = action in ("lose", "stop")
            loads += int(reloaded)
            assert runtime.entered.is_set() is reloaded
            assert len(runtime.activated) == loads and runtime.stops == [served] * stops
            assert routes.read_scenario("math")["active"] == served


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


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(step=st.sampled_from(["build", "fetch"]), slots=st.integers(2, 5))
@example(step="build", slots=2)
@example(step="fetch", slots=2)
def test_concurrent_repository_opens_coalesce_per_scenario_and_invalidate_after_archive(step, slots):
    with startup_history() as startup:
        worker = startup[1]
        worker.backends = backends = HeldOpens(step)
        with ThreadPoolExecutor(slots + 1) as pool:
            waiting = [pool.submit(worker.repository, "held")]
            try:
                assert backends.started.wait(60)
                # A second slot asks for the scenario that opens.
                waiting.extend(pool.submit(worker.repository, "held") for _ in range(slots - 1))
                other = pool.submit(worker.repository, "other").result(60)
                assert pool.submit(worker.repository, "other").result(60) is other
                assert not any(call.done() for call in waiting)
            finally:
                backends.release.set()
            opened = [call.result(60) for call in waiting]
        # All waiters share one backend and one fetch.
        assert opened == [worker.repository("held")] * slots and other is not opened[0]
        assert backends.fetches == {"held": 1, "other": 1}
        # The factory dropped the backend of a deleted scenario, so the worker opens the new one.
        backends.archive_registration("other")
        replacement = worker.repository("other")
        assert replacement is not other and worker.repository("held") is opened[0]
        assert worker.repository("other") is replacement
        assert backends.fetches == {"held": 1, "other": 2}


@pytest.mark.integration
def test_a_missing_weight_binding_fails_closed_until_a_redeploy_installs_the_route(startup, monkeypatch):
    control, worker, runtime = startup[:3]
    # The activation returns, but the runtime holds no weight binding for the artifact afterwards.
    resolve = runtime.served_artifact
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
    monkeypatch.setattr(runtime, "served_artifact", resolve)
    control.serving.redeploy("math")
    assert worker.run_once()
    replacement = control.coordination.serving_requests.current_request("math")
    assert replacement.id != failed.id and replacement.state == "finished"
    assert routes.read_scenario("math")["active"].artifact_id == failed.payload["artifact_id"]


@pytest.mark.integration
@pytest.mark.parametrize("with_harness", [False, True])
def test_full_weight_recovery_restores_the_selection_and_never_reloads_it_after_takeover(tmp_path, with_harness):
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
    control, worker = start_services(tmp_path, live)
    backends, coordination = worker.backends, control.coordination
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
        assert not restarted.recovery_pending
        loads = list(engines.loads())
        recovered = coordination.serving_requests.current_request("math")
        assert recovered.state == "finished" and recovered.id != item.id
        assert worker.run_item(recovered, threading.Event())["active"]["artifact_id"] == selected
        assert engines.loads() == loads
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
@pytest.mark.parametrize("fails", [False, True])
def test_http_clients_observe_startup_then_a_stable_ready_or_failed_route(startup, fails, caplog):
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
            else:
                assert (await response.json())["choices"][0]["message"]["content"] == "ready"
            assert not await asyncio.to_thread(worker.run_once)
            assert await (await inference_client.get(STATUS)).json() == result
            assert bool(control.coordination.served_models.read_scenario("math")) is not fails
            assert (await control_client.get("/reef/scenarios/math/settings")).status == 200
            assert runtime.opens == 1

    asyncio.run(run())


@pytest.mark.integration
def test_deletion_during_activation_blocks_stale_publication_and_subsequent_chat(startup):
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
            chat = await client.post("/v1/chat/completions", headers={"x-reef-scenario": "math"}, json=CHAT)
            assert chat.status == 404
            assert not control.coordination.served_models.read_scenario("math")

    asyncio.run(run())


@pytest.mark.integration
def test_an_expired_worker_cannot_overwrite_the_recovered_http_route(startup):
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
            assert control.coordination.serving_requests.current_request("math") == completed
            response = await client.post("/v1/chat/completions", headers={"x-reef-scenario": "math"}, json=CHAT)
            assert response.status == 200 and (await response.json())["choices"][0]["message"]["content"] == "ready"
            assert not await asyncio.to_thread(worker.run_once)
            assert await (await client.get(STATUS)).json() == ready
            assert runtime.opens == 1

    asyncio.run(run())


@pytest.mark.integration
def test_a_standby_exposes_no_stale_route_and_recovers_the_original_artifact_once(startup):
    control, worker, runtime, inference_app = startup
    selected = serve_math(control, worker, runtime)
    replacement = PausedRuntime()
    standby = standby_worker(control, worker, replacement)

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
            assert not await asyncio.to_thread(standby.run_once)
            assert len(replacement.activated) == 1
            assert (
                control.coordination.served_models.read_scenario("math")["active"].artifact_id == selected.artifact_id
            )

    try:
        asyncio.run(run())
    finally:
        replacement.release.set()
        standby.stop()


@pytest.mark.integration
def test_a_replacement_url_rejects_chat_until_the_new_owner_commits_its_recovery(startup, monkeypatch):
    control, worker, runtime, _ = startup
    selected = serve_math(control, worker, runtime)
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
    standby = standby_worker(control, worker, replacement)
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
            ready = await (await client.get(STATUS)).json()
            assert ready["state"] == "ready" and ready["artifact_id"] == selected.artifact_id
            assert not await asyncio.to_thread(standby.run_once)

    try:
        asyncio.run(run())
    finally:
        opened.set()
        standby.stop()


@pytest.mark.integration
@pytest.mark.parametrize("adopts", [True, False])
def test_a_new_owner_adopts_only_local_routes_and_recovers_each_selection_once(startup, monkeypatch, adopts):
    control, worker, runtime, _ = startup
    serve_math(control, worker, runtime)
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
    standby = standby_worker(control, worker, replacement)
    try:
        assert standby.run_once()
        assert not standby.run_once()
        restored = replace(own, model_name=replacement.endpoint_model_name("math"))
        assert set(routes.read_scenario("math").values()) == {restored}
    finally:
        standby.stop()
    # The route at another URL went before the open; the runtime got the other one after it.
    assert during_open == [{"active": own}] and offered == [own]
    # A route that the runtime did not take over went after the open.
    assert at_activation == [{"active": own} if adopts else {}]
    assert foreign in {stop.served for stop in routes.due_stops(float("inf"))}
    items = control.coordination.work_queue.items(SERVING_QUEUE, scenario="math", kind=SERVING_KIND)
    assert sum(item.metadata.get("recovery") is True for item in items) == 1


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(replace_owner=st.booleans(), rollback=st.integers(0, 120))
@example(replace_owner=True, rollback=0)
@example(replace_owner=False, rollback=1)
@example(replace_owner=True, rollback=30)
def test_due_stops_survive_owner_changes_and_clock_rollback_without_duplicate_shutdown(replace_owner, rollback):
    with startup_history() as (control, worker, runtime, _), pytest.MonkeyPatch.context() as patch:
        served = serve_math(control, worker, runtime)
        control.lifecycle.delete_scenario("math")
        routes = control.coordination.served_models
        stop = ScheduledStop(served, time.time() - 1)
        routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
        if replace_owner:
            worker.stop()
            runtime = PausedRuntime()
            worker = standby_worker(control, worker, runtime)
        append = worker.queue.append_many

        def append_then_rollback(works):
            result = append(works)
            patch.setattr(worker.queue, "current_time", lambda: stop.stop_after - rollback)
            return result

        patch.setattr(worker.queue, "append_many", append_then_rollback)
        try:
            assert worker.run_once()
            assert not worker.run_once()
            assert runtime.opens == 1 and runtime.stops == [served]
            assert routes.due_stops(float("inf")) == ()
        finally:
            worker.stop()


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
@pytest.mark.parametrize("phase", ["idle", "opening", "ready"])
def test_owner_loss_closes_admission_and_never_reopens_at_any_startup_phase(startup, monkeypatch, phase):
    control, worker, runtime, _ = startup
    worker.queue.lease_seconds = 3.0
    events = []

    def revoke():
        owner = worker.owner
        assert owner is not None
        worker.queue.cancel(owner.item.queue, owner.item.id, "test takeover")
        assert owner.lease_lost.wait(60)
        assert worker.stopped.wait(30)

    if phase == "opening":

        def lose_during_open():
            revoke()
            events.append("opened")

        monkeypatch.setattr(runtime, "open", lose_during_open)
        monkeypatch.setattr(runtime, "shutdown", lambda: events.append("shutdown"))
    if phase != "idle":
        control.lifecycle.create_scenario("math")
        runtime.release.set()
    assert worker.run_once() is (phase != "idle")
    if phase != "opening":
        revoke()
        worker.owner.stop()
    worker.stop()
    assert runtime.inference_admission_status["open"] is False
    assert worker.stopped.is_set() and not worker.run_once()
    if phase == "opening":
        assert events == ["opened", "shutdown"] and not runtime.activated
        assert not control.coordination.served_models.read_scenario("math")
    else:
        assert runtime.opens == runtime.shutdowns == int(phase == "ready")
    assert worker.owner is None


@pytest.mark.integration
def test_draining_rejects_late_slots_and_releases_once_after_the_active_slot_finishes(startup):
    control, worker, runtime, _ = startup
    control.lifecycle.create_scenario("math")
    with ThreadPoolExecutor(max_workers=1) as executor:
        active = executor.submit(worker.run_once)
        try:
            assert runtime.entered.wait(60)
            owner = worker.owner
            assert owner is not None
            worker.begin_stop()
            with ThreadPoolExecutor(max_workers=3) as late:
                calls = [late.submit(owner.open_runtime) for _ in range(3)]
                for call in calls:
                    with pytest.raises(WorkLeaseLostError):
                        call.result(timeout=5)
            assert runtime.opens == 1 and runtime.shutdowns == 0 and not active.done()
        finally:
            runtime.release.set()
        active.result(timeout=60)
    worker.stop()
    worker.stop()
    assert runtime.shutdowns == 1 and not worker.run_once()


@pytest.mark.integration
def test_a_stalled_open_relinquishes_renewal_and_cannot_publish_over_the_successor(startup, monkeypatch):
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
    assert closed.is_set() and not worker.run_once()
    assert worker.queue.read(INFERENCE_OWNER_QUEUE, replacement.id).changed_sequence == replacement.changed_sequence
    assert not runtime.activated
    assert not control.coordination.served_models.read_scenario("math")


@pytest.mark.integration
def test_dispatcher_cleanup_keeps_renewing_until_retry_succeeds_then_finishes_the_claim(startup, monkeypatch):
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
    released = []
    finish = worker.queue.finish

    def finish_claim(queue, item, *args, **kwargs):
        result = finish(queue, item, *args, **kwargs)
        if queue == INFERENCE_OWNER_QUEUE:
            released.append((len(shutdowns), worker.queue.read(queue, item).state))
        return result

    monkeypatch.setattr(worker.queue, "finish", finish_claim)
    control.workers.add(worker)
    control.close()
    assert worker.owner is None
    assert len(shutdowns) == 2
    assert not owner.thread.is_alive()
    assert released == [(2, "finished")]
    worker.stop()
    assert len(shutdowns) == 2


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(failures=st.integers(1, 4))
@example(failures=1)
def test_failed_manual_cleanup_retains_the_claim_until_a_successful_idempotent_stop(failures):
    with startup_history() as startup, pytest.MonkeyPatch.context() as monkeypatch:
        control, worker, runtime, _ = startup
        serve_math(control, worker, runtime)
        owner = worker.owner
        assert owner is not None

        def unavailable():
            raise OSError("engines unreachable")

        with monkeypatch.context() as failure:
            failure.setattr(runtime, "shutdown", unavailable)
            for _ in range(failures):
                with pytest.raises(OSError, match="engines unreachable"):
                    worker.stop()
                assert worker.queue.read(owner.item.queue, owner.item.id).state == "running"
                assert not owner.thread.is_alive() and not worker.run_once()
        worker.stop()
        worker.stop()
        assert runtime.shutdowns == 1
        assert worker.queue.read(owner.item.queue, owner.item.id).state == "finished"


@pytest.mark.integration
@pytest.mark.parametrize("stage", ["activation", "release"])
def test_receiver_fencing_stops_the_owner_without_corrupting_the_current_selection(startup, monkeypatch, stage):
    control, worker, runtime, _ = startup

    def fenced(*args, **kwargs):
        raise InferenceOwnerLostError("the receiver accepted another owner")

    if stage == "activation":
        monkeypatch.setattr(runtime, "activate_checkpoint", fenced)
        monkeypatch.setattr(runtime, "shutdown", fenced)
    else:
        monkeypatch.setattr(runtime, "release_unreferenced_artifacts", fenced)
    control.lifecycle.create_scenario("math")
    original = control.coordination.serving_requests.current_request("math")
    runtime.release.set()
    assert worker.run_once()
    if stage == "release":
        with pytest.raises(WorkLeaseLostError, match="newer owner"):
            worker.run_once()
        assert runtime.shutdowns == 1
    item = control.coordination.serving_requests.current_request("math")
    assert item.id == original.id and item.payload == original.payload
    assert item.state == ("running" if stage == "activation" else "finished")
    assert item.error is None and item.attempt_count == 1
    assert worker.owner.lease_lost.is_set() and worker.stopped.is_set()
    assert not worker.run_once()
    worker.stop()
    assert worker.owner is None and not worker.run_once()


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(failures=st.integers(0, 3), open_fails=st.booleans())
@example(failures=1, open_fails=False)
@example(failures=0, open_fails=True)
def test_recovery_retries_do_not_open_engines_and_a_partial_open_always_gets_cleanup(failures, open_fails):
    with startup_history() as (control, worker, runtime, _), pytest.MonkeyPatch.context() as patch:
        control.lifecycle.create_scenario("math")
        runtime.release.set()
        recover = worker.requests.recover_completed
        attempts = 0

        def interrupted(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts <= failures:
                raise OSError("coordination temporarily unavailable")
            return recover(*args, **kwargs)

        def refuse_open():
            raise RuntimeError("one engine group did not open")

        patch.setattr(worker.requests, "recover_completed", interrupted)
        if open_fails:
            patch.setattr(runtime, "open", refuse_open)
        for _ in range(failures):
            with pytest.raises(OSError, match="temporarily unavailable"):
                worker.run_once()
            assert runtime.opens == 0 and not runtime.activated
        assert worker.run_once()
        assert attempts == failures + 1 and runtime.shutdowns == 0
        assert runtime.opens == int(not open_fails)
        assert bool(control.coordination.served_models.read_scenario("math")) is not open_fails
        worker.stop()
        worker.stop()
        assert runtime.shutdowns == 1


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(failures=st.integers(0, 3), count=st.integers(1, 4))
@example(failures=1, count=1)
def test_idle_cleanup_retains_every_live_and_retiring_endpoint_across_failures(failures, count):
    with startup_history() as startup, pytest.MonkeyPatch.context() as patch:
        control, worker, runtime, _ = startup
        published = serve_math(control, worker, runtime)
        retiring = {
            ServedArtifact(f"retiring-{n}", "http://inference-runtime", f"sampler:retiring-{n}") for n in range(count)
        }
        for served in retiring:
            control.coordination.served_models.schedule_stop(
                ScheduledStop(served, time.time() + 3600),
                control_lease_number=control.lifecycle.publisher.lease_number,
            )
        calls = []

        def release(retained):
            calls.append(set(retained))
            if len(calls) <= failures:
                raise RuntimeError("the engines did not pause")

        patch.setattr(runtime, "release_unreferenced_artifacts", release)
        for _ in range(failures):
            with pytest.raises(RuntimeError, match="did not pause"):
                worker.run_once()
        assert not worker.run_once()
        assert not worker.run_once()
        assert calls == [{published, *retiring}] * (failures + 1)
        assert not runtime.stops


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(slots=st.integers(2, 4))
@example(slots=2)
def test_only_an_idle_pool_releases_unused_artifacts_after_every_slot_commits(slots):
    with startup_history(slots=slots) as (control, worker, runtime, _), pytest.MonkeyPatch.context() as monkeypatch:
        names = ["math", "code", *[f"extra-{i}" for i in range(slots - 2)]]
        for name in names:
            control.lifecycle.create_scenario(name)
        calls = []
        monkeypatch.setattr(runtime, "release_unreferenced_artifacts", lambda retained: calls.append(set(retained)))

        for _ in names:
            assert worker.run_once()
            assert runtime.entered.wait(30)
            assert worker.has_running_work() and not calls
        wait_until(lambda: runtime.running == slots, timeout_seconds=30, message="not all serving slots started")
        assert not worker.run_once() and not calls

        # Join through route publication before the next scheduler round.
        runtime.release.set()
        for thread in list(worker.item_threads):
            thread.join(30)
        assert not worker.has_running_work()

        assert not worker.run_once()
        expected = {control.coordination.served_models.read(ScenarioModel(name)) for name in names}
        assert None not in expected
        assert calls == [expected]
        # A subsequent idle round does not release again.
        assert not worker.run_once()
        assert len(calls) == 1


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(count=st.integers(1, 4))
@example(count=1)
def test_offline_training_creates_no_serving_work_even_after_repeated_control_rounds(count):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        live = live_objects(StubTrainingComponent(root / "checkpoints"), NullInferenceRuntime())
        control, worker = start_services(root, live)
        names = ["math", *[f"s{n}" for n in range(1, count)]]
        try:
            for name in names:
                control.lifecycle.create_scenario(name)
            publish_loaded(control.lifecycle.publisher)
            assert not worker.run_once()
            for name in names:
                request = control.coordination.serving_requests.current_request(name)
                assert request is not None and not request.payload
                assert control.coordination.served_models.read_scenario(name) == {}
            assert worker.owner is None
        finally:
            worker.stop()
            control.close()


@contextmanager
def served_scenarios(tmp_path, live, *scenarios, models=None):
    """Create the scenarios, drain serving and expose their routes through the test HTTP handler."""
    control, worker = start_services(tmp_path, live)
    try:
        for scenario in scenarios:
            control.lifecycle.create_scenario(
                scenario, ModelStart(models[scenario]) if models and scenario in models else None
            )
        while worker.run_once():
            pass
        yield control.coordination, control.storage, inference_app_for(control, worker)
    finally:
        worker.stop()
        control.close()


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
@pytest.mark.parametrize("proxy", [True, False])
def test_a_snapshot_runtime_mismatch_fails_every_scenario_without_a_fallback_http_route(tmp_path, proxy):
    if proxy:
        runtime = InferenceProxyRuntime(base_url="http://provider.invalid", model_path="configured-model")
        live = LiveObjects(runtime=runtime, training=StubTrainingComponent().facts)
        message = "an inference proxy loads no weights"
    else:
        runtime = FullWeightServingRuntime(RunningEngines(Engines()), Answer(), model_path="test-model")
        live = LiveObjects(runtime=runtime)
        message = "provides no route for the selected artifact"
    with served_scenarios(tmp_path, live, "math", "code") as (coordination, _, app):

        async def check():
            async with TestClient(TestServer(app)) as client:
                for name in ("math", "code"):
                    failed = coordination.serving_requests.current_request(name)
                    assert failed.state == "failed" and message in failed.error
                    assert coordination.served_models.read_scenario(name) == {}
                    answer = await client.post("/v1/chat/completions", headers={"x-reef-scenario": name}, json=CHAT)
                    assert answer.status == 503 and (await answer.json())["error"]["type"] == "inference_start_failed"

        asyncio.run(check())
    if not proxy:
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
def stoppable(monkeypatch, request):
    monkeypatch.setattr(serving, "REPLACED_CHECK_SECONDS", 0.05)
    with startup_history(slots=getattr(request, "param", 1)) as services:
        yield services[:3]


@pytest.mark.integration
def test_a_redeploy_replaces_the_held_selection_and_survives_control_republication(stoppable):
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
    assert not routes.read_scenario("math") and not runtime.activated
    runtime.release.set()
    assert worker.run_once()
    assert runtime.redeploys == [False, True]
    publish_loaded(control.lifecycle.publisher)
    current = control.coordination.serving_requests.current_request("math")
    assert current.id == redeploy.id and current.state == "finished"
    assert routes.read_scenario("math")["active"].artifact_id == current.payload["artifact_id"]
    assert not worker.run_once() and runtime.redeploys == [False, True]


@pytest.mark.integration
@pytest.mark.parametrize("stoppable", [1, 2], indirect=True)
def test_a_saturated_serving_pool_never_exceeds_capacity_and_eventually_publishes_queued_peers(stoppable):
    control, worker, runtime = stoppable
    names = ("math", "code", "extra")
    for name in names:
        control.lifecycle.create_scenario(name)
    worker.start()
    deadline = time.monotonic() + 60
    wait_until(
        lambda: runtime.most_running >= runtime.slots,
        timeout_seconds=max(deadline - time.monotonic(), 0.0),
        interval_seconds=0.02,
        message="runtime did not reach full concurrency",
    )
    assert not any(control.coordination.served_models.read_scenario(name) for name in names)
    assert runtime.most_running == runtime.slots
    runtime.release.set()
    routes = control.coordination.served_models
    wait_until(
        lambda: all(routes.read_scenario(name) for name in names),
        timeout_seconds=max(deadline - time.monotonic(), 0.0),
        interval_seconds=0.02,
        message="scenarios did not publish served routes",
    )
    assert runtime.most_running == runtime.slots and len(runtime.activated) == len(names)
    assert all(control.coordination.serving_requests.current_request(name).state == "finished" for name in names)


@pytest.mark.integration
@pytest.mark.parametrize("stoppable", [2], indirect=True)
@pytest.mark.parametrize("standalone", [False, True], ids=["selection", "evaluation"])
def test_retirement_waits_for_publication_across_slots_and_cannot_stop_the_reused_endpoint(
    stoppable, monkeypatch, standalone
):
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
        assert not retired.is_set() and not runtime.stops
        assert routes.due_stops(time.time()) == (ScheduledStop(served, 0),)
    finally:
        publish.set()
    assert retired.wait(60)
    if standalone:
        item = worker.queue.read(SERVING_QUEUE, "evaluation-candidate")
        assert item.result == {"served": served.to_json()}
    else:
        assert routes.read_scenario("math")["active"] == served
    assert routes.due_stops(time.time()) == ()
    for thread in list(worker.item_threads):
        thread.join(5)
    assert not worker.has_running_work() and not worker.run_once()
    assert runtime.stops == []


@pytest.mark.integration
@pytest.mark.parametrize("lost_queue", [SERVING_QUEUE, INFERENCE_OWNER_QUEUE])
def test_losing_a_candidate_or_owner_claim_stops_only_the_affected_work(monkeypatch, lost_queue):
    with startup_history(slots=2, lease_seconds=2.0) as (control, worker, runtime, _):
        runtime.release.set()
        coordination = control.coordination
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
                assert not worker.stopped.is_set()
                assert coordination.serving_requests.current_request("math").state == "finished"
            else:
                assert item.state != "finished" and worker.stopped.is_set()
                assert not worker.run_once()
        finally:
            release.set()


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(history=st.lists(st.sampled_from(["queued", "starting", "resumed"]), min_size=1, max_size=4))
@example(history=["queued", "starting", "resumed"])
@example(history=["resumed", "queued", "starting"])
def test_only_the_latest_live_rollout_attempt_can_publish_a_candidate(history):
    with startup_history(slots=1) as (control, worker, runtime, _), pytest.MonkeyPatch.context() as patch:
        served = serve_math(control, worker, runtime)
        queue = worker.queue
        selection = control.coordination.serving_requests.current_request("math").payload["selection"]
        payload = {"selection": selection, "component": "weights", "evaluation_id": "eval"}
        rollout = rollout_item_id("eval", 0, 0)
        queue.append(NewWork(EVALUATIONS_QUEUE, rollout, "math", EVALUATION_ROLLOUT_KIND, {}))
        starts = []

        def claim():
            item = queue.take(EVALUATIONS_QUEUE, "evaluation", [EVALUATION_ROLLOUT_KIND])
            queue.start(EVALUATIONS_QUEUE, item.id, "evaluation")
            return item.attempt_count

        def candidate(attempt):
            item = candidate_item_id(rollout, attempt)
            queue.append(NewWork(SERVING_QUEUE, item, "math", SERVE_ARTIFACT_KIND, payload))
            return item

        def activate(artifact, scenario, serving_config):
            attempt = queue.read(EVALUATIONS_QUEUE, rollout).attempt_count
            if attempt <= len(history) and history[attempt - 1] == "starting":
                queue.cancel(EVALUATIONS_QUEUE, rollout, "cancelled")
            if stopping():
                raise StartupStoppedError
            starts.append((scenario, attempt))
            return served

        patch.setattr(runtime, "serve_artifact", activate)
        assert claim() == 1
        for attempt, phase in enumerate(history, 1):
            stale = candidate(attempt)
            if phase != "starting":
                queue.cancel(EVALUATIONS_QUEUE, rollout, "cancelled")
            if phase == "resumed":
                queue.retry(EVALUATIONS_QUEUE, rollout)
                assert claim() == attempt + 1
            assert worker.run_once()
            assert not starts and queue.read(SERVING_QUEUE, stale).state == "failed"
            if phase != "resumed":
                queue.retry(EVALUATIONS_QUEUE, rollout)
                assert claim() == attempt + 1
        current = candidate(len(history) + 1)
        assert worker.run_once() and starts == [("math", len(history) + 1)]
        assert queue.read(SERVING_QUEUE, current).result == {"served": served.to_json()}


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(reason=st.sampled_from(["expired", "missing", "other-scenario", "unavailable"]), index=st.integers(0, 200))
@example(reason="expired", index=0)
@example(reason="missing", index=0)
@example(reason="other-scenario", index=0)
@example(reason="unavailable", index=0)
def test_invalid_candidate_claims_never_load_a_model_and_only_queue_errors_are_retried(reason, index):
    with startup_history(slots=1) as (control, worker, runtime, _), pytest.MonkeyPatch.context() as monkeypatch:
        served = serve_math(control, worker, runtime)
        queue = worker.queue
        selection = control.coordination.serving_requests.current_request("math").payload["selection"]
        payload = {"selection": selection, "component": "weights", "evaluation_id": "eval"}
        rollout = rollout_item_id("eval", 0, index)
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
        monkeypatch.setattr(runtime, "serve_artifact", lambda *args, **kwargs: starts.append("started") or served)
        candidate = candidate_item_id(rollout, 1)
        queue.append(NewWork(SERVING_QUEUE, candidate, "math", SERVE_ARTIFACT_KIND, payload))
        assert worker.run_once()
        assert starts == []
        if reason == "unavailable":
            assert queue.read(SERVING_QUEUE, candidate).state == "queued"
            assert worker.run_once()
            assert starts == ["started"]
            assert queue.read(SERVING_QUEUE, candidate).result == {"served": served.to_json()}
        else:
            assert queue.read(SERVING_QUEUE, candidate).state == "failed"
        assert not worker.run_once()
        assert control.coordination.served_models.read(ScenarioModel("math")) == served


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(waves=st.lists(st.integers(1, 4), min_size=1, max_size=3))
@example(waves=[2])
@example(waves=[1, 3, 2])
def test_candidate_start_coalesces_only_requests_already_present_at_each_launch(waves):
    with startup_history(slots=2) as (control, worker, runtime, _), pytest.MonkeyPatch.context() as monkeypatch:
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

        offset = 0
        for launch, size in enumerate(waves, 1):
            pending = [request(i) for i in range(offset, offset + size)]
            for item in pending:
                assert serve(item).result == {"served": served.to_json()}
            assert starts == ["math"] * launch
            offset += size
        worker.queue.append(NewWork(SERVING_QUEUE, "standalone", "math", SERVE_ARTIFACT_KIND, payload))
        assert serve("standalone").result == {"served": served.to_json()}
        assert starts == ["math"] * (len(waves) + 1)


@pytest.mark.integration
def test_a_specific_startup_error_is_cleared_when_a_later_redeploy_becomes_ready(stoppable):
    control, worker, runtime = stoppable
    runtime.fail_start = True
    runtime.release.set()
    control.lifecycle.create_scenario("math")
    assert worker.run_once()
    inference = inference_app_for(control, worker)

    async def run() -> None:
        async with TestClient(TestServer(inference)) as client:
            status = await (await client.get(STATUS)).json()
            assert (status["state"], status["error"]) == (
                "failed",
                "--language-model-only does not support this model",
            )
            assert not control.coordination.served_models.read_scenario("math")
            runtime.fail_start = False
            control.serving.redeploy("math")
            assert await asyncio.to_thread(worker.run_once)
            ready = await (await client.get(STATUS)).json()
            assert ready["state"] == "ready" and ready["error"] is None
            assert ready["artifact_id"] == status["artifact_id"]

    asyncio.run(run())


def stop_all_serving(control, worker, runtime):
    served = serve_math(control, worker, runtime)
    assert set(control.coordination.served_models.read_scenario("math").values()) == {served}
    assert control.lifecycle.registry.get_or_create("math").serving_artifact_id() == served.artifact_id
    assert control.serving.set_served("math", {}) == {"served": {}}
    return served.artifact_id, served


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(tracked=st.booleans(), enabled=st.booleans(), keep_policy=st.booleans())
@example(tracked=True, enabled=True, keep_policy=True)
@example(tracked=False, enabled=False, keep_policy=True)
@example(tracked=True, enabled=False, keep_policy=True)
@example(tracked=False, enabled=True, keep_policy=True)
@example(tracked=True, enabled=True, keep_policy=False)
def test_early_retirement_requires_tracking_and_consent_at_selection_and_claim(tracked, enabled, keep_policy):
    with startup_history() as (control, worker, runtime, _), pytest.MonkeyPatch.context() as patch:
        runtime.handler.tracks_requests = tracked
        patch.setattr(runtime, "retire_when_idle", lambda url: enabled)
        _, served = stop_all_serving(control, worker, runtime)
        routes = control.coordination.served_models
        now = worker.queue.current_time()
        patch.setattr(worker.queue.database, "current_time", lambda: now)
        [pending] = routes.due_stops(float("inf"))
        assert pending.stop_after > now
        selected = tracked and enabled
        pending = ScheduledStop(served, now + 2)
        routes.schedule_stop(pending, control_lease_number=control.lifecycle.publisher.lease_number)
        if not keep_policy:
            with patch.context() as queue_only:
                queue_only.setattr(worker.queue, "take", lambda *a, **kw: None)
                assert not worker.run_once()
            enabled = False
        assert worker.run_once() is selected
        early = selected and keep_policy
        assert runtime.stops == ([served] if early else [])
        assert routes.due_stops(float("inf")) == (() if early else (pending,))
        assert not worker.run_once()
        if not early:
            now = pending.stop_after
            assert worker.run_once()
        assert runtime.stops == [served] and not worker.run_once()
        assert routes.due_stops(float("inf")) == ()


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(attempts=st.integers(1, 4), timing=st.sampled_from(["before", "across", "deadline"]))
@example(attempts=3, timing="before")
@example(attempts=1, timing="across")
@example(attempts=3, timing="deadline")
def test_stop_retry_budget_depends_on_when_each_attempt_began_not_when_it_failed(attempts, timing):
    with startup_history() as (control, worker, runtime, _), pytest.MonkeyPatch.context() as patch:
        runtime.handler.tracks_requests = True
        patch.setattr(runtime, "retire_when_idle", lambda url: True)
        patch.setitem(worker.queue.max_attempts, SERVING_QUEUE, attempts)
        patch.setattr(worker, "first_deferral_seconds", 1.0)
        _, served = stop_all_serving(control, worker, runtime)
        routes = control.coordination.served_models
        now = worker.queue.current_time()
        stop = ScheduledStop(served, now + 2 ** (attempts - 1))
        routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
        patch.setattr(worker.queue.database, "current_time", lambda: now)
        if timing == "deadline":
            with patch.context() as queue_only:
                queue_only.setattr(worker.queue, "take", lambda *a, **kw: None)
                assert not worker.run_once()
            now = stop.stop_after

        def unavailable(served):
            nonlocal now
            if timing == "across":
                now = stop.stop_after
            raise RuntimeError("the engine is unavailable")

        with patch.context() as outage:
            outage.setattr(runtime, "stop_serving", unavailable)
            early = {"before": attempts, "across": 1, "deadline": 0}[timing]
            for _ in range(early):
                assert now < stop.stop_after and worker.run_once()
                [item] = worker.queue.items(SERVING_QUEUE, kind=STOP_SERVING_KIND)
                assert item.state == "queued"
                now = item.available_at
            assert now == stop.stop_after
            for _ in range(attempts - 1):
                assert worker.run_once()
            if timing == "deadline":
                assert worker.run_once()
        if timing != "deadline":
            assert worker.run_once() and runtime.stops == [served]
            assert routes.due_stops(float("inf")) == ()
        assert not worker.run_once()
        [item] = worker.queue.items(SERVING_QUEUE, kind=STOP_SERVING_KIND)
        assert item.state == ("failed" if timing == "deadline" else "finished")
        assert item.attempt_count == early + attempts


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(extra=st.lists(st.sampled_from(["idle", "disabled", "unknown", "due"]), max_size=12))
@example(extra=[])
@example(extra=["due", "idle", "unknown", "disabled"])
def test_one_round_batches_deadline_and_idle_stops_without_per_endpoint_lookups(extra):
    with startup_history() as (control, worker, runtime, _), pytest.MonkeyPatch.context() as monkeypatch:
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
        expected = {"due": SERVING_QUEUE, "idle": None, "other-idle": None}
        for index, kind in enumerate(extra):
            name = f"extra-{index}"
            served = ServedArtifact(name, f"http://{kind}", name)
            stop = ScheduledStop(served, now if kind == "due" else now + 3600)
            routes.schedule_stop(stop, control_lease_number=control.lifecycle.publisher.lease_number)
            if kind in ("idle", "due"):
                expected[name] = SERVING_QUEUE if kind == "due" else None
        queued = []
        monkeypatch.setattr(worker.queue, "append_many", queued.extend)
        monkeypatch.setattr(routes, "has_requests", lambda served: pytest.fail("looked up one endpoint"))
        assert not worker.run_once()
        selected = {work.payload["served"]["artifact_id"]: work.serial_key for work in queued}
        assert selected == expected and len(queued) == len(expected)


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(count=st.integers(1, 5))
@example(count=1)
def test_every_call_registered_after_early_selection_must_drain_before_retirement(count):
    with startup_history() as (control, worker, runtime, _), pytest.MonkeyPatch.context() as monkeypatch:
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
            calls.extend(routes.begin_request("math", served) for _ in range(count))
            routes.delete(key, control_lease_number=lease_number)
            return appended

        monkeypatch.setattr(worker.queue, "append_many", append_and_begin_call)
        assert worker.run_once() and not runtime.stops
        # Neither a route nor a new schedule protects the endpoint: only the new call does.
        assert not routes.is_referenced(served) and routes.due_stops(float("inf")) == (stop,)
        assert len(set(calls)) == count and None not in calls
        for call in calls[:-1]:
            routes.end_request(call)
            assert routes.has_requests(served) and not runtime.stops
        routes.end_request(calls[-1])
        assert not routes.has_requests(served)
        later = now + worker.first_deferral_seconds
        assert later < stop.stop_after
        monkeypatch.setattr(worker.queue.database, "current_time", lambda: later)
        assert worker.run_once() and runtime.stops == [served]
        assert routes.due_stops(float("inf")) == () and len(calls) == count


@pytest.mark.integration
@pytest.mark.parametrize("fails", [True, False])
def test_http_request_tracking_survives_withdrawal_then_releases_after_answer_or_timeout(startup, monkeypatch, fails):
    control, worker, runtime, app = startup
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(Answer, "tracks_requests", True)
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    routes = control.coordination.served_models
    served = serve_math(control, worker, runtime)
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
            assert not routes.has_requests(served)
            assert not routes.is_referenced(served)
            if not fails:
                assert (await response.json())["choices"][0]["message"]["content"] == "ready"

    asyncio.run(run())
    assert not routes.has_requests(served)
    assert worker.run_once() and runtime.stops == [served]
    assert not worker.run_once() and not routes.due_stops(float("inf"))


@pytest.mark.integration
def test_a_withdrawn_route_waits_for_stream_cleanup_even_after_every_other_replica_releases(startup, monkeypatch):
    control, worker, runtime, app = startup
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    runtime.handler.tracks_requests = True
    monkeypatch.setattr(Answer, "tracks_requests", True)
    routes = control.coordination.served_models
    served = serve_math(control, worker, runtime)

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
            others = [routes.begin_request("math", served) for _ in range(3)]
            assert None not in others and len(set(others)) == 3
            request = asyncio.ensure_future(
                client.post("/v1/chat/completions", headers={"x-reef-scenario": "math"}, json={**CHAT, "stream": True})
            )
            await closing.wait()
            control.serving.set_served("math", {})
            assert routes.begin_request("math", served) is None
            for other in reversed(others):
                routes.end_request(other)
                assert routes.has_requests(served)
            assert routes.has_requests(served)
            assert not worker.run_once() and not runtime.stops
            finish.set()
            response = await request
            assert response.status == 200
            assert b"data: [DONE]" in await response.read()
        assert not routes.has_requests(served)

    asyncio.run(run())
    assert worker.run_once() and runtime.stops == [served]


@pytest.mark.integration
def test_lost_replica_registrations_expire_only_at_the_original_stop_deadline(startup, monkeypatch):
    control, worker, runtime, _ = startup
    monkeypatch.setattr(runtime, "retire_when_idle", lambda url: True)
    runtime.handler.tracks_requests = True
    served = serve_math(control, worker, runtime)
    routes = control.coordination.served_models
    active = routes.begin_request("math", served)
    lost = routes.begin_request("math", served)
    assert active and lost and active != lost
    control.serving.set_served("math", {})
    assert not worker.run_once()
    [stop] = routes.due_stops(float("inf"))
    routes.end_request(active)
    monkeypatch.setattr(worker.queue, "current_time", lambda: stop.stop_after - 0.01)
    assert not worker.run_once() and routes.has_requests(served)
    assert routes.due_stops(float("inf")) == (stop,)
    monkeypatch.setattr(worker.queue, "current_time", lambda: stop.stop_after)
    assert worker.run_once() and runtime.stops == [served]
    assert not routes.has_requests(served)


def deployment(tmp_path, runtime, backends=None):
    """Restart control and inference on durable SQLite coordination and the previous artifact store."""
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    coordination = open_coordination("sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None)
    return start_services(tmp_path, live, backends=backends, coordination=coordination)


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
def test_a_withdrawn_engine_group_reuses_the_same_slot_but_never_serves_a_stale_load(tmp_path):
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

        models = {served.model_name}
        for generation in range(2, 5):
            assert control.serving.set_served("math", {}) == {"served": {}}
            assert not worker.run_once()
            assert not worker.release_due and list(runtime.bindings) == [full(1)]
            assert runtime.bindings[full(1)].route == served
            routes.schedule_stop(
                ScheduledStop(served, 0), control_lease_number=control.lifecycle.publisher.lease_number
            )
            assert worker.run_once()
            assert runtime.bindings == {} and worker.activated == {} and list(runtime.idle) == [full(1)]
            control.serving.set_served("math", {artifact_id: 100})
            assert worker.run_once()
            restored = routes.read_scenario("math")["active"]
            assert restored == runtime.bindings[full(1)].route and restored.url == served.url
            assert restored.model_name not in models
            assert len(launcher.engines[full(1)].backend.loads()) == generation and not launcher.stopped
            models.add(restored.model_name)
            served = restored
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
def test_duplicate_due_stops_do_not_requeue_and_standby_maintenance_resumes_at_the_throttle_boundary(
    startup, monkeypatch
):
    control, worker, runtime = startup[:3]
    served = serve_math(control, worker, runtime)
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
    replacement = PausedRuntime()
    standby = standby_worker(control, worker, replacement)
    now = time.monotonic()

    class Clock:
        @staticmethod
        def monotonic():
            return now

    monkeypatch.setattr(serving, "time", Clock)
    requeues = 0

    def counted_requeue():
        nonlocal requeues
        requeues += 1

    monkeypatch.setattr(standby, "requeue_expired", counted_requeue)
    try:
        assert not standby.run_once()
        assert not standby.run_once()
        assert requeues == 1
        now += 4.99
        assert not standby.run_once() and requeues == 1
        now += 0.02
        assert not standby.run_once() and requeues == 2
        assert standby.owner is None and replacement.opens == 0
    finally:
        standby.stop()


@pytest.mark.integration
def test_dropped_adapter_recovery_retries_the_latest_generation_without_disturbing_a_healthy_peer(
    tmp_path, monkeypatch
):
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
    control, worker = start_services(tmp_path, live)
    coordination = control.coordination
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

        # A second drop supersedes the first while the acknowledgment is outstanding.
        latest = runtime.drop_scenario("alpha")
        assert latest > drop_gen
        assert worker.run_once()
        assert recover_calls == 2
        assert routes.read_scenario("alpha") == {}
        assert routes.read_scenario("beta") == beta_routes
        assert "alpha" not in worker.activated
        assert worker.activated["beta"] == beta_route.artifact_id
        assert runtime.acknowledged == [{"alpha": latest}]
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
        runtime.fail_scenarios.clear()
        control.serving.redeploy("alpha")
        assert worker.run_once()
        new = routes.read_scenario("alpha")["active"]
        assert new.artifact_id == alpha_route.artifact_id and new.model_name != alpha_route.model_name
        assert runtime.activation_calls == ["alpha", "alpha"] and routes.read_scenario("beta") == beta_routes
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
def test_cancelling_during_registration_releases_the_late_request_and_allows_the_next_call(startup, monkeypatch):
    control, worker, runtime, _ = startup
    routes = control.coordination.served_models
    served = serve_math(control, worker, runtime)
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
            assert not routes.has_requests(served)
            monkeypatch.setattr(routes, "begin_request", register)
            async with ServedModelsCache(routes).hold("math", served, tracked=True):
                assert routes.has_requests(served)
                control.serving.set_served("math", {})
                assert routes.begin_request("math", served) is None
                assert routes.has_requests(served)

    asyncio.run(run())
    assert not routes.has_requests(served)


@pytest.mark.integration
@pytest.mark.parametrize("before_recovery", [False, True])
def test_priority_notifications_deduplicate_and_publish_in_demand_order_across_restart(
    startup, monkeypatch, before_recovery
):
    from aiohttp import web

    from reef.control.api.app import PreloadPriorityListener
    from reef.deploy.server.services import ServingPriorityListener
    from reef.inference.api.row_selection import RowSelection
    from reef.inference.api.startup_status import StartupStatus

    control, worker, runtime, _ = startup
    coordination = control.coordination
    routes, requests = coordination.served_models, coordination.serving_requests
    runtime.release.set()
    monkeypatch.setattr(runtime, "adopt", lambda served: False)
    names = ("s0", "s1", "s2", "s3")
    for name in names:
        control.lifecycle.create_scenario(name)
    while worker.run_once():
        pass
    original = {name: routes.read_scenario(name)["active"].artifact_id for name in names}
    assert all(requests.current_request(name).state == "finished" for name in names)
    worker.stop()
    replacement = PausedRuntime()
    replacement.release.set()
    monkeypatch.setattr(replacement, "adopt", lambda served: False)
    standby = standby_worker(control, worker, replacement)
    queue = coordination.work_queue
    try:
        if not before_recovery:
            standby.owner = serving.ServingLease.acquire(
                queue, standby.worker_id, standby.live.runtime_lifecycle, standby.stopped
            )
            assert standby.owner is not None
            requests.recover_completed(
                standby.owner.item, standby.worker_id, stop_delay_seconds=standby.stop_delay_seconds, kept=()
            )
            standby.recovered = True
            assert all(not routes.read_scenario(name) for name in names)
        before = queue.announcements(SERVING_QUEUE)
        if before_recovery:
            for name in ("missing", "s2", "s2"):
                standby.prioritize_scenario(name)
        else:
            cache = ServedModelsCache(routes)
            status = StartupStatus(cache, requests, FixedEngineClients(Answer()), RegisteredScenarios(worker.backends))
            listener = PreloadPriorityListener(None, standby)
            selection = RowSelection(cache, status, on_starting=listener)
            listener.scenario_starting("missing")
            with pytest.raises(web.HTTPServiceUnavailable) as exc_info:
                asyncio.run(selection.resolve("s2", CHAT, name=None, refresh=True))
            assert exc_info.value.headers["Retry-After"] == "30"
            assert "inference_starting" in (exc_info.value.text or "")
            ServingPriorityListener(standby).scenario_starting("s2")
        assert queue.announcements(SERVING_QUEUE) > before
        assert list(standby.priority_scenarios) == ["missing", "s2"]
        published = set()
        for expected in ("s2", "s0", "s1", "s3"):
            assert standby.run_once()
            published.add(expected)
            assert {name for name in names if routes.read_scenario(name)} == published
            assert routes.read_scenario(expected)["active"].artifact_id == original[expected]
            assert requests.current_request(expected).state == "finished"
        assert not standby.run_once() and not standby.priority_scenarios_set
    finally:
        standby.stop()


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(background=st.integers(2, 5), duplicates=st.integers(1, 5))
@example(background=2, duplicates=1)
def test_priority_survives_a_blocked_serial_key_and_other_scenarios_keep_fifo_order(background, duplicates):
    from reef.core.work.inference import serving_serial_key

    with startup_history() as (_, worker, runtime, _):
        runtime.release.set()
        queue = worker.queue
        names = [f"s{i}" for i in range(background)]
        target = f"s{background}"

        def enqueue(name, suffix):
            queue.append(
                NewWork(SERVING_QUEUE, f"{name}-{suffix}", name, SERVING_KIND, {}, serial_key=serving_serial_key(name))
            )

        enqueue(target, "running")
        running = queue.take(SERVING_QUEUE, "other-worker", [SERVING_KIND])
        assert running is not None and running.id == f"{target}-running"
        for name in [*names, target]:
            enqueue(name, "queued")
        worker.prioritize_scenario("missing")
        for _ in range(duplicates):
            worker.prioritize_scenario(target)
        first = worker.take_next()
        assert first is not None and first.scenario == names[0]
        assert list(worker.priority_scenarios) == [target] and worker.priority_scenarios_set == {target}
        queue.finish(SERVING_QUEUE, running.id, "other-worker", {}, claim=running)
        second = worker.take_next()
        assert second is not None and second.scenario == target and second.id == f"{target}-queued"
        assert not worker.priority_scenarios and not worker.priority_scenarios_set
        assert [worker.take_next().scenario for _ in names[1:]] == names[1:]
        assert worker.take_next() is None
