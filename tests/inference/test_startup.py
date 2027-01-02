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

from reef.artifact.artifact import Artifact
from reef.artifact.backend import RepositoryBackend
from reef.artifact.components import ComponentSpec, TextFileTree
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.scenario.live_objects import LiveObjects, close_runtimes
from reef.control.scenario.registration import ModelStart
from reef.control.workers import serving
from reef.control.workers.serving import ServingWorker
from reef.core.errors import ScenarioDeletedError
from reef.core.http.wire import ARTIFACT_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.work.inference import (
    INFERENCE_OWNER_QUEUE,
    REDEPLOY,
    REPLACED,
    SERVING_KIND,
    SERVING_QUEUE,
    ScenarioModel,
    ScheduledStop,
)
from reef.core.work.queue import NewWork
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.startup_status import RegisteredScenarios
from reef.inference.engine_clients import DeploymentEngineClients
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.http import InferenceProxyRuntime
from reef.inference.lifecycle import RuntimeLifecycle
from reef.inference.null import NullInferenceRuntime
from reef.inference.serving import FullWeightServingRuntime, OpenedEngines
from reef.inference.types import InferenceOwnerLostError, RuntimeContractError
from reef.storage.coordination.work_queue import WorkLeaseLostError
from tests.support.artifact_backend_plugin import TestArtifactBackend
from tests.support.inference_app import build_inference_app
from tests.support.inference_startup import (
    CHAT,
    Answer,
    PausedRuntime,
    deployment,
    inference_app_for,
    serve_math,
    standby_worker,
    start_services,
    startup_history,
    stop_all_serving,
)
from tests.support.polling import wait_until
from tests.support.runtime_stubs import (
    DeclaredFacts,
    RunningEngines,
    StubInferenceRuntime,
    StubTrainingComponent,
    live_objects,
)
from tests.support.serving import Engines, publish_loaded, take_inference_owner

STATUS = "/reef/scenarios/math/inference/status"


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


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(slots=st.integers(1, 2), scenarios=st.integers(1, 3), becomes_ready=st.booleans())
@example(slots=1, scenarios=1, becomes_ready=False)
def test_a_stop_ends_running_starts_and_gives_their_requests_back(slots, scenarios, becomes_ready):
    """An engine can take an hour to start, and a supervisor kills a process that does not stop in 30 seconds. So a
    stop waits for no start. Its request is not failed: the next worker serves it. A drain lets a start finish."""
    names = ("math", "code", "extra")[:scenarios]
    with startup_history(slots=slots) as (control, worker, runtime, _):
        for name in names:
            control.lifecycle.create_scenario(name)
        worker.start()
        assert runtime.entered.wait(30)
        wait_until(lambda: runtime.running == min(slots, scenarios))
        if becomes_ready:
            runtime.release.set()
            assert worker.drain(30)
        stopping = threading.Thread(target=worker.stop)
        stopping.start()
        stopping.join(30)
        assert not stopping.is_alive() and runtime.running == 0
        requests = [control.coordination.serving_requests.current_request(name) for name in names]
        states = [request.state for request in requests]
        assert {request.error for request in requests} <= {None, "the worker stopped"}
        finished = len(runtime.activated) if becomes_ready else 0
        assert sorted(states) == ["finished"] * finished + ["queued"] * (scenarios - finished)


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
