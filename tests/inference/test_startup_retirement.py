"""When an inference engine stops: withdrawn routes, last calls, deadlines and idle pools."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.workers import serving
from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    SERVE_ARTIFACT_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    ScenarioModel,
    ScheduledStop,
)
from reef.core.work.queue import NewWork
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.engine_groups import EngineGroupLauncher, EngineGroupsRuntime, GroupBinding
from reef.inference.serving import FullWeightServingRuntime
from reef.inference.types import InferenceStream
from reef.protocol.base import MessageError
from reef.storage.coordination.work_queue import WorkLeaseLostError
from tests.support.inference_startup import (
    CHAT,
    Answer,
    PausedRuntime,
    deployment,
    full,
    serve_math,
    standby_worker,
    startup_history,
    stop_all_serving,
)
from tests.support.polling import wait_until
from tests.support.runtime_stubs import (
    RunningEngines,
)
from tests.support.serving import Engines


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
