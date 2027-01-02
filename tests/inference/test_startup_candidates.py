"""Engines that serve a candidate for the rollouts of an evaluation."""

from __future__ import annotations

import threading

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, candidate_item_id, rollout_item_id
from reef.core.work.inference import (
    INFERENCE_OWNER_QUEUE,
    SERVE_ARTIFACT_KIND,
    SERVING_QUEUE,
    ScenarioModel,
)
from reef.core.work.queue import NewWork
from reef.inference.startup import StartupStoppedError, stopping
from tests.support.inference_startup import serve_math, startup_history
from tests.support.queue_transport import expire_lease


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
