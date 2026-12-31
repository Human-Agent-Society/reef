"""Behavior of concurrent scenario opens, route recovery and evaluation starts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.workers import serving
from reef.core.artifact_selection import ArtifactSelection
from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    SERVE_ARTIFACT_KIND,
    SERVING_KIND,
    STOP_SERVING_KIND,
    ScheduledStop,
    ServeArtifactRequest,
    ServeArtifactResult,
    ServePayload,
    ServeRequest,
)
from reef.execution.workers import ItemDeferredError


def serving_worker():
    worker = serving.ServingWorker(
        SimpleNamespace(runtime=Mock(serving_slots=2, inference_timeout_s=60)),
        Mock(),
        Mock(),
        worker_id="owner",
    )
    worker.owner = Mock(lease_lost=Event())
    worker.owner.lifecycle.runtime.dropped_scenarios.return_value = {}
    worker.routes.due_stops.return_value = ()
    worker.routes.due_or_idle_stops.return_value = ()
    worker.queue.current_time.return_value = 0.0
    return worker


# Fixes: d6a98e2a5
@settings(max_examples=10, deadline=None)
@given(st.lists(st.integers(1, 3), min_size=2, max_size=5))
def test_opens_overlap_across_scenarios_and_share_a_repository_within_each(copies):
    worker = serving_worker()
    opened = Barrier(len(copies), timeout=5)
    backends = {f"s{i}": Mock() for i in range(len(copies))}
    for backend in backends.values():
        backend.current.side_effect = opened.wait
    worker.backends = backends.__getitem__
    scenarios = [name for name, count in zip(backends, copies, strict=True) for _ in range(count)]
    with ThreadPoolExecutor(len(scenarios)) as pool:
        repositories = list(pool.map(worker.repository, scenarios))
    for name, backend in backends.items():
        backend.current.assert_called_once_with()
        selected = [repo for key, repo in zip(scenarios, repositories, strict=True) if key == name]
        assert all(repo is selected[0] and repo.backend is backend for repo in selected)


# Fixes: 03a4c75a1, fc530dd7f
@settings(max_examples=24, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=10))
@example([(False, True), (True, True), (True, False)])
def test_new_owner_drops_other_urls_before_start_and_keeps_only_adopted_routes(cases):
    worker = serving_worker()
    runtime = worker.owner.lifecycle.runtime
    previous = tuple(
        ServedArtifact(f"a{i}", "http://local" if local else "http://old", f"model{i}")
        for i, (local, _) in enumerate(cases)
    )
    local = tuple(route for route in previous if route.url == "http://local")
    live = tuple(route for route, (_, running) in zip(previous, cases, strict=True) if running)
    worker.routes.all_served.return_value = previous
    runtime.handler_for.side_effect = lambda url: runtime if url == "http://local" else None
    runtime.adopt.side_effect = live.__contains__
    changes = []
    worker.requests.recover_completed.side_effect = lambda *args, kept, **kwargs: changes.append(kept)
    worker.owner.open_runtime.side_effect = lambda: changes.append("open")

    with patch.object(serving.QueueWorker, "run_once", return_value=False):
        worker.run_once()
        worker.run_once()
    expected = [local] if len(local) < len(previous) else []
    assert changes == [*expected, "open", tuple(route for route in local if route in live)]
    assert tuple(call.args[0] for call in runtime.adopt.call_args_list) == local


# Fixes: 52ec060dd
@settings(max_examples=20, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 10), st.sampled_from(["a", "b"])), min_size=2, max_size=12))
@example([(0, "a"), (0, "a"), (1, "a"), (3, "b"), (1, "b")])
def test_only_older_requests_for_the_same_candidate_share_a_start(arrivals):
    worker = serving_worker()
    starts = []

    def start(scenario, candidate, runtime):
        artifact = candidate.selection.components["weights"]
        starts.append(artifact)
        return ServeArtifactResult(ServedArtifact(artifact, "http://local", f"run{len(starts)}"))

    worker.serve_artifact = start
    last = {}
    expected = []
    for sequence, (delay, artifact) in enumerate(arrivals, start=11):
        created = sequence - delay - 1
        candidate = ServeArtifactRequest(ArtifactSelection({"weights": artifact}), "weights")
        item = SimpleNamespace(
            id=f"item{sequence}",
            kind=SERVE_ARTIFACT_KIND,
            scenario="math",
            payload=candidate.to_json(),
            created_sequence=created,
            changed_sequence=sequence,
        )
        if artifact not in last or created >= last[artifact][0]:
            expected.append(artifact)
            last[artifact] = sequence, f"run{len(expected)}"
        served = ServeArtifactResult.from_json(worker.serve_item(item, Event())).served
        assert served == ServedArtifact(artifact, "http://local", last[artifact][1])
        assert starts == expected


# Fixes: 08b3446b7
@settings(max_examples=18, deadline=None)
@given(st.integers(0, 20), st.booleans(), st.booleans())
@example(6, True, False)
def test_candidate_without_snapshot_prefers_pending_config_to_its_older_publication(replicas, pending, frozen):
    worker = serving_worker()
    worker.repository = Mock()
    runtime = worker.owner.lifecycle.runtime
    runtime.serve_artifact.return_value = None
    selection = ArtifactSelection({"weights": "checkpoint"})
    published = {"weights": {"min_replicas": replicas}}
    newest = {"weights": {"min_replicas": replicas + 1}}
    snapshot = {"weights": {"min_replicas": replicas + 2}} if frozen else None
    request = ServeRequest("checkpoint", selection, (), {}, newest)
    item = SimpleNamespace(kind=SERVING_KIND, payload=ServePayload(request).to_json())
    worker.routes.read_serving_config.return_value = published
    worker.requests.current_request.return_value = item if pending else None
    candidate = ServeArtifactRequest(selection, "weights", serving_config=snapshot)
    with patch.object(serving, "scenario_components"):
        worker.serve_artifact("math", candidate, runtime)
    assert runtime.serve_artifact.call_args.kwargs["serving_config"] == (
        snapshot or (newest if pending else published)
    )
    runtime.apply_serving_config.assert_not_called()


# Fixes: 56b313b43
@settings(max_examples=18, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=8), st.booleans())
@example([True, False, True], False)
def test_a_retirement_invalidates_only_scenarios_that_must_reactivate_the_stopped_endpoint(same_url, referenced):
    worker = serving_worker()
    worker.repository = Mock()
    runtime = worker.owner.lifecycle.runtime
    runtime.serving_slots = 1
    stopped = ServedArtifact("a", "http://old", "model")
    other = ServedArtifact("a", "http://other", "model")
    bindings = {f"s{i}": stopped if same else other for i, same in enumerate(same_url)}
    runtime.served_artifact.side_effect = lambda artifact, scenario: bindings.get(scenario)
    runtime.stop_serving.side_effect = lambda served: bindings.update(
        {key: None for key, value in bindings.items() if value == served}
    )
    worker.activated.update(dict.fromkeys(bindings, "a"))
    stop = ScheduledStop(stopped, 1.0)
    worker.routes.due_stops.return_value = (stop,)
    worker.routes.is_referenced.return_value = referenced
    # The stop was already due when queued. A later clock rollback cannot make it early.
    item = SimpleNamespace(kind=STOP_SERVING_KIND, payload=stop.to_json(), created_at=stop.stop_after)
    worker.serve_item(item, Event())
    assert runtime.stop_serving.call_count == int(not referenced)
    assert set(worker.activated) == {key for key, value in bindings.items() if value is not None}

    request = ServeRequest("a", ArtifactSelection({"weights": "a"}), (), {}, {})
    with patch.object(serving, "scenario_components"), patch.object(serving, "activate_snapshot") as activate:
        activate.side_effect = lambda components, artifact, runtime, scenario: bindings.update({scenario: stopped})
        for key in bindings:
            worker.start_request(SimpleNamespace(scenario=key, progress=[]), request, runtime, lambda: None)
        assert [call.args[-1] for call in activate.call_args_list] == [
            f"s{i}" for i, same in enumerate(same_url) if same and not referenced
        ]


# Fixes: 2e518e9ab
def test_queued_stop_rechecks_policy_tracking_and_active_calls_until_its_deadline():
    served = ServedArtifact("a", "http://old", "model")
    stop = ScheduledStop(served, 1.0)
    for created, now, policy, tracking, active in product(
        (0.0, 1.0, 2.0), (0.0, 1.0, 2.0), (False, True), (False, True), (False, True)
    ):
        worker = serving_worker()
        runtime = worker.owner.lifecycle.runtime
        runtime.retire_when_idle.return_value = policy
        runtime.handler_for.return_value = SimpleNamespace(tracks_requests=tracking)
        worker.routes.due_stops.return_value = (stop,)
        worker.routes.is_referenced.return_value = False
        worker.routes.has_requests.return_value = active
        worker.queue.current_time.return_value = now
        item = SimpleNamespace(kind=STOP_SERVING_KIND, payload=stop.to_json(), created_at=created)
        if created >= stop.stop_after or now >= stop.stop_after or (policy and tracking and not active):
            worker.serve_item(item, Event())
            runtime.stop_serving.assert_called_once_with(served)
        else:
            with pytest.raises(ItemDeferredError):
                worker.serve_item(item, Event())
            runtime.stop_serving.assert_not_called()


@settings(max_examples=40, deadline=None)
@given(
    st.floats(0, 1e10),
    st.floats(0, 1e10),
    st.floats(0, 1e10),
    st.integers(0, 10000),
)
@example(0.9, 1.5, 1.0, 3)
@example(0.03, 0.03, 0.29, 0)
@example(200.0, 150.0, 1000.0, 0)
def test_deferred_stop_uses_one_clock_read_and_never_rounds_past_the_deadline(now, later, deadline, count):
    worker = serving_worker()
    stop = ScheduledStop(ServedArtifact("a", "http://old", "model"), deadline)
    item = SimpleNamespace(kind=STOP_SERVING_KIND, id="stop", payload=stop.to_json(), deferred_attempt_count=count)
    worker.queue.current_time.side_effect = [now, later]
    worker.defer(item, "waiting for the endpoint to drain")
    available = worker.queue.give_back.call_args.kwargs["available_at"]
    backoff = min(worker.first_deferral_seconds * 2 ** min(count, 32), worker.max_deferral_seconds)
    assert now <= available <= now + backoff
    assert available == max(now, min(deadline, now + backoff))
    worker.queue.current_time.assert_called_once_with()
