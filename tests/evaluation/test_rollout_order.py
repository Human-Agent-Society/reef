"""The order in which the evaluation worker takes the rollouts of several evaluations, and the wait of a retry."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any, cast

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.storage.coordination.work_queue import WorkQueue
from tests.support.coordination import memory_coordination
from tests.support.rollout_worker import UnreachableEndpoints, rollout

START = 1_000_000.0


def evaluation_of(item: WorkItem) -> str:
    return item.id.split(":")[1]


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    failing=st.integers(1, 6),
    passing=st.integers(1, 4),
    slots=st.integers(1, 4),
    run_seconds=st.lists(st.integers(1, 50), min_size=1, max_size=6),
)
@example(failing=6, passing=1, slots=1, run_seconds=[1])
def test_a_failing_evaluation_never_starves_the_one_behind_it(
    failing: int, passing: int, slots: int, run_seconds: list[int]
) -> None:
    queue: WorkQueue = memory_coordination().work_queue
    clock = [START]
    cast(Any, queue).database.current_time = lambda: clock[0]
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="w", slots=slots)
    # The suite removes the wait from the class (``quick_worker_polls``).
    worker.retry_delay_seconds = 30.0
    for evaluation_id, count in (("bad", failing), ("good", passing)):
        for repeat in range(count):
            item_id = replace(rollout(repeat), evaluation_id=evaluation_id).item_id()
            queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", EVALUATION_ROLLOUT_KIND, {}))

    held: list[tuple[float, WorkItem]] = []
    failed_at: dict[str, float] = {}
    takes: list[WorkItem] = []
    while any(not item.final for item in queue.items(EVALUATIONS_QUEUE)):
        while len(held) < slots:
            ready = {
                evaluation_of(item)
                for item in queue.items(EVALUATIONS_QUEUE)
                if item.state == "queued" and item.available_at <= clock[0]
            }
            running = Counter(evaluation_of(item) for _, item in held)
            item = worker.take_next()
            assert (item is None) == (not ready)
            if item is None:
                break
            assert running[evaluation_of(item)] == min(running[name] for name in ready)
            if item.id in failed_at:
                wait = worker.retry_delay_seconds * 2 ** (item.attempt_count - 2)
                assert clock[0] >= failed_at[item.id] + min(wait, worker.retry_delay_max_seconds)
            held.append((clock[0] + run_seconds[len(takes) % len(run_seconds)], item))
            takes.append(item)
        if not held:
            clock[0] = min(item.available_at for item in queue.items(EVALUATIONS_QUEUE) if item.state == "queued")
            continue
        held.sort(key=lambda run: run[0])
        ended_at, item = held.pop(0)
        clock[0] = max(clock[0], ended_at)
        if evaluation_of(item) == "good":
            worker.finish_item(item, {})
        else:
            failed_at[item.id] = clock[0]
            worker.fail(item, "the sandbox was lost", retryable=True)

    # A rollout here ends before its lease of 60 seconds does, so each one keeps its worker.
    names = [evaluation_of(item) for item in takes]
    # With two slots the second evaluation starts at once. With one, it starts after the first attempts of the first.
    assert names.index("good") <= (1 if slots > 1 else failing)
    if slots == 1:
        assert all(item.attempt_count == 1 for item in takes[: names.index("good")])


@pytest.mark.property
def test_a_failed_rollout_waits_30_seconds_doubled_up_to_10_minutes(
    quick_worker_polls: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()
    queue = memory_coordination().work_queue
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="w")
    queue.append(NewWork(EVALUATIONS_QUEUE, "r", "s", EVALUATION_ROLLOUT_KIND, {}))
    item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
    assert item is not None
    waits = [worker.retry_delay(replace(item, attempt_count=attempt)) for attempt in range(1, 8)]
    assert waits == [30.0, 60.0, 120.0, 240.0, 480.0, 600.0, 600.0]
    # A stop of a worker and a wait for capacity give the attempt back, so they make no later retry wait longer.
    for given_back in range(1, 6):
        returned = replace(item, attempt_count=given_back + 1, stopped_attempt_count=given_back)
        assert worker.retry_delay(returned) == 30.0
        assert worker.retry_delay(replace(returned, attempt_count=given_back + 2)) == 60.0
