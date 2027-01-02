"""Templates that a service outside Reef builds: the slot is free between checks, and the attempt keeps its deadline."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.evaluation import EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND, template_item_id
from reef.core.work.queue import ATTEMPT_DEADLINE, NewWork
from reef.evaluation.service.task_templates import TaskTemplateBuilder, TemplatePendingError
from reef.evaluation.service.template_worker import (
    TEMPLATE_LAST_CHECK_S,
    TEMPLATE_MAX_PENDING_S,
    TEMPLATE_MIN_PENDING_S,
    TEMPLATE_WAIT_S,
    TaskTemplateWorker,
    next_check,
)
from reef.execution.workers import WorkerStoppedError
from reef.protocol.base import ReefError
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.rollout_worker import OwnedEndpoints, e2b_rollout


class ScriptedBuilder(TaskTemplateBuilder):
    """Raises or returns the outcome of each task in ``outcomes``, and keeps the arguments of each call."""

    def __init__(self, outcomes: dict[str, Exception | None]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[str | None, str, str | None]] = []

    async def build_for_version(self, owner, scenario, task_name, task_directory, *, task_digest):
        self.calls.append((owner, task_name, task_digest))
        outcome = self.outcomes[task_name]
        if outcome is not None:
            raise outcome


class TestBench:
    """One in-memory queue on a clock that the test moves, with a template item for each of ``tasks``."""

    __test__ = False

    def __init__(self, tmp_path, *tasks: str) -> None:
        coordination = memory_coordination()
        self.queue = coordination.work_queue
        self.now = 1_000_000.0
        self.queue.database.current_time = lambda: self.now
        self.endpoints = OwnedEndpoints(tmp_path, "workspace-7")
        self.builder = ScriptedBuilder(dict.fromkeys(tasks))
        self.ids = []
        for index, task in enumerate(tasks):
            value = replace(e2b_rollout(), task_index=index, task_name=task)
            self.ids.append(template_item_id(value.evaluation_id, index))
            self.queue.append(NewWork(EVALUATIONS_QUEUE, self.ids[-1], "s", TASK_TEMPLATE_KIND, value.to_json()))

    def worker(self, name: str = "w", slots: int = 1) -> TaskTemplateWorker:
        return TaskTemplateWorker(self.queue, self.endpoints, self.builder, worker_id=name, slots=slots)

    def item(self, index: int = 0):
        return self.queue.read(EVALUATIONS_QUEUE, self.ids[index])


@pytest.mark.integration
def test_pending_templates_leave_their_slots_to_a_task_that_is_ready(tmp_path):
    bench = TestBench(tmp_path, "slow-1", "slow-2", "ready")
    bench.builder.outcomes.update(
        {"slow-1": TemplatePendingError(60, "the registry builds it"), "slow-2": TemplatePendingError(60)}
    )
    worker = bench.worker(slots=2)
    worker.start()
    try:
        wait_until(lambda: bench.item(2).state == "finished")
        wait_until(lambda: [bench.item(index).state for index in (0, 1)] == ["queued", "queued"])
    finally:
        worker.stop()
    pending = bench.item(0)
    assert pending.error == "the template of task 'slow-1' is pending: the registry builds it"
    assert pending.available_at == bench.now + 60
    assert (pending.attempt_count, pending.stopped_attempt_count, pending.deferred_attempt_count) == (1, 1, 1)
    # Another process checks again, with the arguments that name the same outside build.
    bench.builder.outcomes["slow-1"] = None
    assert not bench.worker("other").run_once()
    bench.now += 60
    assert bench.worker("other").run_once()
    assert bench.item(0).state == "finished"
    calls = [call for call in bench.builder.calls if call[1] == "slow-1"]
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.integration
def test_a_cancelled_pending_template_gets_no_further_check_and_a_retry_gets_a_whole_wait(tmp_path):
    bench = TestBench(tmp_path, "slow", "also-slow")
    bench.builder.outcomes.update(dict.fromkeys(("slow", "also-slow"), TemplatePendingError(60)))
    worker = bench.worker()
    assert worker.run_once() and worker.run_once()
    bench.queue.cancel(EVALUATIONS_QUEUE, bench.ids[0], "cancelled")
    bench.now += TEMPLATE_WAIT_S - 1
    assert worker.run_once() and not worker.run_once()
    assert [name for _, name, _ in bench.builder.calls] == ["slow", "also-slow", "also-slow"]
    bench.now += 3600
    retried = bench.queue.retry(EVALUATIONS_QUEUE, bench.ids[0])
    assert ATTEMPT_DEADLINE not in retried.metadata
    bench.builder.outcomes["slow"] = None
    bench.queue.cancel(EVALUATIONS_QUEUE, bench.ids[1], "cancelled")
    assert worker.run_once()
    assert bench.item(0).state == "finished"


#: What can happen to a template item between two checks, for the search below. The times are parts of the wait limit.
STEPS = ("pending", "stopped", "crashed", "failed", "cancelled and retried", "waited")


@pytest.mark.property
def test_no_short_schedule_checks_a_template_after_its_deadline_or_shortens_a_counted_attempt(tmp_path):
    """Run the real worker and queue through every schedule of three steps, against a model of the deadline."""
    for schedule in product(STEPS, repeat=3):
        check_schedule(tmp_path, schedule)


def check_schedule(tmp_path, schedule):
    bench = TestBench(tmp_path, "task")
    worker = bench.worker()
    deadline = None  # The model: the deadline of the current counted attempt, None before its first check.
    for step in schedule:
        item = bench.item()
        if item.state == "failed" and step != "cancelled and retried":
            return
        if step == "waited":
            bench.now += 0.4 * TEMPLATE_WAIT_S
            continue
        if step == "cancelled and retried":
            bench.queue.cancel(EVALUATIONS_QUEUE, item.id, "cancelled")
            bench.now += 3600
            bench.queue.retry(EVALUATIONS_QUEUE, item.id)
            deadline = None
            continue
        bench.now = max(bench.now, item.available_at)
        if deadline is None:
            deadline = bench.now + TEMPLATE_WAIT_S
        if step == "crashed":
            taken = bench.queue.take(EVALUATIONS_QUEUE, "dead", [TASK_TEMPLATE_KIND])
            assert worker.attempt_deadline(taken) == deadline, schedule
            bench.now += bench.queue.lease_seconds + 1
            bench.queue.maintenance.requeue_expired()
            deadline = None
            continue
        bench.builder.outcomes["task"] = {
            "pending": TemplatePendingError(10 * TEMPLATE_WAIT_S),
            "stopped": WorkerStoppedError(),
            "failed": ReefError("the build failed"),
        }[step]
        calls = len(bench.builder.calls)
        counted = item.attempt_count - item.stopped_attempt_count
        assert worker.run_once(), schedule
        ended = bench.item()
        was_checked = len(bench.builder.calls) > calls
        assert was_checked == (bench.now < deadline), schedule
        is_counted = ended.attempt_count - ended.stopped_attempt_count > counted
        assert is_counted == (step == "failed" or not was_checked), schedule
        if is_counted:
            assert ("was not ready" in ended.error) == (not was_checked), schedule
            deadline = None
        else:
            assert ended.metadata[ATTEMPT_DEADLINE]["at"] == deadline, schedule
            assert bench.now <= ended.available_at <= deadline, schedule


@pytest.mark.property
@given(
    retry=st.floats(0, 1e9),
    left=st.floats(0.001, TEMPLATE_WAIT_S),
)
def test_the_next_check_is_bounded_and_leaves_time_for_a_last_one(retry, left):
    at = next_check(0.0, retry, left)
    assert 0 < at <= min(left, TEMPLATE_MAX_PENDING_S)
    assert at >= min(
        TEMPLATE_MIN_PENDING_S, left, left - TEMPLATE_LAST_CHECK_S if left > TEMPLATE_LAST_CHECK_S else left
    )
    # Until the last check had its time, the item never sleeps through to the deadline.
    assert left <= TEMPLATE_LAST_CHECK_S or at <= left - TEMPLATE_LAST_CHECK_S


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    reasons=st.lists(st.text("abcdefgh ", min_size=1).map(str.strip).filter(bool), min_size=1, max_size=3),
    restarts=st.booleans(),
    outage=st.sampled_from([0.0, 1.0, TEMPLATE_WAIT_S]),
)
@example(reasons=["the registry builds it"], restarts=False, outage=0.0)
def test_an_expired_template_names_what_it_last_waited_for_and_the_next_attempt_does_not(reasons, restarts, outage):
    with TemporaryDirectory() as root:
        bench = TestBench(Path(root), "slow")
        for reason in reasons:
            bench.builder.outcomes["slow"] = TemplatePendingError(60, reason)
            assert bench.worker().run_once()
            bench.now = bench.item().available_at
            if restarts:
                bench.builder.outcomes["slow"] = WorkerStoppedError()
                assert bench.worker().run_once()
        # No check runs after the deadline, so only the item can say what the templates waited for.
        deadline = bench.item().metadata[ATTEMPT_DEADLINE]["at"]
        bench.now = deadline + outage
        calls = len(bench.builder.calls)
        assert bench.worker().run_once()
        assert len(bench.builder.calls) == calls
        assert bench.item().error.endswith(f"was not ready after {TEMPLATE_WAIT_S:.0f} s: {reasons[-1]}")
        retaken = bench.queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
        assert (retaken.attempt_deadline, retaken.attempt_waits_for) == (None, None)


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), True, "60", None])
def test_a_pending_error_refuses_a_wait_that_is_no_finite_number(seconds):
    with pytest.raises(ValueError, match="retry_after_seconds"):
        TemplatePendingError(seconds)
