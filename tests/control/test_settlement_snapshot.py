"""A settle reads only the rollouts that changed since the last one. It must decide what a read of them all decides."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.control.evaluations.progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    FAILURES_ERROR,
    ROLLOUTS_LOST_ERROR,
    rollout_work,
    template_work,
)
from reef.control.evaluations.settlement.settlement import EvaluationFailure, PendingRollouts, plan_settlement
from reef.control.evaluations.work import EvaluationWork
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    RETRY_STOP_METADATA,
    RETRY_WAIT_METADATA,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    RolloutResult,
    TaskTemplateResult,
    rollout_item_id,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation.scores import RolloutScore
from tests.support.coordination import memory_coordination

pytestmark = pytest.mark.property

RULE = EvaluatedActivation(min_mean_score=0.5, min_scored_share=0.5)


def evaluation_request(size: int, width: int, sandbox: str, **options: object) -> ArtifactEvaluationRequest:
    return ArtifactEvaluationRequest(
        "a",
        "weights",
        model="m",
        task_names=tuple(map(str, range(size))),
        rollouts_per_task=width,
        sandbox=sandbox,
        **options,
    )


def rollout(task: int, repeat: int, sandbox: str, evaluation: str = "e") -> EvaluationRollout:
    return EvaluationRollout(
        scenario="s",
        evaluation_id=evaluation,
        artifact_id="a",
        component="weights",
        task_index=task,
        task_name=str(task),
        repeat=repeat,
        model=PolicyModel("m"),
        agent={"name": "nop"},
        sandbox=sandbox,
        selection={"weights": "a"},
    )


STEPS = (
    "add", "template", "take", "take", "start", "extend", "score", "score", "no score", "fail", "requeue", "park",
    "hand back", "cancel", "retry", "wait", "stopped", "bypass", "expire", "remove", "remove",
)  # fmt: skip


@settings(deadline=None, max_examples=150)
@given(
    st.sampled_from(["docker", "e2b"]),
    st.sampled_from([None, 0.1, 0.5]),
    st.booleans(),
    st.lists(st.tuples(st.sampled_from(STEPS), st.integers(0, 7), st.booleans()), min_size=15, max_size=40),
)
def test_a_settle_from_the_changed_rollouts_decides_what_a_whole_read_decides(sandbox, limit, decided, steps):
    """The queue takes any history of adds, attempts, retries, metadata writes and lost rows, and another evaluation
    with a longer ID shares the queue."""
    queue = memory_coordination(lease_seconds=5.0).work_queue
    work = EvaluationWork(queue)
    request = evaluation_request(3, 2, sandbox, max_failed_fraction=limit, stop_when_decided=decided)
    queue.append(rollout_work(rollout(0, 0, sandbox)))
    queue.append(rollout_work(rollout(0, 0, sandbox, "e:0")))
    now = queue.current_time()
    for name, pick, settles in steps:
        now += 1
        items = queue.items(EVALUATIONS_QUEUE, scenario="s")
        held = [item for item in items if item.lease_expires_at is not None and item.lease_expires_at > now]
        target = held[pick % len(held)] if held else None
        some = items[pick % len(items)].id if items else ""
        ended = [item.id for item in items if item.final]
        if name == "add":
            queue.append(rollout_work(rollout(*divmod(pick % 6, 2), sandbox)), now=now)
        elif name == "template":
            queue.append(template_work(rollout(pick % 3, 0, sandbox)), now=now)
        elif name == "take":
            queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND, TASK_TEMPLATE_KIND], now=now)
        elif name == "expire":
            now += 6
            queue.maintenance.requeue_expired(now=now)
        elif name == "cancel" and items:
            queue.cancel(EVALUATIONS_QUEUE, some, (CANCELLED_ERROR, FAILURES_ERROR, DECIDED_ERROR)[pick % 3])
        elif name == "retry" and ended:
            queue.retry(EVALUATIONS_QUEUE, ended[pick % len(ended)], now=now)
        elif name in ("wait", "stopped", "bypass") and items:
            key = {"wait": RETRY_WAIT_METADATA, "stopped": RETRY_STOP_METADATA, "bypass": DECIDED_STOP_BYPASS_METADATA}
            queue.write_metadata(EVALUATIONS_QUEUE, some, key[name], (pick % 2 == 0) and (pick or 1))
        elif name == "remove" and ended:
            kept = [item for item in ended if item != ended[pick % len(ended)]]
            queue.maintenance.delete_final(finished_before=now + 1e9, keep={EVALUATIONS_QUEUE: kept})
        elif target is not None:
            if name == "start" and target.state == "assigned":
                queue.start(EVALUATIONS_QUEUE, target.id, "w", now=now)
            elif name == "extend":
                queue.extend_lease(EVALUATIONS_QUEUE, target.id, "w", now=now)
            elif name in ("score", "no score"):
                score = RolloutScore.failed() if name == "no score" else RolloutScore.scored(pick % 2)
                result = RolloutResult(score) if target.kind == EVALUATION_ROLLOUT_KIND else TaskTemplateResult()
                queue.finish(EVALUATIONS_QUEUE, target.id, "w", result.to_json(), now=now)
            elif name in ("fail", "requeue"):
                queue.fail(EVALUATIONS_QUEUE, target.id, "w", "broken", retryable=name == "requeue", now=now)
            elif name in ("park", "hand back"):
                queue.give_back(
                    EVALUATIONS_QUEUE,
                    target.id,
                    "w",
                    now=now,
                    available_at=now + pick,
                    deferred=True,
                    final=name == "park",
                )
        if settles:
            assert_same_settle(work, request)
    assert_same_settle(work, request)


def assert_same_settle(work: EvaluationWork, request: ArtifactEvaluationRequest) -> None:
    whole = tuple(without_lease(item) for item in work.rollouts("e", "s", payload=False))
    templates = work.templates("e", "s", payload=False)
    items = tuple(without_lease(item) for item in work.running_rollouts("e", "s"))
    assert items == whole
    kept = work.running_templates("e", "s")
    assert kept.keys() == templates.keys()
    assert all(without_lease(kept[task]) == without_lease(templates[task]) for task in templates)
    seed = work.queue.read(EVALUATIONS_QUEUE, rollout_item_id("e", 0, 0))
    if seed is not None:
        assert plan_settlement(request, RULE, seed, items, kept) == plan_settlement(
            request, RULE, seed, whole, templates
        )


def without_lease(item: WorkItem) -> WorkItem:
    """A lease that a worker extends changes no number of the queue, and a settle does not read it."""
    return item if item.lease_expires_at is None else replace(item, lease_expires_at=0.0)


@settings(deadline=None)
@given(st.integers(1, 5), st.integers(1, 5), st.sampled_from(["docker", "e2b"]), st.data())
def test_a_settle_adds_the_missing_rollouts_and_fails_when_one_was_lost(size, width, sandbox, data):
    """Settle adds the rollouts of a run in order, so a gap below the highest one of the run is a lost rollout."""
    total = size * width
    run = total if sandbox == "docker" else width
    if data.draw(st.booleans(), label="lost rows are allowed"):
        positions = data.draw(st.sets(st.integers(0, total - 1), min_size=1))
    else:
        lengths = data.draw(st.lists(st.integers(0, run), min_size=total // run, max_size=total // run))
        positions = {start * run + offset for start, length in enumerate(lengths) for offset in range(length)}
    items = [queued(*divmod(position, width), sandbox) for position in sorted(positions)]
    plan = plan_settlement(evaluation_request(size, width, sandbox), RULE, queued(0, 0, sandbox), items, {})
    lost = any(
        position not in positions and later in positions
        for position in range(total)
        for later in range(position + 1, (position // run + 1) * run)
    )
    if lost:
        assert isinstance(plan, EvaluationFailure) and plan.error == ROLLOUTS_LOST_ERROR
    else:
        assert plan == PendingRollouts(missing(positions, total), ())


def missing(positions: set[int], total: int) -> Sequence[int]:
    return tuple(position for position in range(total) if position not in positions)


def queued(task: int, repeat: int, sandbox: str) -> WorkItem:
    work = rollout_work(rollout(task, repeat, sandbox))
    return WorkItem(EVALUATIONS_QUEUE, work.id, "s", EVALUATION_ROLLOUT_KIND, work.payload)
