"""A settle reads only the rollouts that changed since the last one. It must decide what a read of them all decides."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.evaluations.progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    FAILURES_ERROR,
    ROLLOUTS_LOST_ERROR,
    rollout_part,
    rollout_work,
    template_work,
)
from reef.control.evaluations.settlement.settlement import (
    EvaluationFailure,
    PendingRollouts,
    plan_settlement,
    plan_snapshot,
)
from reef.control.evaluations.work import EvaluationWork, RunningRollouts
from reef.core.evaluation.policy import PolicyEvaluation, PolicyModel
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
from reef.core.work.queue import HELD_STATES, WorkItem
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.evaluations import StoredEvaluation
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
    st.sampled_from([None, 1, 3]),
    st.lists(st.tuples(st.sampled_from(STEPS), st.integers(0, 7), st.booleans()), min_size=15, max_size=40),
)
def test_a_settle_from_the_changed_rollouts_decides_what_a_whole_read_decides(sandbox, limit, decided, places, steps):
    """The queue takes any history of adds, attempts, retries, metadata writes and lost rows, and another evaluation
    with a longer ID shares the queue."""
    queue = memory_coordination(lease_seconds=5.0).work_queue
    work = EvaluationWork(queue)
    request = evaluation_request(
        3, 2, sandbox, max_failed_fraction=limit, stop_when_decided=decided, max_concurrent_rollouts=places
    )
    queue.append(rollout_work(rollout(0, 0, sandbox)))
    queue.append(rollout_work(rollout(0, 0, sandbox, "ef")))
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
    snapshot = work.running_snapshot("e", "s")
    parts = Counter(map(rollout_part, whole))
    assert +snapshot.parts == parts
    seed = work.queue.read(EVALUATIONS_QUEUE, rollout_item_id("e", 0, 0))
    if seed is not None:
        plan = plan_settlement(request, RULE, seed, whole, templates)
        assert plan_settlement(request, RULE, seed, items, kept) == plan
        assert_counts_agree(request, snapshot, plan)


def assert_counts_agree(
    request: ArtifactEvaluationRequest,
    snapshot: RunningRollouts,
    plan: PendingRollouts | EvaluationFailure | PolicyEvaluation,
) -> None:
    """The counts of a snapshot give no answer, or the one of the rollouts themselves."""
    counted = plan_snapshot(StoredEvaluation("e", "owner", request, "running", 0.0), snapshot)
    if counted is None:
        return
    started, positions = counted
    items = snapshot.items.values()
    assert isinstance(plan, PendingRollouts) and not plan.retries
    limit = request.max_concurrent_rollouts
    free = len(plan.missing) if limit is None else max(0, limit - sum(not item.final for item in items))
    assert tuple(positions) == plan.missing[:free]
    assert started == any(item.state in HELD_STATES for item in items)


@settings(deadline=None)
@given(
    st.sampled_from(["docker", "e2b"]),
    st.sampled_from([None, 0.1, 0.5]),
    st.booleans(),
    st.lists(
        st.sampled_from(["scored", "scored", "unscored", "broken", "open", "open", "cancelled", "waits"]),
        min_size=1,
        max_size=16,
    ),
    st.data(),
)
def test_an_open_rollout_that_stays_open_changes_no_decision(sandbox, limit, decided, kinds, data):
    """``SettlementCursor`` runs no settle for such a change."""
    request = evaluation_request(8, 2, sandbox, max_failed_fraction=limit, stop_when_decided=decided)
    plans = []
    for _ in range(2):
        items = [
            data.draw(open_rollout(position, sandbox)) if kind == "open" else ended_rollout(position, sandbox, kind)
            for position, kind in enumerate(kinds)
        ]
        plans.append(plan_settlement(request, RULE, queued(0, 0, sandbox), items, {}))
        snapshot = RunningRollouts({item.id: item for item in items}, parts=Counter(map(rollout_part, items)))
        assert_counts_agree(request, snapshot, plans[-1])
    assert plans[0] == plans[1]


@settings(deadline=None)
@given(st.sampled_from([0.1, 0.25, 0.5]), st.integers(0, 12), st.integers(-1, 2), st.integers(0, 3))
@example(0.5, 4, 2, 0)  # Ten ended rollouts: the first number that the limit applies to.
def test_the_counts_stop_at_the_same_failure_as_the_rollouts(limit, scored, past, waiting):
    """``past`` puts the number of rollouts without a score just below, at or just above the limit."""
    edge = next(failed for failed in range(200) if failed + 1 > limit * (scored + failed + 1))
    unscored = max(0, edge + past)
    kinds = ["scored"] * scored + ["unscored"] * unscored
    items = [ended_rollout(position, "docker", kind) for position, kind in enumerate(kinds)]
    items += [queued(*divmod(position, 2), "docker") for position in range(len(kinds), len(kinds) + waiting + 1)]
    request = evaluation_request((len(items) + 3) // 2, 2, "docker", max_failed_fraction=limit)
    plan = plan_settlement(request, RULE, queued(0, 0, "docker"), items, {})
    snapshot = RunningRollouts({item.id: item for item in items}, parts=Counter(map(rollout_part, items)))
    assert_counts_agree(request, snapshot, plan)
    counted = plan_snapshot(StoredEvaluation("e", "owner", request, "running", 0.0), snapshot)
    assert (counted is None) == (not isinstance(plan, PendingRollouts))


@st.composite
def open_rollout(draw, position: int, sandbox: str) -> WorkItem:
    item = queued(*divmod(position, 2), sandbox)
    attempts = draw(st.integers(0, 3))
    if attempts and draw(st.booleans()):
        state = draw(st.sampled_from(["assigned", "running"]))
        return replace(item, state=state, attempt_count=attempts, worker_id="w", lease_expires_at=9.0, started_at=1.0)
    return replace(item, attempt_count=attempts, error="broken" if attempts else None)


def ended_rollout(position: int, sandbox: str, kind: str) -> WorkItem:
    item = queued(*divmod(position, 2), sandbox)
    if kind in ("scored", "unscored"):
        score = RolloutScore.scored(0.0) if kind == "scored" else RolloutScore.failed()
        return replace(item, state="finished", ended_at=1.0, result=RolloutResult(score).to_json())
    metadata = {RETRY_WAIT_METADATA: True} if kind == "waits" else {}
    error = CANCELLED_ERROR if kind == "cancelled" else "broken"
    return replace(item, state="failed", ended_at=1.0, error=error, metadata=metadata)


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
