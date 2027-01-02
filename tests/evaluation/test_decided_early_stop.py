"""Tests for opt-in early stopping of mathematically decided evaluations (Part of #2161)."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from itertools import product
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from reef.control.api.app import assemble_evaluations
from reef.control.data_access import DataAccess
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    DECIDED_STOP_PREFIX,
    ITEM_ERROR_STOP_REASONS,
    evaluation_stop_reason,
    item_stop_reason,
    rollout_cancelled,
    rollout_work,
    stop_metadata,
)
from reef.control.evaluations.reads.reads import EvaluationReads, with_ended_scored_share
from reef.control.evaluations.service import ArtifactEvaluations
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest, ArtifactEvaluationSettings
from reef.core.evaluation.scores import CAUSE_ACTIONS, ROLLOUT_FAILURE_CAUSES
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATIONS_CONTRACT,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    STOP_REASON_METADATA,
    STOP_RUN_BYPASS_METADATA,
    EvaluationRollout,
    RolloutResult,
    rollout_item_id,
    rollout_of,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.data.assignments import checked_metadata
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.evaluation.selection import VersionScores
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import EvaluationSource, EvaluationStart, EvaluationStateConflictError
from reef.storage.sql.scenario.evaluations import SQLEvaluationStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase
from tests.support.coordination import memory_coordination


@pytest.mark.property
@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(("bounds", "threshold"), [((0.0, 1.0), 0.6), ((-2.0, 2.0), -0.6)])
def test_early_decisions_agree_with_every_possible_completion(bounds, threshold, share):
    # Failed runs and both endpoints bound all continuations. Include an interior point to exercise
    # partially scored prefixes. Neither threshold ties a mean on this grid.
    rule = EvaluatedActivation(threshold, min_scored_share=share)
    total = 4
    outcomes = {}
    for runs in product((None, *bounds, sum(bounds) / 2), repeat=total):
        scores = [value for value in runs if value is not None]
        passed = bool(scores) and len(scores) / total >= share and sum(scores) / len(scores) >= threshold
        final = RolloutScores.by_task(["task"], [RolloutScore(value) for value in runs])
        assert rule.accepts(VersionScores(final)) == passed, runs
        for end in range(total + 1):
            outcomes.setdefault(runs[:end], set()).add("pass" if passed else "fail")

    for prefix, decisions in outcomes.items():
        expected = next(iter(decisions)) if len(decisions) == 1 else None
        assert rule.decided_outcome(total, prefix, score_bounds=bounds) == expected, prefix


@pytest.mark.property
def test_early_decisions_at_floating_point_boundaries() -> None:
    for total in range(2, 22):
        for scored in range(1, total):
            observed = [1.0] * scored + [None] * (total - scored)
            share = scored / total
            assert EvaluatedActivation(0.5, share).decided_outcome(total, observed) == "pass"
            stricter = EvaluatedActivation(0.5, math.nextafter(share, 1.0))
            assert stricter.decided_outcome(total, observed) == "fail"

    # With four zeroes the best possible mean is exactly the threshold.
    assert EvaluatedActivation(0.6).decided_outcome(10, [0.0] * 4) is None
    # Floating-point boundary: 0.14 * 100 in IEEE 754 is 14.000000000000002.
    fp_rule = EvaluatedActivation(min_mean_score=0.5, min_scored_share=0.14)
    assert fp_rule.decided_outcome(100, [0.0] * 86) == "fail"
    assert fp_rule.decided_outcome(100, [1.0] * 14 + [None] * 86) == "pass"
    # Floating-point boundary: 0.3 * 10 = 3.0.
    share_rule = EvaluatedActivation(min_mean_score=0.8, min_scored_share=0.3)
    assert share_rule.decided_outcome(10, [None] * 7 + [0.0, 0.0]) == "fail"
    assert share_rule.decided_outcome(10, [None] * 7 + [1.0, 1.0]) is None

    # Floating-point boundary: math.fsum([0.1, 0.8, 1.0]) / 3 == 0.6333333333333334.
    exact_rule = EvaluatedActivation(min_mean_score=0.6333333333333334, min_scored_share=1.0)
    assert exact_rule.decided_outcome(3, [0.1, 0.8]) is None


@pytest.mark.property
def test_without_reliable_score_bounds_only_an_unreachable_share_decides() -> None:
    rule = EvaluatedActivation(min_mean_score=0.6, min_scored_share=0.8)
    for bounds in (None, (0.0, 1.0)):
        assert rule.decided_outcome(10, [5.0, None, None, None], score_bounds=bounds) == "fail"
        assert rule.decided_outcome(10, [1.5] * 8, score_bounds=bounds) is None
    for score in (0.0, 1.0):
        for failures in range(10):
            for successes in range(10 - failures):
                prefix = [score] * successes + [None] * failures
                expected = "fail" if failures > 2 else None
                assert rule.decided_outcome(10, prefix, score_bounds=None) == expected


@pytest.mark.property
def test_early_decisions_reject_invalid_inputs() -> None:
    rule = EvaluatedActivation(min_mean_score=0.6)
    with pytest.raises(ValueError, match="total"):
        rule.decided_outcome(0, [])
    for total in range(1, 9):
        with pytest.raises(ValueError, match="exceeds total"):
            rule.decided_outcome(total, [1.0] * (total + 1))
        with pytest.raises(ValueError, match="score_bounds"):
            rule.decided_outcome(total, [], score_bounds=(1.0, 0.0))
        for invalid in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="finite"):
                rule.decided_outcome(total, [1.0] * (total - 1) + [invalid])


@pytest.mark.property
@pytest.mark.parametrize("enabled", [False, True])
def test_stop_when_decided_survives_settings_and_request_json(enabled: bool) -> None:
    settings = (
        ArtifactEvaluationSettings(model="m", task_names=("t1",), stop_when_decided=True)
        if enabled
        else ArtifactEvaluationSettings(model="m", task_names=("t1",))
    )
    encoded = settings.to_json()
    assert ("stop_when_decided" in encoded) is enabled
    if enabled:
        assert encoded["stop_when_decided"] is True
    restored = ArtifactEvaluationSettings.from_json(encoded)
    assert restored == settings
    assert restored.stop_when_decided is enabled

    request = restored.request("art-1", "weights", task_sandbox_provider="docker")
    assert request.stop_when_decided is enabled
    payload = request.to_json()
    assert ("stop_when_decided" in payload) is enabled
    if enabled:
        assert payload["stop_when_decided"] is True
    assert ArtifactEvaluationRequest.from_json(payload) == request
    for invalid in ("yes", 0, 1):
        with pytest.raises(ValueError, match="stop_when_decided"):
            ArtifactEvaluationSettings.from_json({**encoded, "stop_when_decided": invalid})
        with pytest.raises(ValueError, match="stop_when_decided"):
            ArtifactEvaluationRequest.from_json({**payload, "stop_when_decided": invalid})


TASK_NAMES = ("t1", "t2", "t3", "t4")


def evaluation_control(queue: WorkQueue, scenario: SimpleNamespace) -> ArtifactEvaluations:
    """Use one stored evaluation and a real work queue for settlement and retries."""
    registry = {scenario.name: scenario}
    access = SimpleNamespace(registry=registry, locked=lambda name: nullcontext(registry[name]))
    source = SimpleNamespace(
        evaluation_store=lambda name: nullcontext(registry[name].store.evaluations),
        scenario_owner=lambda name: "owner-1",
    )
    dispatcher = SimpleNamespace(
        work_retention_seconds=3600,
        lifecycle=SimpleNamespace(candidates=None, access=access),
        settings=None,
        serving=SimpleNamespace(registry=registry),
        data=DataAccess(None, queue, Mock()),
        evaluation_reads=EvaluationReads(cast(EvaluationSource, source), queue, None),
        coordination=SimpleNamespace(served_models=None, serving_requests=None),
    )
    return assemble_evaluations(cast(Dispatcher, dispatcher))


def first_rollout_work(evaluation_id: str, task_index: int) -> NewWork:
    """The work item of the first rollout of the task at ``task_index`` in ``TASK_NAMES``."""
    return rollout_work(
        EvaluationRollout(
            scenario="s1",
            evaluation_id=evaluation_id,
            artifact_id="art-1",
            component="weights",
            task_index=task_index,
            task_name=TASK_NAMES[task_index],
            repeat=0,
            model=PolicyModel("m"),
            agent={"name": "nop"},
            sandbox="docker",
            selection={"weights": "art-1"},
        )
    )


def make_harness_eval(
    *,
    min_mean_score: float = 0.7,
    min_scored_share: float = 0.0,
    queued_count: int = len(TASK_NAMES),
    first_work_json: str | None = None,
    **request_options: Any,
) -> tuple[ArtifactEvaluations, WorkQueue, SQLEvaluationStore, str]:
    """A running evaluation of ``TASK_NAMES`` whose first ``queued_count`` rollouts are in the work queue.

    With ``first_work_json``, the store holds it as the saved admission data of a start that is still pending."""
    evaluation_id = "eval-decided-1"
    request = ArtifactEvaluationRequest(
        artifact_id="art-1",
        component="weights",
        model="m",
        task_names=TASK_NAMES,
        rollouts_per_task=1,
        sandbox="docker",
        **{"stop_when_decided": True, **request_options},
    )
    database = SQLiteScenarioDatabase()
    store = database.evaluation_store()
    store.create(
        evaluation_id=evaluation_id,
        owner="owner-1",
        request=request,
        created_at=time.time(),
        start=None if first_work_json is None else EvaluationStart("start-1", "0" * 64, first_work_json),
    )
    queue = memory_coordination().work_queue
    scenario = SimpleNamespace(
        name="s1",
        activation_rule=EvaluatedActivation(min_mean_score=min_mean_score, min_scored_share=min_scored_share),
        store=SimpleNamespace(evaluations=store, states=database.state_storage()),
        # A candidate artifact: its scores never activate it.
        artifact_catalog=Mock(isolated_artifact=Mock(return_value=True)),
    )
    for index in range(queued_count):
        queue.append(first_rollout_work(evaluation_id, index))
    return evaluation_control(queue, scenario), queue, store, evaluation_id


def present[T](row: T | None) -> T:
    assert row is not None
    return row


def finish_rollouts(queue: WorkQueue, evaluation_id: str, count: int, score: RolloutScore) -> None:
    """Take the next ``count`` rollouts in task order from the first, and finish each with ``score``."""
    for index in range(count):
        claimed = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None and claimed.id == rollout_item_id(evaluation_id, index, 0)
        queue.finish(EVALUATIONS_QUEUE, claimed.id, "worker-1", RolloutResult(score).to_json())


@pytest.mark.property
def test_settlement_closes_exactly_the_unreachable_shares_until_resume() -> None:
    # Include unbounded means and a benchmark whose only task has not run yet.
    mix = EvaluationCollection(
        name="bench-mix", average="benchmark", benchmarks=(("bench_a", TASK_NAMES[:3]), ("bench_b", TASK_NAMES[3:]))
    )
    for enabled, finished, failed, collection in product(
        (True, False), range(1, len(TASK_NAMES)), (False, True), (None, mix)
    ):
        evaluations, queue, store, evaluation_id = make_harness_eval(
            min_mean_score=0.7 if collection is None else 0.4,
            min_scored_share=0.75 if failed else 0.0,
            stop_when_decided=enabled,
            collection=collection,
        )
        finish_rollouts(queue, evaluation_id, finished, RolloutScore.failed() if failed else RolloutScore.scored(0.0))
        assert evaluations.results.settle_rollout_prefix("s1", present(store.read(evaluation_id))) is (
            None if enabled else False
        )
        evaluations.results.settle("s1", evaluation_id)
        row = present(store.read(evaluation_id))
        decided = enabled and failed and (4 - finished) / 4 < 0.75
        ids = [rollout_item_id(evaluation_id, i, 0) for i in range(len(TASK_NAMES))]
        for i, item_id in enumerate(ids):
            item = present(queue.read(EVALUATIONS_QUEUE, item_id))
            if i < finished:
                assert item.state == "finished"
            elif decided:
                assert (item.state, item.error, rollout_cancelled(item)) == ("failed", DECIDED_ERROR, True)
            else:
                assert item.state == "queued"
        if not decided:
            assert row.state == "running" and row.stop_reason is None
            continue
        assert (row.state, row.stop_reason, evaluation_stop_reason(row)) == ("failed", "decided_stop", "decided_stop")
        assert present(row.error).startswith(DECIDED_STOP_PREFIX)
        assert present(evaluations.run_again("s1", evaluation_id, "resume")).state == "running"
        # Re-reading the same prefix after resume must not decide the evaluation again.
        evaluations.results.settle("s1", evaluation_id)
        assert present(store.read(evaluation_id)).state == "running"
        for item_id in [ids[0], *ids[finished:]]:
            item = present(queue.read(EVALUATIONS_QUEUE, item_id))
            assert item.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True
            if item_id != ids[0]:
                assert item.state == "queued"


@pytest.mark.integration
def test_retry_freezes_unstarted_tasks_until_explicit_resume() -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(
        min_mean_score=0.5, min_scored_share=1.0, queued_count=1, max_concurrent_rollouts=1
    )
    first_id, second_id = (rollout_item_id(evaluation_id, index, 0) for index in (0, 1))
    finish_rollouts(queue, evaluation_id, 1, RolloutScore.failed())
    evaluations.results.settle("s1", evaluation_id)
    assert present(store.read(evaluation_id)).stop_reason == "decided_stop"
    assert queue.read(EVALUATIONS_QUEUE, second_id) is None

    assert present(evaluations.run_again("s1", evaluation_id, "retry")).state == "running"
    first = present(queue.read(EVALUATIONS_QUEUE, first_id))
    # Control may freeze the remaining share; a worker cannot forge the same marks.
    for key, val in ((DECIDED_STOP_BYPASS_METADATA, True), (RETRY_STOP_REASON_METADATA, "decided_stop")):
        with pytest.raises(ValueError, match=f"metadata key {key!r} is not a worker annotation"):
            checked_metadata(EVALUATIONS_CONTRACT, first, {key: val})
        assert checked_metadata(EVALUATIONS_CONTRACT, first, {key: val}, allow_control_keys=True) == {key: val}
    with pytest.raises(ValueError):
        checked_metadata(EVALUATIONS_CONTRACT, first, {DECIDED_STOP_BYPASS_METADATA: "yes"}, allow_control_keys=True)

    assert first.metadata.get(RETRY_STOP_METADATA) == 3
    assert first.metadata.get(RETRY_STOP_REASON_METADATA) == "decided_stop"
    assert queue.read(EVALUATIONS_QUEUE, second_id) is None

    # After the retried rollout succeeds, unstarted rollouts still wait for resume with decided_stop.
    finish_rollouts(queue, evaluation_id, 1, RolloutScore.scored(1.0))
    evaluations.results.settle("s1", evaluation_id)
    stopped = present(store.read(evaluation_id))
    assert (stopped.state, stopped.stop_reason) == ("failed", "decided_stop")
    assert present(stopped.error).startswith(DECIDED_STOP_PREFIX)
    assert queue.read(EVALUATIONS_QUEUE, second_id) is None

    # Explicit resume clears the stop markers, sets bypass, and admits the next unstarted rollout.
    assert present(evaluations.run_again("s1", evaluation_id, "resume")).state == "running"
    first = present(queue.read(EVALUATIONS_QUEUE, first_id))
    assert first.metadata.get(RETRY_STOP_METADATA) is False
    assert first.metadata.get(RETRY_STOP_REASON_METADATA) is False
    assert first.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True
    second = present(queue.read(EVALUATIONS_QUEUE, second_id))
    assert second.state == "queued" and rollout_of(second).task_name == TASK_NAMES[1]
    assert queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 2, 0)) is None


@pytest.mark.integration
def test_resume_recovers_cancelled_work_only_after_bypass_is_durable(monkeypatch: pytest.MonkeyPatch) -> None:
    first = first_rollout_work("eval-decided-1", 0)
    faults = (
        (None, None, ""),
        (Mock(return_value=None), EvaluationStateConflictError, "no longer keeps its rollouts"),
        (Mock(side_effect=RuntimeError("metadata write failed")), RuntimeError, "metadata write failed"),
    )
    for pending, (write, error, message) in product((True, False), faults):
        evaluations, queue, store, evaluation_id = make_harness_eval(
            queued_count=0 if pending else 4,
            first_work_json=json.dumps(asdict(first)) if pending else None,
            min_scored_share=1.0,
        )
        ids = [rollout_item_id(evaluation_id, i, 0) for i in range(1 if pending else 4)]
        if not pending:
            queue.cancel_items(EVALUATIONS_QUEUE, ids, CANCELLED_ERROR)
        store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled")
        start = store.pending_start(evaluation_id)
        if error is None:
            assert present(evaluations.run_again("s1", evaluation_id, "resume")).state == "running"
            assert store.pending_start(evaluation_id) is None
            for item_id in ids:
                item = present(queue.read(EVALUATIONS_QUEUE, item_id))
                assert item.state == "queued" and item.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True
            continue
        with monkeypatch.context() as patch:
            patch.setattr(queue, "write_metadata", write)
            with pytest.raises(error, match=message):
                evaluations.run_again("s1", evaluation_id, "resume")
        if pending:
            assert start is not None and store.pending_start(evaluation_id) == start
        else:
            assert present(store.read(evaluation_id)).state == "failed"
        for item_id in ids:
            cancelled = present(queue.read(EVALUATIONS_QUEUE, item_id))
            assert (cancelled.state, cancelled.error) == ("failed", CANCELLED_ERROR)
            assert DECIDED_STOP_BYPASS_METADATA not in cancelled.metadata


def fail_rollout(queue: WorkQueue, cause: str) -> str:
    """Take the next rollout and fail it for good with ``cause``, as the evaluation worker does. Return its ID."""
    claimed = present(queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"]))
    record = {FAILURE_CAUSE_METADATA: {"attempt": claimed.attempt_count, "cause": cause}}
    queue.fail(EVALUATIONS_QUEUE, claimed.id, "worker-1", "refused", retryable=False, metadata=record)
    return claimed.id


@pytest.mark.integration
@pytest.mark.parametrize("cause", ROLLOUT_FAILURE_CAUSES)
def test_one_failure_stops_the_evaluation_exactly_for_a_stop_run_cause(cause: str) -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(queued_count=2, stop_when_decided=False)
    fail_rollout(queue, cause)
    evaluations.results.settle("s1", evaluation_id)
    row = present(store.read(evaluation_id))
    later = [queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, index, 0)) for index in (1, 2, 3)]
    if CAUSE_ACTIONS[cause] != "stop_run":
        assert row.state == "running" and all(present(item).state == "queued" for item in later)
        return
    assert (row.state, row.stop_reason) == ("failed", "failure_stop")
    assert f"1 with {cause}, of 1 ended" in present(row.error)
    # The queued rollout is cancelled, and the ones that had not started never reach the queue.
    assert rollout_cancelled(present(later[0])) and later[1:] == [None, None]
    assert queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"]) is None


@pytest.mark.integration
def test_a_retry_and_a_resume_after_a_provider_refusal_finish_the_evaluation() -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(stop_when_decided=False)
    fail_rollout(queue, "provider_credit")
    evaluations.results.settle("s1", evaluation_id)
    evaluations.run_again("s1", evaluation_id, "retry")
    finish_rollouts(queue, evaluation_id, 1, RolloutScore.scored(1.0))
    evaluations.results.settle("s1", evaluation_id)
    assert present(store.read(evaluation_id)).stop_reason == "failure_stop", "the stopped rollouts wait for a resume"
    evaluations.run_again("s1", evaluation_id, "resume")
    for _ in TASK_NAMES[1:]:
        claimed = present(queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"]))
        queue.finish(EVALUATIONS_QUEUE, claimed.id, "worker-1", RolloutResult(RolloutScore.scored(1.0)).to_json())
    evaluations.results.settle("s1", evaluation_id)
    assert present(store.read(evaluation_id)).state == "finished"


@pytest.mark.integration
def test_a_resume_accepts_the_earlier_provider_refusals_and_a_new_one_stops_again() -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(stop_when_decided=False)
    refused = fail_rollout(queue, "provider_access")
    evaluations.results.settle("s1", evaluation_id)
    evaluations.run_again("s1", evaluation_id, "resume")
    evaluations.results.settle("s1", evaluation_id)
    assert present(store.read(evaluation_id)).state == "running"
    mark = present(queue.read(EVALUATIONS_QUEUE, refused)).metadata[STOP_RUN_BYPASS_METADATA]
    with pytest.raises(ValueError, match="not a worker annotation"):
        checked_metadata(
            EVALUATIONS_CONTRACT, present(queue.read(EVALUATIONS_QUEUE, refused)), {STOP_RUN_BYPASS_METADATA: mark}
        )
    fail_rollout(queue, "provider_access")
    evaluations.results.settle("s1", evaluation_id)
    row = present(store.read(evaluation_id))
    assert (row.state, row.stop_reason) == ("failed", "failure_stop")
    assert "1 with provider_access, of 2 ended" in present(row.error)


@pytest.mark.integration
@pytest.mark.parametrize("average", ["task", "benchmark"])
@pytest.mark.parametrize("enabled", [False, True])
def test_a_benchmark_without_a_score_decides_only_a_mean_of_benchmarks(average: str, enabled: bool) -> None:
    mix = EvaluationCollection(
        name="mix",
        average=cast(Any, average),
        benchmarks=(("bench_a", TASK_NAMES[:1]), ("bench_b", TASK_NAMES[1:])),
    )
    evaluations, queue, store, evaluation_id = make_harness_eval(collection=mix, stop_when_decided=enabled)
    finish_rollouts(queue, evaluation_id, 1, RolloutScore.failed())
    evaluations.results.settle("s1", evaluation_id)
    row = present(store.read(evaluation_id))
    if not enabled or average == "task":
        assert row.state == "running"
        return
    assert (row.state, row.stop_reason) == ("failed", "decided_stop")
    assert "benchmark 'bench_a'" in present(row.error)


def test_the_recorded_reason_of_an_item_decides_and_an_older_item_falls_back_to_its_error() -> None:
    item = WorkItem(
        queue=EVALUATIONS_QUEUE,
        id="r1",
        scenario="s1",
        kind="evaluation_rollout",
        payload={},
        error="reworded",
        ended_at=1.0,
        state="failed",
    )
    recorded = replace(item, metadata=stop_metadata("decided_stop", "reworded"))
    assert item_stop_reason(recorded) == "decided_stop" and rollout_cancelled(recorded)
    # Another error came after the record, and an item that runs again has not failed.
    assert item_stop_reason(replace(recorded, error="the agent crashed")) is None
    assert item_stop_reason(replace(recorded, state="queued", ended_at=None)) is None
    # A reason that this version does not know does not fall back to the text.
    newer = {STOP_REASON_METADATA: {"reason": "a newer reason", "error": CANCELLED_ERROR}}
    assert item_stop_reason(replace(item, error=CANCELLED_ERROR, metadata=newer)) is None
    assert item_stop_reason(item) is None
    for error, reason in ITEM_ERROR_STOP_REASONS.items():
        assert item_stop_reason(replace(item, error=error)) == reason


def test_progress_that_an_older_reef_kept_gets_the_ended_scored_share() -> None:
    assert with_ended_scored_share({"scored": 1, "ended": 2, "total": 4})["ended_scored_share"] == 0.5
    assert with_ended_scored_share({"scored": 0, "ended": 0, "total": 4})["ended_scored_share"] is None
    assert with_ended_scored_share({"scored": 1, "total": 4})["ended_scored_share"] is None
