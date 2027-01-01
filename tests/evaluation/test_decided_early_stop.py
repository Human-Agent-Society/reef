"""Tests for opt-in early stopping of mathematically decided evaluations (Part of #2161)."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from itertools import product
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from reef.control.api.app import assemble_evaluations
from reef.control.data_access import DataAccess
from reef.control.dispatcher import Dispatcher
from reef.control.evaluation_progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    DECIDED_STOP_PREFIX,
    evaluation_stop_reason,
    rollout_cancelled,
    rollout_work,
)
from reef.control.evaluation_reads import EvaluationReads
from reef.control.evaluations.artifact_evaluations import ArtifactEvaluations
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest, ArtifactEvaluationSettings
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATIONS_CONTRACT,
    EVALUATIONS_QUEUE,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    EvaluationRollout,
    RolloutResult,
    rollout_item_id,
)
from reef.core.work.queue import NewWork
from reef.data.assignments import checked_metadata
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.evaluation.selection import VersionScores
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import EvaluationStart, EvaluationStateConflictError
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
    settings = ArtifactEvaluationSettings(
        model="m", task_names=("t1",), **({"stop_when_decided": True} if enabled else {})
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
        data=DataAccess(None, queue, None),
        evaluation_reads=EvaluationReads(source, queue, None),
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
    store = SQLiteScenarioDatabase().evaluation_store()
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
        store=SimpleNamespace(evaluations=store),
    )
    for index in range(queued_count):
        queue.append(first_rollout_work(evaluation_id, index))
    return evaluation_control(queue, scenario), queue, store, evaluation_id


def finish_rollouts(queue: WorkQueue, evaluation_id: str, count: int, score: RolloutScore) -> None:
    """Take the next ``count`` rollouts in task order from the first, and finish each with ``score``."""
    for index in range(count):
        claimed = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None and claimed.id == rollout_item_id(evaluation_id, index, 0)
        queue.finish(EVALUATIONS_QUEUE, claimed.id, "worker-1", RolloutResult(score).to_json())


@pytest.mark.unit
def test_settle_stops_early_only_when_opt_in_decided_fail() -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(min_scored_share=0.75)
    # Fail first 2 of 4 rollouts => max scored share is 2/4 = 0.5 < 0.75 regardless of score bounds.
    finish_rollouts(queue, evaluation_id, 2, RolloutScore.failed())
    assert evaluations.results.settle_rollout_prefix("s1", store.read(evaluation_id)) is None
    evaluations.results.settle("s1", evaluation_id)
    stopped = store.read(evaluation_id)
    assert (stopped.state, stopped.stop_reason, evaluation_stop_reason(stopped)) == (
        "failed",
        "decided_stop",
        "decided_stop",
    )
    assert stopped.error.startswith(DECIDED_STOP_PREFIX)
    for index in (2, 3):
        remaining = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, index, 0))
        assert (remaining.state, remaining.error, rollout_cancelled(remaining)) == ("failed", DECIDED_ERROR, True)

    # With stop_when_decided=False, the same failed rollouts do NOT stop early.
    evaluations, queue, store, evaluation_id = make_harness_eval(min_scored_share=0.75, stop_when_decided=False)
    finish_rollouts(queue, evaluation_id, 2, RolloutScore.failed())
    evaluations.results.settle("s1", evaluation_id)
    assert store.read(evaluation_id).state == "running"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("finished_count", "options"),
    [
        # RolloutScore permits values > 1, so two scores of 0 do not decide the mean.
        (2, {}),
        # Benchmark-weighted collection: three scores of 0 in benchmark A and one task left in benchmark B.
        (
            3,
            {
                "min_mean_score": 0.4,
                "collection": EvaluationCollection(
                    name="bench-mix",
                    average="benchmark",
                    benchmarks=(("bench_a", ("t1", "t2", "t3")), ("bench_b", ("t4",))),
                ),
            },
        ),
    ],
    ids=["unbounded-mean", "benchmark-mean"],
)
def test_settle_keeps_an_evaluation_running_that_no_scored_share_decides(finished_count, options) -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(**options)
    finish_rollouts(queue, evaluation_id, finished_count, RolloutScore.scored(0.0))
    assert evaluations.results.settle_rollout_prefix("s1", store.read(evaluation_id)) is None
    evaluations.results.settle("s1", evaluation_id)
    assert store.read(evaluation_id).state == "running"
    assert queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 3, 0)).state == "queued"


@pytest.mark.unit
def test_resume_bypasses_decided_stop() -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(min_scored_share=0.75)
    finish_rollouts(queue, evaluation_id, 2, RolloutScore.failed())
    evaluations.results.settle("s1", evaluation_id)
    assert store.read(evaluation_id).stop_reason == "decided_stop"

    assert evaluations.run_again("s1", evaluation_id, "resume").state == "running"
    assert store.read(evaluation_id).state == "running"
    first = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
    assert first.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True
    for index in (2, 3):
        remaining = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, index, 0))
        assert remaining.state == "queued" and remaining.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True


@pytest.mark.unit
def test_retry_after_decided_stop_preserves_unstarted_rollouts_for_resume() -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(
        min_mean_score=0.5, min_scored_share=1.0, queued_count=1, max_concurrent_rollouts=1
    )
    first_id, second_id = (rollout_item_id(evaluation_id, index, 0) for index in (0, 1))
    finish_rollouts(queue, evaluation_id, 1, RolloutScore.failed())
    evaluations.results.settle("s1", evaluation_id)
    assert store.read(evaluation_id).stop_reason == "decided_stop"
    assert queue.read(EVALUATIONS_QUEUE, second_id) is None

    assert evaluations.run_again("s1", evaluation_id, "retry").state == "running"
    first = queue.read(EVALUATIONS_QUEUE, first_id)
    assert first.metadata.get(RETRY_STOP_METADATA) == 3
    assert first.metadata.get(RETRY_STOP_REASON_METADATA) == "decided_stop"
    assert queue.read(EVALUATIONS_QUEUE, second_id) is None

    # After the retried rollout succeeds, unstarted rollouts still wait for resume with decided_stop.
    finish_rollouts(queue, evaluation_id, 1, RolloutScore.scored(1.0))
    evaluations.results.settle("s1", evaluation_id)
    stopped = store.read(evaluation_id)
    assert (stopped.state, stopped.stop_reason) == ("failed", "decided_stop")
    assert stopped.error.startswith(DECIDED_STOP_PREFIX)
    assert queue.read(EVALUATIONS_QUEUE, second_id) is None

    # Explicit resume clears the stop markers, sets bypass, and admits the next unstarted rollout.
    assert evaluations.run_again("s1", evaluation_id, "resume").state == "running"
    first = queue.read(EVALUATIONS_QUEUE, first_id)
    assert first.metadata.get(RETRY_STOP_METADATA) is False
    assert first.metadata.get(RETRY_STOP_REASON_METADATA) is False
    assert first.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True
    assert queue.read(EVALUATIONS_QUEUE, second_id) is not None


@pytest.mark.unit
def test_worker_metadata_rejects_control_decided_stop_keys() -> None:
    _, queue, _, evaluation_id = make_harness_eval(queued_count=1)
    item = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
    for key, val in ((DECIDED_STOP_BYPASS_METADATA, True), (RETRY_STOP_REASON_METADATA, "decided_stop")):
        with pytest.raises(ValueError, match=f"metadata key {key!r} is not a worker annotation"):
            checked_metadata(EVALUATIONS_CONTRACT, item, {key: val})
        assert checked_metadata(EVALUATIONS_CONTRACT, item, {key: val}, allow_control_keys=True) == {key: val}
    with pytest.raises(ValueError):
        checked_metadata(EVALUATIONS_CONTRACT, item, {DECIDED_STOP_BYPASS_METADATA: "yes"}, allow_control_keys=True)


@pytest.mark.unit
def test_resume_after_cancel_sets_bypass_and_fails_on_missing_row(monkeypatch: pytest.MonkeyPatch) -> None:
    evaluations, queue, store, evaluation_id = make_harness_eval(min_scored_share=1.0)
    item_ids = [rollout_item_id(evaluation_id, index, 0) for index in range(4)]
    queue.cancel_items(EVALUATIONS_QUEUE, item_ids, CANCELLED_ERROR)
    store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled")

    assert evaluations.run_again("s1", evaluation_id, "resume").state == "running"
    for item_id in item_ids:
        assert queue.read(EVALUATIONS_QUEUE, item_id).metadata.get(DECIDED_STOP_BYPASS_METADATA) is True

    # If retention removes a row before write_metadata persists the bypass, resume raises conflict before reopening.
    store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled")
    queue.cancel_items(EVALUATIONS_QUEUE, item_ids, CANCELLED_ERROR)
    monkeypatch.setattr(queue, "write_metadata", Mock(return_value=None))
    with pytest.raises(EvaluationStateConflictError, match="no longer keeps its rollouts"):
        evaluations.run_again("s1", evaluation_id, "resume")
    assert store.read(evaluation_id).state == "failed"


@pytest.mark.unit
def test_resume_pending_start_appends_valid_newwork_and_sets_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    def cancelled_before_its_first_work() -> tuple[ArtifactEvaluations, WorkQueue, SQLEvaluationStore, str, str]:
        work = first_rollout_work("eval-decided-1", 0)
        evaluations, queue, store, evaluation_id = make_harness_eval(
            queued_count=0, first_work_json=json.dumps(asdict(work))
        )
        store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled")
        return evaluations, queue, store, evaluation_id, work.id

    evaluations, queue, store, evaluation_id, work_id = cancelled_before_its_first_work()
    assert evaluations.run_again("s1", evaluation_id, "resume").state == "running"
    assert store.pending_start(evaluation_id) is None
    assert queue.read(EVALUATIONS_QUEUE, work_id).metadata.get(DECIDED_STOP_BYPASS_METADATA) is True

    # When bypass write returns None or raises after append, the appended item is cancelled and the start stays pending.
    for write, error, message in (
        (Mock(return_value=None), EvaluationStateConflictError, "no longer keeps its rollouts"),
        (Mock(side_effect=RuntimeError("metadata write failed")), RuntimeError, "metadata write failed"),
    ):
        evaluations, queue, store, evaluation_id, work_id = cancelled_before_its_first_work()
        monkeypatch.setattr(queue, "write_metadata", write)
        with pytest.raises(error, match=message):
            evaluations.run_again("s1", evaluation_id, "resume")
        assert store.pending_start(evaluation_id) is not None
        cancelled = queue.read(EVALUATIONS_QUEUE, work_id)
        assert (cancelled.state, cancelled.error) == ("failed", CANCELLED_ERROR)
