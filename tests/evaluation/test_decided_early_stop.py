"""Tests for opt-in early stopping of mathematically decided evaluations (Part of #2161)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pytest

from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.automatic_evaluations import AutomaticEvaluations
from reef.control.operations.evaluation_admission import EvaluationAdmission
from reef.control.operations.evaluation_progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    DECIDED_STOP_PREFIX,
    evaluation_stop_reason,
    rollout_cancelled,
    rollout_work,
)
from reef.control.operations.evaluation_results import EvaluationResults
from reef.core.evaluation import (
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    EvaluationCollection,
    PolicyModel,
)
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
from reef.data.assignments import checked_metadata
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.evaluations import EVALUATION_STOP_REASONS, EvaluationStateConflictError, StoredEvaluation
from reef.storage.sql.coordination.store import memory_coordination


@pytest.mark.unit
def test_decided_outcome_math_and_edge_cases() -> None:
    rule = EvaluatedActivation(min_mean_score=0.6, min_scored_share=0.8)
    # 3 failures out of 10 => max scored share is 0.7 < 0.8 => fail regardless of score range.
    assert rule.decided_outcome(10, [None, None, None]) == "fail"
    # Even with an out-of-bounds score, unreachable min_scored_share still fails.
    assert rule.decided_outcome(10, [5.0, None, None, None]) == "fail"
    # Out-of-bounds score with reachable min_scored_share falls back to None.
    assert rule.decided_outcome(10, [1.5, 0.0]) is None
    # 5 zeros out of 10 => even if remaining 5 score 1.0, mean is 0.5 < 0.6 => fail.
    assert rule.decided_outcome(10, [0.0, 0.0, 0.0, 0.0, 0.0]) == "fail"
    # 4 zeros out of 10 => remaining 6 scoring 1.0 gives mean 0.6 >= 0.6 => still undecided (exact tie).
    assert rule.decided_outcome(10, [0.0, 0.0, 0.0, 0.0]) is None
    # 8 ones out of 10 => scored_share 0.8 >= 0.8, worst remaining 2 zeros => mean 0.8 >= 0.6 => pass.
    assert rule.decided_outcome(10, [1.0] * 8) == "pass"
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
    # With score_bounds=None, only min_scored_share is checked; low or >1 scores do not decide the outcome.
    assert rule.decided_outcome(10, [None, None, None], score_bounds=None) == "fail"
    assert rule.decided_outcome(10, [0.0, 0.0, 0.0, 0.0, 0.0], score_bounds=None) is None
    assert rule.decided_outcome(10, [1.5, 0.0], score_bounds=None) is None
    assert rule.decided_outcome(10, [1.0] * 8, score_bounds=None) is None

    with pytest.raises(ValueError, match="total"):
        rule.decided_outcome(0, [])
    with pytest.raises(ValueError, match="exceeds total"):
        rule.decided_outcome(2, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="score_bounds"):
        rule.decided_outcome(2, [], score_bounds=(1.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        rule.decided_outcome(2, [math.nan])


@pytest.mark.unit
def test_stop_when_decided_request_and_settings_json_round_trip() -> None:
    assert "decided_stop" in EVALUATION_STOP_REASONS
    default_settings = ArtifactEvaluationSettings(model="m", task_names=("t1",))
    assert default_settings.stop_when_decided is False
    assert "stop_when_decided" not in default_settings.to_json()
    assert ArtifactEvaluationSettings.from_json(default_settings.to_json()).stop_when_decided is False

    enabled_settings = ArtifactEvaluationSettings(model="m", task_names=("t1",), stop_when_decided=True)
    encoded = enabled_settings.to_json()
    assert encoded["stop_when_decided"] is True
    assert ArtifactEvaluationSettings.from_json(encoded).stop_when_decided is True

    request = enabled_settings.request("art-1", "weights", task_sandbox_provider="docker")
    assert request.stop_when_decided is True
    assert request.to_json()["stop_when_decided"] is True
    assert ArtifactEvaluationRequest.from_json(request.to_json()).stop_when_decided is True

    default_request = default_settings.request("art-1", "weights", task_sandbox_provider="docker")
    assert "stop_when_decided" not in default_request.to_json()
    assert ArtifactEvaluationRequest.from_json(default_request.to_json()).stop_when_decided is False

    with pytest.raises(ValueError, match="stop_when_decided"):
        ArtifactEvaluationSettings(model="m", task_names=("t1",), stop_when_decided="yes")  # type: ignore[arg-type]


@dataclass
class FakeEvalStore:
    stored: StoredEvaluation
    failed_calls: list[tuple[str, str, str | None]] = field(default_factory=list)
    begun: list[str] = field(default_factory=list)
    progress: list[dict[str, Any]] = field(default_factory=list)

    def read(self, evaluation_id: str) -> StoredEvaluation | None:
        return self.stored if evaluation_id == self.stored.evaluation_id else None

    def begin(self, evaluation_id: str) -> StoredEvaluation:
        self.begun.append(evaluation_id)
        self.stored = StoredEvaluation(
            evaluation_id=self.stored.evaluation_id,
            owner=self.stored.owner,
            request=self.stored.request,
            state="running",
            created_at=self.stored.created_at,
        )
        return self.stored

    def fail(
        self, evaluation_id: str, *, error: str, finished_at: float, stop_reason: str | None = None
    ) -> StoredEvaluation:
        self.failed_calls.append((evaluation_id, error, stop_reason))
        self.stored = StoredEvaluation(
            evaluation_id=self.stored.evaluation_id,
            owner=self.stored.owner,
            request=self.stored.request,
            state="failed",
            created_at=self.stored.created_at,
            finished_at=finished_at,
            error=error,
            stop_reason=stop_reason,
        )
        return self.stored

    def reopen(self, evaluation_id: str) -> StoredEvaluation:
        self.stored = StoredEvaluation(
            evaluation_id=self.stored.evaluation_id,
            owner=self.stored.owner,
            request=self.stored.request,
            state="running",
            created_at=self.stored.created_at,
        )
        return self.stored

    def record_progress(self, evaluation_id: str, progress: Any) -> None:
        self.progress.append({"evaluation_id": evaluation_id, "progress": progress})

    def keep_ended_progress(self, evaluation_id: str, finished_at: float, progress: Any) -> None:
        self.progress.append({"evaluation_id": evaluation_id, "finished_at": finished_at, "progress": progress})


class FakeLockedContext:
    def __init__(self, scenario: Any) -> None:
        self.scenario = scenario

    def __enter__(self) -> Any:
        return self.scenario

    def __exit__(self, *args: object) -> None:
        return None


def make_harness_eval(
    *,
    stop_when_decided: bool,
    min_mean_score: float = 0.7,
    min_scored_share: float = 0.0,
    collection: EvaluationCollection | None = None,
) -> tuple[EvaluationResults, Any, FakeEvalStore, str]:
    evaluation_id = "eval-decided-1"
    request = ArtifactEvaluationRequest(
        artifact_id="art-1",
        component="weights",
        model="m",
        task_names=("t1", "t2", "t3", "t4"),
        rollouts_per_task=1,
        sandbox="docker",
        collection=collection,
        stop_when_decided=stop_when_decided,
    )
    stored = StoredEvaluation(
        evaluation_id=evaluation_id,
        owner="owner-1",
        request=request,
        state="running",
        created_at=0.0,
    )
    eval_store = FakeEvalStore(stored=stored)
    coordination = memory_coordination()
    scenario = SimpleNamespace(
        activation_rule=EvaluatedActivation(min_mean_score=min_mean_score, min_scored_share=min_scored_share),
        store=SimpleNamespace(evaluations=eval_store),
    )
    dispatcher = SimpleNamespace(
        queue=coordination.work_queue,
        locked_scenario=lambda name: FakeLockedContext(scenario),
        has_scenario=lambda name: True,
    )
    results = EvaluationResults(cast(Dispatcher, dispatcher))
    for index, task in enumerate(request.task_names):
        rollout = EvaluationRollout(
            scenario="s1",
            evaluation_id=evaluation_id,
            artifact_id="art-1",
            component="weights",
            task_index=index,
            task_name=task,
            repeat=0,
            model=PolicyModel("m"),
            agent={"name": "nop"},
            sandbox="docker",
            selection={"weights": "art-1"},
        )
        coordination.work_queue.append(rollout_work(rollout))
    return results, coordination.work_queue, eval_store, evaluation_id


@pytest.mark.unit
def test_settle_stops_early_only_when_opt_in_decided_fail() -> None:
    results, queue, eval_store, evaluation_id = make_harness_eval(
        stop_when_decided=True, min_mean_score=0.7, min_scored_share=0.75
    )
    # Fail first 2 of 4 rollouts => max scored share is 2/4 = 0.5 < 0.75 regardless of score bounds.
    for index in (0, 1):
        item_id = rollout_item_id(evaluation_id, index, 0)
        claimed = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None and claimed.id == item_id
        queue.finish(
            EVALUATIONS_QUEUE,
            claimed.id,
            "worker-1",
            RolloutResult(RolloutScore.failed()).to_json(),
        )
    assert results.settle_rollout_prefix("s1", eval_store.stored) is None
    results.settle("s1", evaluation_id)
    assert eval_store.stored.state == "failed"
    assert eval_store.stored.stop_reason == "decided_stop"
    assert (eval_store.stored.error or "").startswith(DECIDED_STOP_PREFIX)
    assert evaluation_stop_reason(eval_store.stored) == "decided_stop"
    for index in (2, 3):
        remaining = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, index, 0))
        assert remaining is not None
        assert remaining.state == "failed"
        assert remaining.error == DECIDED_ERROR
        assert rollout_cancelled(remaining) is True

    # With stop_when_decided=False, the same failed rollouts do NOT stop early.
    results_off, queue_off, store_off, eval_off = make_harness_eval(
        stop_when_decided=False, min_mean_score=0.7, min_scored_share=0.75
    )
    for _index in (0, 1):
        claimed = queue_off.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None
        queue_off.finish(
            EVALUATIONS_QUEUE,
            claimed.id,
            "worker-1",
            RolloutResult(RolloutScore.failed()).to_json(),
        )
    results_off.settle("s1", eval_off)
    assert store_off.stored.state == "running"
    assert store_off.failed_calls == []


@pytest.mark.unit
def test_settle_skips_mean_bound_early_stop_without_enforced_bounds() -> None:
    # Flat evaluation: RolloutScore permits values > 1, so two 0.0 scores must not stop early.
    results, queue, eval_store, evaluation_id = make_harness_eval(
        stop_when_decided=True, min_mean_score=0.7, min_scored_share=0.0
    )
    for index in (0, 1):
        claimed = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None and claimed.id == rollout_item_id(evaluation_id, index, 0)
        queue.finish(EVALUATIONS_QUEUE, claimed.id, "worker-1", RolloutResult(RolloutScore.scored(0.0)).to_json())
    results.settle("s1", evaluation_id)
    assert eval_store.stored.state == "running"
    assert eval_store.failed_calls == []

    # Benchmark-weighted collection: three 0.0 scores in benchmark A and one task left in benchmark B.
    collection = EvaluationCollection(
        name="bench-mix",
        average="benchmark",
        benchmarks=(("bench_a", ("t1", "t2", "t3")), ("bench_b", ("t4",))),
    )
    results_b, queue_b, store_b, eval_b = make_harness_eval(
        stop_when_decided=True, min_mean_score=0.4, min_scored_share=0.0, collection=collection
    )
    for index in (0, 1, 2):
        claimed = queue_b.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None and claimed.id == rollout_item_id(eval_b, index, 0)
        queue_b.finish(EVALUATIONS_QUEUE, claimed.id, "worker-1", RolloutResult(RolloutScore.scored(0.0)).to_json())
    results_b.settle("s1", eval_b)
    assert store_b.stored.state == "running"
    assert store_b.failed_calls == []


@pytest.mark.unit
def test_resume_bypasses_decided_stop() -> None:
    results, queue, eval_store, evaluation_id = make_harness_eval(
        stop_when_decided=True, min_mean_score=0.7, min_scored_share=0.75
    )
    for index in (0, 1):
        claimed = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None and claimed.id == rollout_item_id(evaluation_id, index, 0)
        queue.finish(EVALUATIONS_QUEUE, claimed.id, "worker-1", RolloutResult(RolloutScore.failed()).to_json())
    results.settle("s1", evaluation_id)
    assert eval_store.stored.state == "failed"
    assert eval_store.stored.stop_reason == "decided_stop"

    scenario = SimpleNamespace(
        activation_rule=EvaluatedActivation(min_mean_score=0.7, min_scored_share=0.75),
        store=SimpleNamespace(evaluations=eval_store),
    )
    dispatcher = SimpleNamespace(
        queue=queue,
        locked_scenario=lambda name: FakeLockedContext(scenario),
        has_scenario=lambda name: True,
    )
    evaluations = ArtifactEvaluations.__new__(ArtifactEvaluations)
    evaluations.dispatcher = cast(Dispatcher, dispatcher)
    evaluations.queue = queue
    evaluations.results = results
    evaluations.automatic = AutomaticEvaluations(evaluations, EvaluationAdmission(evaluations))
    evaluations.results.settle_changed = lambda s, eid: results.settle(s, eid)  # type: ignore[method-assign]

    resumed = evaluations.resume("s1", evaluation_id)
    assert resumed is not None
    assert resumed.state == "running"
    assert eval_store.stored.state == "running"
    first = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
    assert first is not None and first.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True
    for index in (2, 3):
        remaining = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, index, 0))
        assert remaining is not None
        assert remaining.state == "queued"
        assert remaining.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True


@pytest.mark.unit
def test_retry_after_decided_stop_preserves_unstarted_rollouts_for_resume() -> None:
    evaluation_id = "eval-decided-concurrency"
    request = ArtifactEvaluationRequest(
        artifact_id="art-1",
        component="weights",
        model="m",
        task_names=("t1", "t2", "t3", "t4"),
        rollouts_per_task=1,
        sandbox="docker",
        max_concurrent_rollouts=1,
        stop_when_decided=True,
    )
    stored = StoredEvaluation(
        evaluation_id=evaluation_id,
        owner="owner-1",
        request=request,
        state="running",
        created_at=0.0,
    )
    eval_store = FakeEvalStore(stored=stored)
    coordination = memory_coordination()
    queue = coordination.work_queue
    scenario = SimpleNamespace(
        name="s1",
        activation_rule=EvaluatedActivation(min_mean_score=0.5, min_scored_share=1.0),
        store=SimpleNamespace(evaluations=eval_store),
    )
    dispatcher = SimpleNamespace(
        queue=queue,
        locked_scenario=lambda name: FakeLockedContext(scenario),
        has_scenario=lambda name: True,
    )
    results = EvaluationResults(cast(Dispatcher, dispatcher))
    first_rollout = EvaluationRollout(
        scenario="s1",
        evaluation_id=evaluation_id,
        artifact_id="art-1",
        component="weights",
        task_index=0,
        task_name="t1",
        repeat=0,
        model=PolicyModel("m"),
        agent={"name": "nop"},
        sandbox="docker",
        selection={"weights": "art-1"},
    )
    queue.append(rollout_work(first_rollout))

    claimed = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
    assert claimed is not None and claimed.id == rollout_item_id(evaluation_id, 0, 0)
    queue.finish(EVALUATIONS_QUEUE, claimed.id, "worker-1", RolloutResult(RolloutScore.failed()).to_json())
    results.settle("s1", evaluation_id)
    assert eval_store.stored.state == "failed"
    assert eval_store.stored.stop_reason == "decided_stop"
    assert queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 1, 0)) is None

    evaluations = ArtifactEvaluations.__new__(ArtifactEvaluations)
    evaluations.dispatcher = cast(Dispatcher, dispatcher)
    evaluations.queue = queue
    evaluations.results = results
    evaluations.automatic = AutomaticEvaluations(evaluations, EvaluationAdmission(evaluations))
    evaluations.results.settle_changed = lambda s, eid: results.settle(s, eid)  # type: ignore[method-assign]

    retried = evaluations.retry("s1", evaluation_id)
    assert retried is not None and retried.state == "running"
    item0 = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
    assert item0 is not None
    assert item0.metadata.get(RETRY_STOP_METADATA) == 3
    assert item0.metadata.get(RETRY_STOP_REASON_METADATA) == "decided_stop"
    assert queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 1, 0)) is None

    # After the retried rollout succeeds, unstarted rollouts still wait for resume with decided_stop.
    claimed_retry = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
    assert claimed_retry is not None and claimed_retry.id == rollout_item_id(evaluation_id, 0, 0)
    queue.finish(EVALUATIONS_QUEUE, claimed_retry.id, "worker-1", RolloutResult(RolloutScore.scored(1.0)).to_json())
    results.settle("s1", evaluation_id)
    assert eval_store.stored.state == "failed"
    assert eval_store.stored.stop_reason == "decided_stop"
    assert (eval_store.stored.error or "").startswith(DECIDED_STOP_PREFIX)
    assert queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 1, 0)) is None

    # Explicit resume clears the stop markers, sets bypass, and admits the next unstarted rollout.
    resumed = evaluations.resume("s1", evaluation_id)
    assert resumed is not None and resumed.state == "running"
    item0_after = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
    assert item0_after is not None
    assert item0_after.metadata.get(RETRY_STOP_METADATA) is False
    assert item0_after.metadata.get(RETRY_STOP_REASON_METADATA) is False
    assert item0_after.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True
    assert queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 1, 0)) is not None


@pytest.mark.unit
def test_worker_metadata_rejects_control_decided_stop_keys() -> None:
    _, queue, _, evaluation_id = make_harness_eval(stop_when_decided=True, min_mean_score=0.7, min_scored_share=0.75)
    item = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
    assert item is not None
    for key, val in ((DECIDED_STOP_BYPASS_METADATA, True), (RETRY_STOP_REASON_METADATA, "decided_stop")):
        with pytest.raises(ValueError, match=f"metadata key {key!r} is not a worker annotation"):
            checked_metadata(EVALUATIONS_CONTRACT, item, {key: val})
        assert checked_metadata(EVALUATIONS_CONTRACT, item, {key: val}, allow_control_keys=True) == {key: val}
    with pytest.raises(ValueError):
        checked_metadata(EVALUATIONS_CONTRACT, item, {DECIDED_STOP_BYPASS_METADATA: "yes"}, allow_control_keys=True)


@pytest.mark.unit
def test_resume_after_cancel_sets_bypass_and_fails_on_missing_row() -> None:
    results, queue, eval_store, evaluation_id = make_harness_eval(
        stop_when_decided=True, min_mean_score=0.7, min_scored_share=1.0
    )
    queue.cancel_items(
        EVALUATIONS_QUEUE,
        [rollout_item_id(evaluation_id, i, 0) for i in range(4)],
        CANCELLED_ERROR,
    )
    eval_store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=1.0, stop_reason="cancelled")

    scenario = SimpleNamespace(
        name="s1",
        activation_rule=EvaluatedActivation(min_mean_score=0.7, min_scored_share=1.0),
        store=SimpleNamespace(evaluations=eval_store),
    )
    dispatcher = SimpleNamespace(
        queue=queue,
        locked_scenario=lambda name: FakeLockedContext(scenario),
        has_scenario=lambda name: True,
    )
    evaluations = ArtifactEvaluations.__new__(ArtifactEvaluations)
    evaluations.dispatcher = cast(Dispatcher, dispatcher)
    evaluations.queue = queue
    evaluations.results = results
    evaluations.automatic = AutomaticEvaluations(evaluations, EvaluationAdmission(evaluations))
    evaluations.results.settle_changed = lambda s, eid: results.settle(s, eid)  # type: ignore[method-assign]

    resumed = evaluations.resume("s1", evaluation_id)
    assert resumed is not None and resumed.state == "running"
    for index in range(4):
        row = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, index, 0))
        assert row is not None
        assert row.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True

    # If retention removes a row before write_metadata persists the bypass, resume raises conflict before reopening.
    eval_store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=2.0, stop_reason="cancelled")
    queue.cancel_items(
        EVALUATIONS_QUEUE,
        [rollout_item_id(evaluation_id, i, 0) for i in range(4)],
        CANCELLED_ERROR,
    )
    original_write = queue.write_metadata
    queue.write_metadata = lambda *args, **kwargs: None
    try:
        with pytest.raises(EvaluationStateConflictError, match="no longer keeps its rollouts"):
            evaluations.resume("s1", evaluation_id)
        assert eval_store.stored.state == "failed"
    finally:
        queue.write_metadata = original_write


@pytest.mark.unit
def test_resume_pending_start_appends_valid_newwork_and_sets_bypass() -> None:
    import json

    from reef.core.work.queue import NewWork
    from reef.storage.scenario.evaluations import KeyedEvaluationStore

    class FakePendingStartStore(FakeEvalStore, KeyedEvaluationStore):
        def __init__(self, stored: StoredEvaluation, first_work_json: str) -> None:
            FakeEvalStore.__init__(self, stored=stored)
            self.first_work_json = first_work_json
            self.completed_starts: list[str] = []

        def pending_start(self, evaluation_id: str) -> str | None:
            return self.first_work_json if evaluation_id == self.stored.evaluation_id else None

        def complete_start(self, evaluation_id: str) -> None:
            self.completed_starts.append(evaluation_id)

        def create(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def pending_starts(self) -> Any:
            raise NotImplementedError

        def read_started(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def start_ids(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def accept_if_absent(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def read_by_key(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def list_for_owner(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def finish(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def limit_rollouts(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def newest(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
            raise NotImplementedError

        def newest_for_owner(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def page(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def page_for_owner(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def count_running_for_owner(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def pending_activations(self) -> Any:
            raise NotImplementedError

        def clear_activation_pending(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def cancel_running(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

        def queued_or_running(self) -> Any:
            raise NotImplementedError

        def delete(self, *args: object, **kwargs: object) -> Any:
            raise NotImplementedError

    evaluation_id = "eval-pending-start"
    request = ArtifactEvaluationRequest(
        artifact_id="art-1",
        component="weights",
        model="m",
        task_names=("t1", "t2"),
        rollouts_per_task=1,
        sandbox="docker",
        stop_when_decided=True,
    )
    stored = StoredEvaluation(
        evaluation_id=evaluation_id,
        owner="owner-1",
        request=request,
        state="failed",
        created_at=0.0,
        finished_at=1.0,
        error=CANCELLED_ERROR,
        stop_reason="cancelled",
    )
    first_rollout = EvaluationRollout(
        scenario="s1",
        evaluation_id=evaluation_id,
        artifact_id="art-1",
        component="weights",
        task_index=0,
        task_name="t1",
        repeat=0,
        model=PolicyModel("m"),
        agent={"name": "nop"},
        sandbox="docker",
        selection={"weights": "art-1"},
    )
    work = rollout_work(first_rollout)
    first_work_json = json.dumps(
        {
            "queue": work.queue,
            "id": work.id,
            "scenario": work.scenario,
            "kind": work.kind,
            "payload": dict(work.payload),
            "serial_key": work.serial_key,
            "available_at": work.available_at,
        }
    )
    assert isinstance(NewWork(**json.loads(first_work_json)), NewWork)
    eval_store = FakePendingStartStore(stored=stored, first_work_json=first_work_json)
    queue = memory_coordination().work_queue
    scenario = SimpleNamespace(
        name="s1",
        activation_rule=EvaluatedActivation(min_mean_score=0.7, min_scored_share=1.0),
        store=SimpleNamespace(evaluations=eval_store),
    )
    dispatcher = SimpleNamespace(
        queue=queue,
        locked_scenario=lambda name: FakeLockedContext(scenario),
        has_scenario=lambda name: True,
    )
    results = EvaluationResults(cast(Dispatcher, dispatcher))
    evaluations = ArtifactEvaluations.__new__(ArtifactEvaluations)
    evaluations.dispatcher = cast(Dispatcher, dispatcher)
    evaluations.queue = queue
    evaluations.results = results
    evaluations.automatic = AutomaticEvaluations(evaluations, EvaluationAdmission(evaluations))
    evaluations.results.settle_changed = lambda s, eid: None  # type: ignore[method-assign]
    evaluations.results.finisher.start_work_expired = lambda s: False  # type: ignore[method-assign]

    resumed = evaluations.resume("s1", evaluation_id)
    assert resumed is not None and resumed.state == "running"
    assert eval_store.completed_starts == [evaluation_id]
    queued = queue.read(EVALUATIONS_QUEUE, work.id)
    assert queued is not None
    assert queued.metadata.get(DECIDED_STOP_BYPASS_METADATA) is True

    # When bypass write returns None or raises after append, the appended item is cancelled and complete_start skipped.
    for failure in (None, RuntimeError("metadata write failed")):
        fail_store = FakePendingStartStore(stored=stored, first_work_json=first_work_json)
        fail_queue = memory_coordination().work_queue
        fail_scenario = SimpleNamespace(
            name="s1",
            activation_rule=EvaluatedActivation(min_mean_score=0.7, min_scored_share=1.0),
            store=SimpleNamespace(evaluations=fail_store),
        )
        fail_dispatcher = SimpleNamespace(
            queue=fail_queue,
            locked_scenario=lambda name, sc=fail_scenario: FakeLockedContext(sc),
            has_scenario=lambda name: True,
        )
        fail_results = EvaluationResults(cast(Dispatcher, fail_dispatcher))
        fail_evals = ArtifactEvaluations.__new__(ArtifactEvaluations)
        fail_evals.dispatcher = cast(Dispatcher, fail_dispatcher)
        fail_evals.queue = fail_queue
        fail_evals.results = fail_results
        fail_evals.automatic = AutomaticEvaluations(fail_evals, EvaluationAdmission(fail_evals))
        fail_evals.results.settle_changed = lambda s, eid: None  # type: ignore[method-assign]
        fail_evals.results.finisher.start_work_expired = lambda s: False  # type: ignore[method-assign]

        if failure is None:
            fail_queue.write_metadata = lambda *args, **kwargs: None
            with pytest.raises(EvaluationStateConflictError, match="no longer keeps its rollouts"):
                fail_evals.resume("s1", evaluation_id)
        else:

            def raise_write(*args: object, err: RuntimeError = failure, **kwargs: object) -> Any:
                raise err

            fail_queue.write_metadata = raise_write
            with pytest.raises(RuntimeError, match="metadata write failed"):
                fail_evals.resume("s1", evaluation_id)

        assert fail_store.completed_starts == []
        cancelled_item = fail_queue.read(EVALUATIONS_QUEUE, work.id)
        assert cancelled_item is not None
        assert cancelled_item.state == "failed"
        assert cancelled_item.error == CANCELLED_ERROR


@pytest.mark.unit
def test_settle_does_not_cancel_rollouts_on_decided_pass() -> None:
    results, queue, eval_store, evaluation_id = make_harness_eval(stop_when_decided=True, min_mean_score=0.7)
    # Finish first 3 of 4 rollouts with score 1.0 => worst possible mean is 3/4 = 0.75 >= 0.7.
    # Decided pass keeps running so remaining rollouts still contribute to the final reported score.
    for index in (0, 1, 2):
        item_id = rollout_item_id(evaluation_id, index, 0)
        claimed = queue.take(EVALUATIONS_QUEUE, "worker-1", ["evaluation_rollout"])
        assert claimed is not None and claimed.id == item_id
        queue.finish(
            EVALUATIONS_QUEUE,
            claimed.id,
            "worker-1",
            RolloutResult(RolloutScore.scored(1.0)).to_json(),
        )
    assert results.settle_rollout_prefix("s1", eval_store.stored) is None
    results.settle("s1", evaluation_id)
    assert eval_store.stored.state == "running"
    assert eval_store.failed_calls == []
    remaining = queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 3, 0))
    assert remaining is not None
    assert remaining.state == "queued"
