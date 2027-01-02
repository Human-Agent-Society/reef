"""Progress, settlement and the summary list of artifact evaluations."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import CANCELLED_ERROR, rollout_work
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout
from reef.core.work.queue import NewWork, WorkItem
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.evaluations import StoredEvaluation
from reef.storage.sql.scenario.evaluations import SQLEvaluationStore
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    created,
    finished,
)
from tests.support.polling import async_wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


def test_retention_after_read_preserves_legacy_rollout_names_and_scores(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
    try:
        dispatcher.lifecycle.registry.get_or_create("s", allow_implicit_creation=True)
        results = assemble_evaluations(dispatcher).results
        queue = dispatcher.coordination.work_queue
        request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
        with dispatcher.lifecycle.access.locked("s") as current:
            current.store.evaluations.create(evaluation_id="eval", owner="test", request=request, created_at=0.0)
        for index, name in enumerate(("add", "sort")):
            rollout = EvaluationRollout(
                "s", "eval", "a1", "weights", index, name, 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
            )
            queue.append(rollout_work(rollout))
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.start(EVALUATIONS_QUEUE, item.id, "w")
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(float(index)).to_json()})
        items = queue.items
        caller_thread = threading.get_ident()
        expired = False

        def expire_after_read(*args, **kwargs):
            nonlocal expired
            rows = items(*args, **kwargs)
            queue_name = args[0] if args else kwargs.get("queue")
            if (
                not expired
                and threading.get_ident() == caller_thread
                and queue_name == EVALUATIONS_QUEUE
                and kwargs.get("kind") == EVALUATION_ROLLOUT_KIND
                and rows
            ):
                expired = True
                queue.maintenance.delete_final(finished_before=time.time() + 1)
            return rows

        monkeypatch.setattr(queue, "items", expire_after_read)
        results.settle("s", "eval")
        assert expired is True
        with dispatcher.lifecycle.access.locked("s") as current:
            store = current.store.evaluations
            ended = store.read("eval")
            result = ended.result
            assert result.scores.to_json() == [{"task": "add", "scores": [0.0]}, {"task": "sort", "scores": [1.0]}]
            # A writer that used the absent task list as its denominator saved zero.
            store.keep_ended_progress("eval", ended.finished_at, {"total": 0, "scored": 2, "benchmarks": []})
        progress = dispatcher.evaluation_reads.status_json("s", [ended])[0]["progress"]
        assert (progress["total"], progress["scored"], progress["scored_share"]) == (2, 2, 1.0)
    finally:
        dispatcher.close()


def test_the_end_of_an_evaluation_keeps_its_progress_and_a_list_reads_no_rollout_after_it(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads

    def kept(evaluation_id: str) -> dict[str, object]:
        with dispatcher.lifecycle.access.locked("s") as current:
            return {
                key: progress
                for key, (_, progress) in current.store.evaluations.ended_progress([evaluation_id]).items()
            }

    def counted(service: EvaluationReads) -> list[str]:
        reads: list[str] = []
        read_rollouts = service.work.rollouts

        def counted_rollouts(evaluation_id: str, scenario: str, *, payload: bool = True) -> tuple[WorkItem, ...]:
            reads.append(evaluation_id)
            return read_rollouts(evaluation_id, scenario, payload=payload)

        monkeypatch.setattr(service.work, "rollouts", counted_rollouts)
        return reads

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            route = "/reef/scenarios/s/evaluations"
            first = (await (await client.post(route, headers=AUTH, json=body)).json())["evaluation_id"]
            assert kept(first) == {}
            for _ in range(2):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            # No list reads the evaluation here: the end keeps the progress.
            await async_wait_until(lambda: evaluation_reads.get("s", first).state == "finished")
            progress = kept(first)[first]
            assert (progress["total"], progress["scored"], progress["mean_score"]) == (2, 2, 1.0)
            ended = await finished(client, first)
            assert ended["progress"]["scored"] == 2

            # The lists of this process read no rollout of the ended evaluation.
            reads = counted(evaluation_reads)
            for _ in range(2):
                listed = (await (await client.get(route, headers=AUTH)).json())["evaluations"]
                assert listed[0]["progress"] == ended["progress"]
            assert reads == []
            # A process that starts later has no progress in memory: the store gives the progress that was kept.
            stored = evaluation_reads.get("s", first)
            later = EvaluationReads(dispatcher.settings, dispatcher.data.queue, dispatcher.data.store)
            later_reads = counted(later)
            assert later.status_json("s", [stored])[0]["progress"] == ended["progress"]
            assert later_reads == []

            # A cancel ends the rollouts, then keeps the progress with them as cancelled.
            second = (await (await client.post(route, headers=AUTH, json=body)).json())["evaluation_id"]
            assert (await client.post(f"{route}/{second}/cancel", headers=AUTH)).status == 200
            assert kept(second)[second]["cancelled"] == 2

            # A retry or a resume gives a new end: the progress of the earlier end is not read.
            with dispatcher.lifecycle.access.locked("s") as current:
                store = current.store.evaluations
                store.keep_ended_progress(stored.evaluation_id, stored.finished_at + 1, {"total": 9})
                assert store.ended_progress([stored.evaluation_id]) == {
                    stored.evaluation_id: (stored.finished_at, progress)
                }
                store.reopen(stored.evaluation_id)
                assert store.ended_progress([stored.evaluation_id]) == {}

    asyncio.run(run())


def test_the_summary_list_reads_an_ended_evaluation_once(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    read_for_list = SQLEvaluationStore.read_for_list
    reads: list[list[str]] = []

    def counted_read(store: SQLEvaluationStore, evaluation_ids: Sequence[str]) -> tuple[StoredEvaluation, ...]:
        reads.append(list(evaluation_ids))
        return read_for_list(store, evaluation_ids)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            first = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            for _ in range(2):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, first["evaluation_id"])
            keyed = {**body, "start_id": "request-2"}
            second = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=keyed)).json()

            monkeypatch.setattr(SQLEvaluationStore, "read_for_list", counted_read)
            route = "/reef/scenarios/s/evaluations?summary=true"
            for _ in range(2):
                running, summary = (await (await client.get(route, headers=AUTH)).json())["evaluations"]
                assert running["evaluation_id"] == second["evaluation_id"] and running["policy_evaluation"] is None
                # Each summary names the start ID of its request, also the ended one that the list keeps.
                assert (running["start_id"], summary["start_id"]) == ("request-2", None)
                # The summary has the scores of the evaluation, and not its tasks or the score of each rollout.
                assert "task_names" not in summary["request"] and "task_names" in ended["request"]
                assert summary["policy_evaluation"] == {"harness": ended["policy_evaluation"]["harness"]}
                assert (summary["mean_score"], summary["progress"]) == (ended["mean_score"], ended["progress"])
                tasks = [ended["request"]["task_names"], None, None, None]
                digest = hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                assert summary["tasks_digest"] == running["tasks_digest"] == digest
            # The evaluation that runs is read for each list, and the ended one only for the first.
            assert reads == [[second["evaluation_id"], first["evaluation_id"]], [second["evaluation_id"]]]

    asyncio.run(run())


def test_ended_progress_keeps_nothing_while_a_rollout_has_not_ended(dispatcher_stack, tmp_path: Path) -> None:
    # A cancel stores the failed evaluation before it ends the rollouts; a reader in between sees a running rollout.
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            with dispatcher.lifecycle.access.locked("s") as current:
                stored = current.store.evaluations.fail(accepted["evaluation_id"], error="x", finished_at=time.time())
            assert evaluation_reads.status_json("s", [stored])[0]["progress"]["scored"] == 0
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            assert evaluation_reads.status_json("s", [stored])[0]["progress"]["scored"] == 1
            fresh = EvaluationReads(dispatcher.settings, queue, dispatcher.data.store)
            with dispatcher.lifecycle.access.locked("s") as current:
                store = current.store.evaluations
                store.reopen(stored.evaluation_id)
                later = store.fail(stored.evaluation_id, error="retry", finished_at=stored.finished_at + 1)
            assert fresh.status_json("s", [stored])[0]["progress"] is None
            assemble_evaluations(dispatcher).results.settle("s", stored.evaluation_id)
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            assert fresh.status_json("s", [later])[0]["progress"]["scored"] == 1

    asyncio.run(run())


def test_the_list_reads_an_ended_evaluation_without_rollouts_once(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The queue deletes the rollouts of an old evaluation, and an evaluation that fails at its start has none.
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            running = evaluation_reads.get("s", accepted["evaluation_id"])
            with dispatcher.lifecycle.access.locked("s") as current:
                ended = current.store.evaluations.fail(running.evaluation_id, error="x", finished_at=time.time())
            # Reproduce retention in the queue so the full read and the change feed see the same empty set.
            (item,) = queue.items(EVALUATIONS_QUEUE, scenario="s")
            queue.cancel_items(EVALUATIONS_QUEUE, [item.id], CANCELLED_ERROR)
            queue.maintenance.delete_final(finished_before=float("inf"))
            assert queue.read(EVALUATIONS_QUEUE, item.id) is None
            full = Mock(wraps=queue.items)
            changes = Mock(wraps=queue.prefix_changes)
            monkeypatch.setattr(queue, "items", full)
            monkeypatch.setattr(queue, "prefix_changes", changes)
            for _ in range(2):
                assert evaluation_reads.status_json("s", [ended])[0]["progress"] is None
            full.assert_called_once()
            changes.assert_not_called()
            # An evaluation that runs can get its rollouts later: each list reads them.
            for _ in range(2):
                assert evaluation_reads.status_json("s", [running])[0]["progress"] is None
            assert changes.call_count == 2

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.lists(st.booleans(), min_size=0, max_size=6))
@example([])
@example([False, True, False])
def test_lease_and_progress_noise_never_settles_another_rollout_or_changes_settlement_order(
    updates: list[bool],
) -> None:
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(root)
        dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        queue, results = dispatcher.coordination.work_queue, assemble_evaluations(dispatcher).results
        settled: list[str] = []
        drained = threading.Condition()
        drained_sequence = 0
        read_changes = queue.read_changes

        def observed_changes(queue_name: str, after_sequence: int, **options) -> tuple[WorkItem, ...]:
            nonlocal drained_sequence
            changes = read_changes(queue_name, after_sequence, **options)
            if queue_name == EVALUATIONS_QUEUE and not changes:
                # An empty read after this sequence shows that the results thread settled the changes before it.
                with drained:
                    drained_sequence = after_sequence
                    drained.notify_all()
            return changes

        # A worker that takes or starts the work can only show that the evaluation began.
        monkeypatch.setattr(results, "settle", lambda scenario, evaluation_id: settled.append(evaluation_id))
        monkeypatch.setattr(results, "begin", lambda scenario, evaluation_id: settled.append(f"begin {evaluation_id}"))
        monkeypatch.setattr(queue, "read_changes", observed_changes)

        expected: list[str] = []

        def check(item: WorkItem | None, transition: str | None = None) -> None:
            assert item is not None
            if transition is not None:
                expected.append(transition)
            with drained:
                assert drained.wait_for(lambda: drained_sequence >= item.changed_sequence, timeout=30), item
            assert settled == expected

        results.open()
        try:
            for name in ("e1", "e2"):
                item_id = f"evaluation_rollout:{name}:00000:00000"
                check(
                    queue.append(
                        NewWork(EVALUATIONS_QUEUE, item_id, "s", EVALUATION_ROLLOUT_KIND, {"evaluation_id": name})
                    ),
                    name,
                )
                check(queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]), f"begin {name}")
                check(queue.extend_lease(EVALUATIONS_QUEUE, item_id, "w"))
                check(queue.append_progress(EVALUATIONS_QUEUE, item_id, "w", {"step": 1}, number=0))
                check(queue.start(EVALUATIONS_QUEUE, item_id, "w"), f"begin {name}")
                step = 1
                for renew in updates:
                    if renew:
                        check(queue.extend_lease(EVALUATIONS_QUEUE, item_id, "w"))
                    else:
                        check(queue.append_progress(EVALUATIONS_QUEUE, item_id, "w", {"step": step + 1}, number=step))
                        step += 1
            for name in ("e2", "e1"):
                item_id = f"evaluation_rollout:{name}:00000:00000"
                check(queue.finish(EVALUATIONS_QUEUE, item_id, "w", {"score": RolloutScore(1.0).to_json()}), name)
        finally:
            results.close()
            dispatcher.close()
