"""Artifact evaluations on a revision of a task collection."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
)
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.data.items import NewItem
from reef.storage.data.task_collections import TaskCollectionStore
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    RolloutMeanActivation,
    created,
    finished,
)
from tests.support.harbor_tasks import task_for
from tests.support.polling import async_wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


@pytest.mark.integration
def test_collection_revision_binds_full_expansion_before_sampling_and_replays_accepted_groups(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    start = "/reef/scenarios/s/evaluations"
    collections = "/reef/namespaces/s/collections"
    root = f"{collections}/suite"
    child = f"{collections}/child"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort", "sum")

            async def put(path, body):
                response = await client.put(path, headers=AUTH, json=body)
                assert response.status == 200, await response.text()

            async def read():
                response = await client.get(root + "?revision=true", headers=AUTH)
                assert response.status == 200, await response.text()
                return await response.json()

            async def patch(item_id, names):
                body = {"ids": [item_id], "patch": {"benchmarks": names}}
                response = await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=body)
                assert response.status == 200, await response.text()

            await patch("add", ["full", "lite"])
            await patch("sort", ["full"])
            await put(child, {"benchmarks": ["full"]})
            suite = {"benchmarks": ["lite", "empty"], "collections": ["child"]}
            await put(root, suite)
            original = await read()
            revision = original.pop("collection_revision")
            assert original == await (await client.get(root, headers=AUTH)).json()
            assert original["task_count"] == 2
            assert original["benchmark_task_counts"] == [
                {"benchmark": name, "task_count": count} for name, count in (("lite", 1), ("empty", 0), ("full", 2))
            ]
            body = {
                "start_id": "once",
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "collection": "suite",
                "expected_collection_revision": revision,
                "num_samples": 1,
            }
            for invalid in (None, 0, "", "ab", "A" * 64):
                bad = {**body, "expected_collection_revision": invalid}
                assert (await client.post(start, headers=AUTH, json=bad)).status == 400
            assert (await client.post(start, headers=AUTH, json={**body, "collection": None})).status == 400

            async def conflict():
                response = await client.post(start, headers=AUTH, json=body)
                assert response.status == 409, await response.text()
                assert (await response.json())["error"]["code"] == "evaluation_collection_changed"
                assert not queue.items(EVALUATIONS_QUEUE, scenario="s")

            # Change only the order, the averaging policy, then a nested reference.
            await put(root, {**suite, "benchmarks": ["empty", "lite"]})
            await conflict()
            await put(root, {**suite, "average": "benchmark"})
            await conflict()
            await put(root, suite)
            await put(child, {"benchmarks": ["other"]})
            await conflict()
            await put(child, {"benchmarks": ["full"]})
            # Addition, same-size swap, removal. Counts alone cannot detect the swap.
            await patch("sum", ["full"])
            await conflict()
            await patch("sort", [])
            assert (await read())["task_count"] == 2
            await conflict()
            await patch("sum", [])
            await conflict()
            await patch("sort", ["full"])
            assert (await client.delete(root, headers=AUTH)).status == 200
            await conflict()
            await put(root, suite)
            assert (await read())["collection_revision"] == revision

            accepted = await client.post(start, headers=AUTH, json=body)
            assert accepted.status == 202, await accepted.text()
            first = await accepted.json()
            [sampled] = first["request"]["task_names"]
            assert sampled in ("add", "sort")
            groups = first["request"]["collection"]["benchmarks"]
            assert groups == [
                {"benchmark": key, "task_names": [sampled]}
                for key in (["lite", "full"] if sampled == "add" else ["full"])
            ]
            # A reply lost after acceptance may be replayed even if the nested collection no longer matches.
            await put(child, {"benchmarks": ["changed"]})
            changed = (await read())["collection_revision"]

            def unexpected_read(*args):
                pytest.fail("a keyed replay inspected the current collection")

            monkeypatch.setattr(dispatcher.data.store.task_collections, "read_expanded", unexpected_read)
            replay = await client.post(start, headers=AUTH, json=body)
            assert replay.status == 202, await replay.text()
            second = await replay.json()
            assert second["evaluation_id"] == first["evaluation_id"]
            assert second["request"] == first["request"]
            different = {**body, "expected_collection_revision": changed}
            assert (await client.post(start, headers=AUTH, json=different)).status == 409
            assert len(queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1

    asyncio.run(run())


@pytest.mark.integration
def test_collection_revision_rejects_absent_holds_before_sampling_but_keeps_intentional_subsets(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            store = dispatcher.data.store
            store.update("s", ["add"], {"benchmarks": ["a"]})
            directory = write_harbor_task(task_for("sort", "record-2", 9000), tmp_path / "other")
            store.create("s", [NewItem("sort", directory, {"kind": "task", "benchmarks": ["b"]})])
            collection = "/reef/namespaces/s/collections/coding"
            start = "/reef/scenarios/s/evaluations"

            async def prepare(*benchmarks):
                saved = await client.put(collection, headers=AUTH, json={"benchmarks": list(benchmarks)})
                assert saved.status == 200, await saved.text()
                response = await client.get(collection + "?revision=true", headers=AUTH)
                return (await response.json())["collection_revision"]

            before = await prepare("a")
            after = await prepare("a", "b")
            body = {
                "artifact_id": artifact_id,
                "collection": "coding",
                "harness": {"name": "terminus-2"},
                "num_samples": 1,
            }
            for revision, code in (
                (before, "evaluation_collection_changed"),
                (after, "evaluation_collection_not_held"),
            ):
                bound = {**body, "expected_collection_revision": revision}
                response = await client.post(start, headers=AUTH, json=bound)
                assert response.status == 409, await response.text()
                assert (await response.json())["error"]["code"] == code
                assert not queue.items(EVALUATIONS_QUEUE, scenario="s")
            # A store plugin without snapshot support still handles requests without a revision.
            monkeypatch.setattr(type(store.task_collections), "read_expanded", TaskCollectionStore.read_expanded)
            unsupported = await client.get(collection + "?revision=true", headers=AUTH)
            assert unsupported.status == 501, await unsupported.text()
            assert (await unsupported.json())["error"]["code"] == "not_implemented"
            bound = {**body, "expected_collection_revision": after}
            unsupported = await client.post(start, headers=AUTH, json=bound)
            assert unsupported.status == 501, await unsupported.text()
            subset = await client.post(start, headers=AUTH, json=body)
            assert subset.status == 202, await subset.text()
            assert (await subset.json())["request"]["task_names"] == ["add"]

    asyncio.run(run())


def test_an_evaluation_on_a_collection_runs_its_eval_tasks_and_scores_each_benchmark(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort", "sum")
            for item_id, benchmarks in (("add", ["lite", "full"]), ("sort", ["full"])):
                patch = {"ids": [item_id], "patch": {"benchmarks": benchmarks}}
                assert (await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)).status == 200
            # The benchmark "other" has no task in the eval split, so the evaluation leaves it out.
            collection = {"benchmarks": ["lite", "full", "other"], "average": "benchmark"}
            stored = "/reef/namespaces/s/collections/coding"
            assert (await client.put(stored, headers=AUTH, json=collection)).status == 200
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "collection": "coding",
                "rollouts_per_task": 2,
            }
            for refused in ({**body, "task_names": ["add"]}, {**body, "collection": "missing"}):
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=refused)
                assert response.status == 400, await response.text()
            for absent in ({"task_names": ["missing"]}, {"collection": "missing"}, {"benchmark": "missing"}):
                bound = {"artifact_id": artifact_id, "harness": body["harness"], "expected_inputs_digest": "0" * 64}
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json={**bound, **absent})
                assert response.status == 409, await response.text()
                assert (await response.json())["error"]["code"] == "evaluation_inputs_changed"
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            assert accepted["request"]["task_names"] == ["add", "sort"]
            assert accepted["request"]["collection"] == {
                "name": "coding",
                "average": "benchmark",
                "benchmarks": [
                    {"benchmark": "lite", "task_names": ["add"]},
                    {"benchmark": "full", "task_names": ["add", "sort"]},
                ],
            }
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            # The first repeat of "add" has ended. The other repeats have not ended.
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            running = (await (await client.get(route, headers=AUTH)).json())["progress"]
            ended = {"ended": 1, "scored": 1, "failed": 0, "cancelled": 0, "running": 0, "mean_score": 1.0}
            ended |= {"failed_by_cause": {}, "ended_scored_share": 1.0}
            # The result has no trial-end keys, as one that an older Reef stored: no trial end is known.
            ended |= {"trial_end_known": 0, "timed_out": 0, "truncated": 0}
            assert running["benchmarks"] == [
                {"benchmark": "lite", "total": 2, "scored_share": 0.5, **ended},
                {"benchmark": "full", "total": 4, "scored_share": 0.25, **ended},
            ]
            for _ in range(3):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(0.0).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert [entry["mean_score"] for entry in answer["progress"]["benchmarks"]] == [0.5, 0.25]
            assert answer["benchmark_scores"] == [
                {"benchmark": "lite", "task_count": 1, "mean_score": 0.5},
                {"benchmark": "full", "task_count": 2, "mean_score": 0.25},
            ]
            assert answer["mean_score"] == 0.375

            response = await client.get(f"{route}/rollouts?limit=1&benchmark=lite&calls=false", headers=AUTH)
            assert response.status == 200
            page = await response.json()
            assert page["total"] == 2
            [rollout] = page["rollouts"]
            assert (rollout["task"], rollout["repeat"], rollout["score"]) == ("add", 0, 1.0)
            assert page["task_means"] == {"0": 0.5}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("average", "scores", "threshold", "rule_type", "expected_score", "activates"),
    [
        ("benchmark", (0.0, 1.0, 1.0), 0.6, EvaluatedActivation, 0.5, False),
        ("benchmark", (1.0, 0.0, 0.0), 0.4, EvaluatedActivation, 0.5, True),
        ("task", (0.0, 1.0, 1.0), 0.6, EvaluatedActivation, 2 / 3, True),
        # Every rollout of the benchmark lite fails, so the benchmark average has no mean.
        ("benchmark", (None, 1.0, 1.0), 0.6, EvaluatedActivation, None, False),
        ("benchmark", (0.0, 1.0, 1.0), 0.6, RolloutMeanActivation, 0.5, True),
    ],
)
def test_collection_average_controls_progress_and_activation(
    dispatcher_stack,
    tmp_path: Path,
    average: str,
    scores: tuple[float | None, ...],
    threshold: float,
    rule_type: type[EvaluatedActivation],
    expected_score: float | None,
    activates: bool,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        activated: list[str] = []
        evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort", "sum", "wait")
            for task, benchmark in (("add", "lite"), ("sort", "full"), ("sum", "full"), ("wait", "lite")):
                patch = {"ids": [task], "patch": {"benchmarks": [benchmark]}}
                assert (await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)).status == 200
            collection = {"benchmarks": ["lite", "full"], "average": average}
            route = "/reef/namespaces/s/collections/coding"
            assert (await client.put(route, headers=AUTH, json=collection)).status == 200
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(rule_type(threshold))
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "collection": "coding"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            for task, score in zip(("add", "sort", "sum"), scores, strict=True):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                assert item.payload["task_name"] == task
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(score).to_json()})
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            running = await (await client.get(route, headers=AUTH)).json()
            assert running["state"] in ("queued", "running")
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(None).to_json()})
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished"
            if activates:
                await async_wait_until(lambda: bool(activated), message="the collection never requested activation")
            else:
                with dispatcher.lifecycle.access.locked("s") as current:
                    assert not current.store.evaluations.pending_activations()
            assert (running["progress"]["mean_score"], answer["progress"]["mean_score"], activated) == (
                expected_score,
                expected_score,
                [artifact_id] if activates else [],
            )
            assert answer["mean_score"] == expected_score

            if average == "benchmark" and scores == (None, 1.0, 1.0):
                # Earlier versions kept the mean of the scored benchmarks after the evaluation ended, and no
                # trial-end counts.
                trial_ends = ("trial_end_known", "timed_out", "truncated")
                newer = (*trial_ends, "failed_by_cause", "scored_share")
                with dispatcher.lifecycle.access.locked("s") as current:
                    store = current.store.evaluations
                    stored = store.read(evaluation_id)
                    kept = store.ended_progress([evaluation_id])[evaluation_id][1]
                    older = {key: value for key, value in kept.items() if key not in newer}
                    older["benchmarks"] = [
                        {key: value for key, value in row.items() if key not in newer} for row in kept["benchmarks"]
                    ]
                    store.keep_ended_progress(evaluation_id, stored.finished_at, {**older, "mean_score": 1.0})
                later = EvaluationReads(dispatcher.settings, dispatcher.data.queue, dispatcher.data.store)
                progress = later.status_json("s", [stored], score_levels=True)[0]["progress"]
                assert progress["mean_score"] is None
                for counts in (progress, *progress["benchmarks"]):
                    assert [counts[key] for key in trial_ends] == [0, 0, 0]
                    # Older progress did not count causes, so their counts are unknown.
                    assert counts["failed_by_cause"] is None
                    assert counts["scored_share"] == counts["scored"] / counts["total"]
                assert later.summaries_json("s")[0]["progress"]["mean_score"] is None

    asyncio.run(run())
