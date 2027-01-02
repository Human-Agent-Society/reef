"""Artifact evaluation agents, sandboxes, cancels, calls and activation rule tests."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.activation.automatic import NewArtifact
from reef.control.evaluations.admission.tasks import inputs_digest
from reef.control.evaluations.progress import CANCELLED_ERROR
from reef.control.evaluations.reads.calls import CALLS_SETTLE_SECONDS
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import RequestStatusError
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    rollout_of,
)
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.execution.workers import ItemFailedError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.automatic import PENDING_EVALUATIONS
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import EvaluationStateConflictError
from tests.support.artifact_evaluations import AUTH, TOKEN, ArtifactRuntime, created, taken
from tests.support.harbor_tasks import task_for
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


# Fixes: ac65a7687, bbc001ffe
@settings(max_examples=4, deadline=None)
@given(st.booleans(), st.booleans(), st.text("bcdefghijklmnopqrstuvwxyz", min_size=2, max_size=9))
@example(False, True, "sort")
@example(True, True, "sort")
def test_an_evaluation_with_a_harbor_agent_starts_without_reading_a_task_file(pinned, log_probs, selected) -> None:
    with (
        TemporaryDirectory() as directory,
        ExitStack() as dispatcher_stack,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        tmp_path = Path(directory)
        dispatcher = dispatcher_stack.enter_context(
            dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        )

        def refuse(*args, **kwargs) -> Path:
            raise AssertionError("the start read the task files")

        async def run() -> None:
            # No worker runs, so only the start can read a task file.
            evaluations = assemble_evaluations(dispatcher, pin_task_files=pinned)
            server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
            async with TestClient(server) as client:
                artifact_id = await created(client, tmp_path, "add", selected)
                store = dispatcher.data.require_store()
                digest = store.read("s", selected).digest
                for lookup in ("task_path", "task_path_for_digest", "stored_task_path_for_digest"):
                    monkeypatch.setattr(store, lookup, refuse)
                body = {
                    "artifact_id": artifact_id,
                    "harness": {"name": "terminus-2"},
                    "task_names": [selected],
                    "log_probs": log_probs,
                }
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
                assert response.status == 202, await response.text()
                request = (await response.json())["request"]
                assert (request["task_names"], request["log_probs"]) == ([selected], log_probs)
                [rollout] = dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
                assert rollout_of(rollout).task_name == selected
                assert rollout_of(rollout).log_probs is log_probs
                assert rollout_of(rollout).task_digest == (digest if pinned else None)
                assert "task_path" not in rollout.payload

        asyncio.run(run())


def test_an_evaluation_without_a_sandbox_runs_in_the_deployments_task_sandbox(
    dispatcher_stack, tmp_path: Path
) -> None:
    """A request that names no sandbox takes ``sandbox.tasks.provider``; a request that names one keeps it, and a
    request that names the old key ``environment`` is refused."""
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher, task_sandbox_provider="modal")
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "task_names": ["sort"]}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            assert (await response.json())["request"]["sandbox"] == "modal"
            named = {**body, "sandbox": "docker"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=named)
            assert response.status == 202, await response.text()
            assert (await response.json())["request"]["sandbox"] == "docker"
            # A client's request that names the old key is refused.
            old = {**body, "environment": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=old)
            assert response.status == 400 and "names its sandbox provider in sandbox" in await response.text()

    asyncio.run(run())


@pytest.mark.parametrize("start_id", [None, "start-1"])
@pytest.mark.parametrize("value", [True, False])
def test_an_evaluation_request_refuses_supersede_older_and_the_automatic_settings_keep_it(
    dispatcher_stack, tmp_path: Path, start_id: str | None, value: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            settings = {"harness": {"name": "terminus-2"}, "task_names": ["sort"]}
            body = {"artifact_id": artifact_id, **settings, **({} if start_id is None else {"start_id": start_id})}
            url = "/reef/scenarios/s/evaluations"
            refused = await client.post(url, headers=AUTH, json={**body, "supersede_older": value})
            text = await refused.text()
            assert refused.status == 400 and "takes no supersede_older" in text and "artifact_evaluation" in text
            # The refused request started nothing, and its start ID stays free.
            assert (await (await client.get(url, headers=AUTH)).json())["evaluations"] == []
            assert not dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
            accepted = await client.post(url, headers=AUTH, json=body)
            assert accepted.status == 202, await accepted.text()

            automatic = {"artifact_evaluation": {**settings, "supersede_older": value}}
            updated = await client.post("/reef/scenarios/s/update", headers=AUTH, json=automatic)
            assert updated.status == 200, await updated.text()
            stored = dispatcher.lifecycle.access.registry.storage.read_settings("s").artifact_evaluation
            assert stored is not None and stored.get("supersede_older", False) is value

    asyncio.run(run())


def test_a_cancelled_evaluation_fails_with_its_rollouts_and_starts_no_waiting_rollout(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        # No worker runs: the test takes the one rollout in the queue, and three rollouts wait.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            taken = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.start(EVALUATIONS_QUEUE, taken.id, "w")

            answer = await (await client.post(f"{route}/cancel", headers=AUTH)).json()
            assert (answer["state"], answer["error"]) == ("failed", CANCELLED_ERROR)
            assert [(item.state, item.error) for item in queue.items(EVALUATIONS_QUEUE, scenario="s")] == [
                ("failed", CANCELLED_ERROR)
            ]
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [row["state"] for row in listed] == ["failed", "waiting", "waiting", "waiting"]
            # The cancel ended the failed rollout, and its work did not fail: it has no cause, as in the progress.
            assert [row["cause"] for row in listed] == [None] * 4
            assert [row["outcome"] for row in listed] == ["cancelled", None, None, None]
            # A second cancel changes nothing; an unknown evaluation is 404.
            again = await (await client.post(f"{route}/cancel", headers=AUTH)).json()
            assert again == answer
            unknown = await client.post("/reef/scenarios/s/evaluations/unknown/cancel", headers=AUTH)
            assert unknown.status == 404

    asyncio.run(run())


def test_the_calls_of_an_ended_rollout_are_complete_when_the_store_keeps_its_counted_calls(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"

            def keep_call(index: int) -> None:
                summary = EvaluationCallSummary(0, 0, 1, index, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0)
                call = EvaluationCall(summary, {"messages": []}, {"choices": []})
                dispatcher.lifecycle.candidates.add_evaluation_call("s", evaluation_id, artifact_id, call)

            async def count() -> int:
                rows = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
                return rows[0]["calls"]["count"]

            item = await taken(queue)
            # The worker counted two agent calls and ended the attempt; the store keeps one of them so far.
            queue.write_metadata(EVALUATIONS_QUEUE, item.id, AGENT_CALLS_METADATA, {"1": 2})
            keep_call(0)
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            ended = queue.read(EVALUATIONS_QUEUE, item.id)
            assert await count() == 1
            assert not evaluation_reads.rollout_calls_kept("s", evaluation_id, ended, ended.ended_at)
            assert evaluation_reads.rollout_calls_kept(
                "s", evaluation_id, ended, ended.ended_at + CALLS_SETTLE_SECONDS
            )
            keep_call(1)
            assert await count() == 2, "the totals that missed a call are read again"
            assert evaluation_reads.rollout_calls_kept("s", evaluation_id, ended, ended.ended_at)
            # An older Reef kept the calls without their totals: the read adds up the calls and repairs the totals.
            data = dispatcher.data.store
            owner = dispatcher.settings.scenario_owner("s")
            data.call_totals.write(owner, "s", evaluation_id, (0, 0), {})
            assert await count() == 2
            assert data.call_totals.read(owner, "s", evaluation_id, None)[(0, 0)][(1, "agent")].count == 2

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("changed", [None, "add", "sort", "collection"])
@pytest.mark.parametrize("durable", [True, False])
def test_automatic_policies_check_all_inputs_before_sampling_and_keep_the_first_start(
    dispatcher_stack, tmp_path, changed, durable
):
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    service = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=service))) as client:
            artifact = await created(client, tmp_path, "add", "sort")
            data = dispatcher.data.store
            files = {name: data.read("s", name).digest for name in ("add", "sort")}
            policy = {"harness": {"name": "terminus-2"}, "num_samples": 1}
            if changed == "collection":
                data.update("s", ["add", "sort"], {"benchmarks": ["full"]})
                path = "/reef/namespaces/s/collections/suite"
                assert (await client.put(path, headers=AUTH, json={"benchmarks": ["full"]})).status == 200
                saved = await client.get(path + "?revision=true", headers=AUTH)
                policy.update(
                    collection="suite", expected_collection_revision=(await saved.json())["collection_revision"]
                )
                condition = "expected_collection_revision"
            else:
                condition = "expected_inputs_digest"
                policy[condition] = inputs_digest(files, None)
            route = "/reef/scenarios/s/update"
            posted = await client.post(route, headers=AUTH, json={"artifact_evaluation": policy})
            assert posted.status == 200, await posted.text()
            assert (await posted.json())["artifact_evaluation"][condition] == policy[condition]
            for invalid, status in [(None, 400), ("0" * 64, 409), ("A" * 64, 400), (True, 400)]:
                response = await client.post(
                    route, headers=AUTH, json={"artifact_evaluation": {**policy, condition: invalid}}
                )
                assert response.status == status, await response.text()
            with dispatcher.lifecycle.access.locked("s") as scenario:
                snapshot = next(
                    row["snapshot"]
                    for row in scenario.artifact_catalog.artifact_rows()
                    if row["artifact_id"] == artifact
                )
                new = NewArtifact("s", artifact, None, snapshot.revision)
                if durable:
                    commit = CommitRecord(
                        scenario="s",
                        commit_number=scenario.commit_number + 1,
                        snapshot=snapshot,
                        selection=ArtifactSelection({"weights": artifact}),
                        checkpoint=True,
                        algorithm_state={},
                        high_water_sequence=0,
                        high_water_offset=0,
                    )
                    scenario.store.append_commit(expected_commit_number=scenario.commit_number, commit=commit)
                    scenario.commits.advance_to(commit)
                    [new] = NewArtifact.published(commit)
                    journal = scenario.store.states.open(PENDING_EVALUATIONS)
                    document = journal.state_document(new.key)
                    assert document is not None
                    service.configure("s", {"artifact_evaluation": None})
                store = scenario.store.evaluations
            reader = assemble_evaluations(dispatcher)
            if changed is not None:
                if changed == "collection":
                    data.update("s", ["sort"], {"benchmarks": []})
                else:
                    replacement = write_harbor_task(task_for(changed, "record-2", 9000), tmp_path / "changed")
                    assert data.replace_task("s", changed, replacement).digest != files[changed]
                if durable:
                    reader.automatic.deliver(new)
                    assert journal.state_document(new.key) is None
                else:
                    with pytest.raises(RequestStatusError, match=condition):
                        reader.automatic.deliver(new)
                assert not store.active() and not queue.items(EVALUATIONS_QUEUE, scenario="s")
                return
            reader.automatic.deliver(new)
            [summary] = store.active()
            accepted = store.read(summary.evaluation_id)
            [name] = accepted.request.task_names
            assert accepted.request.task_digests == (files[name],)
            if durable:
                journal.write_state_document(key=new.key, document=document)
                assert data.delete("s", name)
                reader.automatic.deliver(new)
                assert journal.state_document(new.key) is None
                assert [row.evaluation_id for row in store.active()] == [accepted.evaluation_id]

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("operation", ["resume", "retry"])
def test_strict_control_rejects_legacy_work_before_it_changes_the_queue(dispatcher_stack, tmp_path, operation):
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    service = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=service))) as client:
            artifact = await created(client, tmp_path, "add")
            settings = {"harness": {"name": "terminus-2"}}
            service.configure("s", {"artifact_evaluation": settings})
            request = {**settings, "artifact_id": artifact}
            legacy = service.start("s", request)
            item = await taken(queue)
            if operation == "retry":
                queue.fail(EVALUATIONS_QUEUE, item.id, "w", "failed", retryable=False)
            else:
                service.cancel("s", legacy.evaluation_id)
            strict = assemble_evaluations(dispatcher, require_pinned_inputs=True)
            old = queue.read(EVALUATIONS_QUEUE, item.id)
            with pytest.raises(EvaluationStateConflictError, match="new evaluation"):
                strict.run_again("s", legacy.evaluation_id, operation)
            assert queue.read(EVALUATIONS_QUEUE, item.id) == old
            with pytest.raises(RequestStatusError, match="expected_inputs_digest"):
                strict.configure("s", {"artifact_evaluation": settings})
            with dispatcher.lifecycle.access.locked("s") as current:
                revision = next(
                    row["snapshot"].revision
                    for row in current.artifact_catalog.artifact_rows()
                    if row["artifact_id"] == artifact
                )
            with pytest.raises(RequestStatusError, match="expected_inputs_digest"):
                strict.automatic.evaluate_new(NewArtifact("s", artifact, None, revision))
            assert strict.configure("s", {"artifact_evaluation": None}) == {"artifact_evaluation": None}
            fresh = strict.start("s", request)
            assert fresh.request.task_digests == (dispatcher.data.store.read("s", "add").digest,)

    asyncio.run(run())


@pytest.mark.property
@given(versions=st.lists(st.binary(min_size=32, max_size=32).map(bytes.hex), min_size=2, max_size=5, unique=True))
def test_strict_template_and_trial_reads_keep_each_pin_across_missing_and_repeated_versions(versions):
    seen = []

    def lookup(scenario, name, version, *, stored=False):
        seen.append((scenario, name, version, stored))
        return Path("stored" if stored else "trial") / version

    candidates = SimpleNamespace(candidate_task_for_digest=lookup)
    worker = LocalCandidateEndpoints(candidates, require_pinned_inputs=True)
    expected = []
    for digest in (None, *versions, None, versions[0]):
        rollout = SimpleNamespace(scenario="s", task_name="task", task_digest=digest)
        for stored, read, folder in (
            (True, worker.stored_task_version, "stored"),
            (False, worker.task_version, "trial"),
        ):
            if digest is None:
                with pytest.raises(ItemFailedError, match="new evaluation"):
                    read(rollout)
            else:
                assert read(rollout) == (Path(folder) / digest, digest)
                expected.append(("s", "task", digest, stored))
            assert seen == expected
