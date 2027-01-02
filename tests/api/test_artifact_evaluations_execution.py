"""Artifact evaluation execution, harbor, payload, and activation rule tests."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tarfile
import threading
import time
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
from reef.control.evaluations.progress import CANCELLED_ERROR, ROLLOUTS_LOST_ERROR
from reef.control.evaluations.reads.calls import CALLS_SETTLE_SECONDS
from reef.control.evaluations.reruns.retries import RetrySelectionConflictError
from reef.control.workers import work_retention
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import RequestStatusError
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_WAIT_METADATA,
    TASK_TEMPLATE_KIND,
    item_position,
    rollout_item_id,
    rollout_of,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.workers import ItemFailedError
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.data.local_tasks import files_digest
from reef.storage.scenario.automatic import PENDING_EVALUATIONS
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import EvaluationStateConflictError
from tests.support.artifact_evaluations import AUTH, TOKEN, ArtifactRuntime, created, finished, taken
from tests.support.harbor_tasks import task_for
from tests.support.polling import WAIT_SECONDS
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for, install_policy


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


# Fixes: 1ab148380
@settings(max_examples=3, deadline=None)
@given(st.booleans(), st.text("abcdef", min_size=1, max_size=8))
@example(False, "add")
@example(True, "add")
def test_a_task_lookup_reads_the_task_directory_outside_the_scenario_lock(stored, task_name) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        # A Cell reads its Compose tasks through a view whose path waits until the task's images are built
        # (reef_cell.execution.compose_images). The wait must not hold the scenario's lock, and a template build, which
        # makes those images, must not wait for the view.
        dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        store = dispatcher.data.store.task_files
        stored_path = store.path
        lock_states: list[bool] = []

        def view_path(scenario: str, digest: str) -> Path:
            def take_lock() -> None:
                with dispatcher.lifecycle.access.registry.lock_for("s", blocking=False) as acquired:
                    lock_states.append(acquired)

            other = threading.Thread(target=take_lock)
            other.start()
            other.join()
            return stored_path(scenario, digest)

        async def run() -> None:
            async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
                await created(client, tmp_path, task_name)

        try:
            asyncio.run(run())
            # Stop background workers so none of them holds the scenario lock when view_path probes it.
            dispatcher.workers.stop()
            monkeypatch.setattr(store, "path", stored_path if stored else view_path)
            monkeypatch.setattr(store, "stored_path", view_path if stored else stored_path)
            item = dispatcher.data.store.read("s", task_name)
            assert item is not None

            candidates = dispatcher.lifecycle.candidates
            path, digest = candidates.candidate_task_version("s", task_name, stored=stored)
            assert (lock_states, digest, files_digest(path)) == ([True], item.digest, item.digest)
            assert candidates.candidate_task_for_digest("s", task_name, item.digest, stored=stored) == path
            assert candidates.candidate_task_version("s", task_name, stored=not stored) == (path, item.digest)
            assert candidates.candidate_task_for_digest("s", task_name, item.digest, stored=not stored) == path
            assert lock_states == [True, True]
            with pytest.raises(ReefError, match="uses no task 'missing'"):
                dispatcher.lifecycle.candidates.candidate_task_version("s", "missing")
        finally:
            dispatcher.close()


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("archived", [False, True])
def test_a_retry_keeps_access_to_an_archived_eval_task(dispatcher_stack, tmp_path: Path, pinned, archived) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    install_policy(dispatcher)
    store = dispatcher.data.require_store()
    queue = dispatcher.coordination.work_queue
    endpoints = LocalCandidateEndpoints(dispatcher.lifecycle.candidates)

    async def run() -> None:
        service = assemble_evaluations(dispatcher, pin_task_files=pinned)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=service))) as client:
            artifact = await created(client, tmp_path, "add", owner="team")
            body = {"artifact_id": artifact, "harness": {"name": "terminus-2"}, "task_names": ["add"]}
            base = "/reef/scenarios/s/evaluations"
            accepted = await client.post(base, headers=AUTH, json=body)
            assert accepted.status == 202, await accepted.text()
            route = f"{base}/{(await accepted.json())['evaluation_id']}"
            first = await taken(queue)
            original = endpoints.task_version(rollout_of(first))
            assert (rollout_of(first).task_digest is not None) is pinned
            queue.fail(EVALUATIONS_QUEUE, first.id, "w", "test failure", retryable=False)
            if archived:
                removed = await client.delete("/reef/namespaces/team/data/add", headers=AUTH)
                assert removed.status == 200, await removed.text()
                refused = await client.post(base, headers=AUTH, json=body)
                assert refused.status == 400, await refused.text()

            retry = await client.post(f"{route}/retry", headers=AUTH)
            assert retry.status == 202, await retry.text()
            second = await taken(queue)
            assert second.id == first.id and second.attempt_count == 2
            assert endpoints.task_version(rollout_of(second)) == original
            assert endpoints.stored_task_version(rollout_of(second)) == original
            if archived:
                assert store.read("team", "add") is None
                assert not store.uses.splits("team", "s", ["add"])

    asyncio.run(run())


def test_archived_task_access_requires_managed_retention_and_the_original_eval_split(dispatcher_stack, tmp_path):
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    store = dispatcher.data.require_store()
    candidates = dispatcher.lifecycle.candidates

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await created(client, tmp_path, "add", "sort", "other", owner="team")
            store.update("team", ["sort"], {"scenarios": {"s": "train"}})
            store.update("team", ["other"], {"scenarios": {"s": None, "peer": "eval"}})
            original = candidates.candidate_task_version("s", "add")
            store.delete_many("team", ["add", "sort", "other"])
            with pytest.raises(ReefError, match="uses no task"):
                candidates.candidate_task_version("s", "add")
            install_policy(dispatcher)
            assert candidates.candidate_task_version("s", "add") == original
            assert store.deleted_items.purge("team", "add")
            for name in ("add", "sort", "other"):
                with pytest.raises(ReefError, match="uses no task"):
                    candidates.candidate_task_version("s", name)

    asyncio.run(run())


@pytest.mark.parametrize(("pin_task_files", "precondition"), [(False, False), (True, False), (False, True)])
def test_a_retry_after_a_task_replace_uses_the_configured_task_version(
    dispatcher_stack, tmp_path: Path, pin_task_files: bool, precondition: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    endpoints = LocalCandidateEndpoints(dispatcher.lifecycle.candidates)

    async def run() -> None:
        server = TestServer(
            create_app(
                dispatcher, tokens=TOKEN, evaluations=assemble_evaluations(dispatcher, pin_task_files=pin_task_files)
            )
        )
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            start = "/reef/scenarios/s/evaluations"
            if precondition:
                item = dispatcher.data.store.read("s", "add")
                manifest = json.dumps([[["add", item.digest]], None], separators=(",", ":"))
                expected = hashlib.sha256(manifest.encode()).hexdigest()
                body.update(start_id="once", expected_inputs_digest=expected)
                for invalid in (None, 42, "A" * 64, "", "deadbeef"):
                    bad = await client.post(start, headers=AUTH, json={**body, "expected_inputs_digest": invalid})
                    assert bad.status == 400
                stale = await client.post(start, headers=AUTH, json={**body, "expected_inputs_digest": "0" * 64})
                assert stale.status == 409, await stale.text()
                assert not queue.items(EVALUATIONS_QUEUE, scenario="s")
            accepted = await (await client.post(start, headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            first, first_digest = endpoints.task_version(rollout_of(item))
            queue.fail(
                EVALUATIONS_QUEUE, item.id, "w", "the task's compose file reads an unset variable", retryable=False
            )

            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
                tar.add(write_harbor_task(task_for("add", "record-2", 9000), tmp_path / "fixed"), arcname="add")
            gzip = {**AUTH, "Content-Type": "application/gzip"}
            put = await client.put("/reef/namespaces/s/data/tasks/add", headers=gzip, data=buffer.getvalue())
            assert put.status == 200, await put.text()
            if precondition:
                replay = await client.post(start, headers=AUTH, json=body)
                assert replay.status == 202 and (await replay.json())["evaluation_id"] == accepted["evaluation_id"]
                body.pop("start_id")
                stale = await client.post(start, headers=AUTH, json=body)
                assert stale.status == 409
                body.pop("expected_inputs_digest")
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202

            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            second, second_digest = endpoints.task_version(rollout_of(item))
            assert item.attempt_count == 2 and first.is_dir()
            assert (second == first) is (pin_task_files or precondition)
            assert (second_digest == first_digest) is (pin_task_files or precondition)
            # The detail read gives the pinned digests; the list leaves them out.
            saved = (await (await client.get(route, headers=AUTH)).json())["request"]
            if pin_task_files or precondition:
                assert saved["task_digests"] == [first_digest]
            else:
                assert "task_digests" not in saved
            listed = (await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json())["evaluations"]
            summaries = await client.get("/reef/scenarios/s/evaluations?summary=true", headers=AUTH)
            listed += (await summaries.json())["evaluations"]
            assert listed and all("task_digests" not in view["request"] for view in listed)

            new = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert new.status == 202, await new.text()
            next_item = queue.take(EVALUATIONS_QUEUE, "new", [EVALUATION_ROLLOUT_KIND])
            assert next_item is not None
            latest, latest_digest = endpoints.task_version(rollout_of(next_item))
            assert latest != first
            assert latest_digest == files_digest(latest) == dispatcher.data.store.read("s", "add").digest

    asyncio.run(run())


@pytest.mark.integration
def test_a_deferred_evaluation_task_uses_the_files_from_its_keyed_start(dispatcher_stack, tmp_path: Path) -> None:
    # On e2b, both the template build and the deferred rollout read the task: the check covers docker's rollout too.
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    endpoints = LocalCandidateEndpoints(dispatcher.lifecycle.candidates)
    service = assemble_evaluations(dispatcher, pin_task_files=True)
    route = "/reef/scenarios/s/evaluations"

    async def take(kind: str, task_name: str) -> WorkItem:
        item = await taken(queue, kind=kind)
        assert item.payload["task_name"] == task_name
        return item

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=service))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            original = dispatcher.data.store.read("s", "sort")
            assert original is not None
            original_path = dispatcher.data.store.task_path(original)
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "max_concurrent_rollouts": 1,
                "start_id": "stable-tasks",
            }
            accepted = await client.post(route, headers=AUTH, json=body)
            assert accepted.status == 202, await accepted.text()
            evaluation = await accepted.json()
            assert "task_digests" not in evaluation["request"]
            detail = await client.get(f"{route}/{evaluation['evaluation_id']}", headers=AUTH)
            assert detail.status == 200
            # The detail read gives the pinned digests; the start answer and the list leave them out.
            pinned = [dispatcher.data.store.read("s", "add").digest, original.digest]
            assert (await detail.json())["request"]["task_digests"] == pinned
            listing = await client.get(route, headers=AUTH)
            assert listing.status == 200
            [listed] = (await listing.json())["evaluations"]
            assert "task_digests" not in listed["request"]

            replacement = write_harbor_task(task_for("sort", "record-2", 9000), tmp_path / "changed")
            changed = dispatcher.data.store.replace_task("s", "sort", replacement)
            assert changed.digest != original.digest
            replay = await client.post(route, headers=AUTH, json=body)
            assert replay.status == 202 and (await replay.json())["evaluation_id"] == evaluation["evaluation_id"]

            assert dispatcher.data.store.delete("s", "sort")
            assert dispatcher.data.store.deleted_items.purge("s", "sort")
            first_template = await take(TASK_TEMPLATE_KIND, "add")
            queue.finish(EVALUATIONS_QUEUE, first_template.id, "w", {})
            versions = await client.get(f"{route}/{evaluation['evaluation_id']}", headers=AUTH)
            assert versions.status == 200
            saved = (await versions.json())["request"]
            assert saved["task_names"] == ["add", "sort"]
            assert saved["task_digests"] == pinned
            first = await take(EVALUATION_ROLLOUT_KIND, "add")
            queue.finish(EVALUATIONS_QUEUE, first.id, "w", {"score": 1.0})

            template = await take(TASK_TEMPLATE_KIND, "sort")
            assert endpoints.task_version(rollout_of(template))[0] == original_path
            queue.finish(EVALUATIONS_QUEUE, template.id, "w", {})
            deferred = await take(EVALUATION_ROLLOUT_KIND, "sort")
            assert endpoints.task_version(rollout_of(deferred))[0] == original_path

    asyncio.run(run())


def test_a_retry_runs_the_rollouts_without_a_score_again_and_ends_the_evaluation_again(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 409, "no rollout ended yet"

            # While the evaluation runs, a rollout that failed goes back to the queue, and the others stay.
            first_item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first_item.id, "w", "the provider answered 503", retryable=False)
            during = await client.post(f"{route}/retry", headers=AUTH)
            assert during.status == 202 and (await during.json())["state"] in ("queued", "running")
            states = [(item.state, item.attempt_count) for item in queue.items(EVALUATIONS_QUEUE, scenario="s")]
            assert states == [("queued", 1), ("queued", 0), ("queued", 0), ("queued", 0)]

            # One rollout scores, one fails in its sandbox, one finishes with no score, and one scores.
            for end in (1.0, "the sandbox stopped", None, 0.0):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                if isinstance(end, str):
                    queue.fail(EVALUATIONS_QUEUE, item.id, "w", end, retryable=False)
                else:
                    queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(end).to_json()})
            first = await finished(client, accepted["evaluation_id"])
            assert (first["state"], first["mean_score"]) == ("finished", 0.5)

            retried = await client.post(f"{route}/retry", headers=AUTH)
            assert retried.status == 202, await retried.text()
            answer = await retried.json()
            assert (answer["state"], answer["policy_evaluation"], answer["finished_at"]) == ("running", None, None)
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["state"], row["attempt_count"]) for row in listed] == [
                ("finished", 2),
                ("queued", 1),
                ("queued", 1),
                ("finished", 1),
            ]
            assert listed[0]["score"] == RolloutScore(1.0).to_json(), "a scored rollout keeps its score"

            # The two rollouts run their second attempt, and the evaluation ends with every score.
            for value in (1.0, 1.0):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                assert item.attempt_count == 2
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})
            second = await finished(client, accepted["evaluation_id"])
            assert (second["state"], second["mean_score"]) == ("finished", 0.75)
            assert second["finished_at"] >= first["finished_at"]

            # Every rollout has a score now. An unknown evaluation is 404.
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 409
            assert (await client.post("/reef/scenarios/s/evaluations/unknown/retry", headers=AUTH)).status == 404

    asyncio.run(run())


def test_a_retry_with_timed_out_runs_the_timed_out_rollouts_again_and_replaces_their_scores(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"

            # The first rollout scores 0 after its agent ran out of time, and the second scores 1.
            for exception, value in (("AgentTimeoutError", 0.0), (None, 1.0)):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                result = {"score": RolloutScore(value).to_json(), "trial_exception": exception, "truncated_calls": 0}
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", result)
            first = await finished(client, accepted["evaluation_id"])
            assert (first["mean_score"], first["progress"]["timed_out"]) == (0.5, 1)

            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 409, "a timed-out rollout scored"
            bad = await client.post(f"{route}/retry", headers=AUTH, json={"timed_out": "yes"})
            assert bad.status == 400

            retried = await client.post(f"{route}/retry", headers=AUTH, json={"timed_out": True})
            assert retried.status == 202, await retried.text()
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["state"], row["attempt_count"]) for row in listed] == [("queued", 1), ("finished", 1)]

            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert item.attempt_count == 2
            result = {"score": RolloutScore(1.0).to_json(), "trial_exception": None, "truncated_calls": 0}
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", result)
            second = await finished(client, accepted["evaluation_id"])
            assert (second["mean_score"], second["progress"]["timed_out"]) == (1.0, 0)
            no_more = await client.post(f"{route}/retry", headers=AUTH, json={"timed_out": True})
            assert no_more.status == 409

    asyncio.run(run())


def test_retry_expected_attempts_keeps_peers_and_does_not_repeat_later_failures(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = await (
                await client.post(
                    "/reef/scenarios/s/evaluations",
                    headers=AUTH,
                    json={"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2},
                )
            ).json()
            evaluation_id = accepted["evaluation_id"]
            failed = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, failed.id, "w", "provider unavailable", retryable=False)
            expected = {failed.id: failed.attempt_count}
            retried = evaluations.run_again("s", evaluation_id, "retry", expected_attempts=expected)
            assert retried.evaluation_id == evaluation_id
            assert queue.read(EVALUATIONS_QUEUE, peer.id) == peer
            attempt = queue.take(EVALUATIONS_QUEUE, "replacement", [EVALUATION_ROLLOUT_KIND])
            assert attempt.id == failed.id
            queue.fail(EVALUATIONS_QUEUE, attempt.id, "replacement", "failed again", retryable=False)
            queue.fail(EVALUATIONS_QUEUE, peer.id, "peer", "a later failure", retryable=False)
            before = queue.items(EVALUATIONS_QUEUE, scenario="s")
            evaluations.run_again("s", evaluation_id, "retry", expected_attempts=expected)
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before
            with pytest.raises(ValueError):
                evaluations.run_again("s", evaluation_id, "retry", expected_attempts={"other-evaluation:0:0": 1})
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before

    asyncio.run(run())


def test_retry_refuses_a_pruned_attempt_before_changing_a_running_evaluation(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            # The test deletes the failed first rollout of a running evaluation. A settle after the delete fails the
            # evaluation for lost rollouts. Only the test settles, so the evaluation still runs when the retry reads it.
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = evaluations.start(
                "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            )
            evaluation_id = accepted.evaluation_id
            first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
            # The limit has not added the second rollout yet. Its selection is a bad one, not a conflict.
            never_added = rollout_item_id(evaluation_id, 1, 0)
            assert queue.read(EVALUATIONS_QUEUE, never_added) is None
            with pytest.raises(ValueError) as refusal:
                evaluations.run_again("s", evaluation_id, "retry", expected_attempts={never_added: 1})
            assert not isinstance(refusal.value, EvaluationStateConflictError)
            queue.fail(EVALUATIONS_QUEUE, first.id, "first", "provider unavailable", retryable=False)
            expected = {first.id: first.attempt_count}
            evaluations.results.settle("s", evaluation_id)
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            evaluations.results.settle("s", evaluation_id)
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            before = evaluation_reads.get("s", evaluation_id)
            assert before.state == "running"
            with pytest.raises(RetrySelectionConflictError):
                evaluations.run_again(
                    "s", evaluation_id, "retry", {"max_concurrent_rollouts": 2}, expected_attempts=expected
                )
            # Bad selections stay plain value errors: an ID out of the evaluation's range, a count above the stored
            # count, and a count of 0 for a rollout that the queue does not hold.
            for selection in (
                {rollout_item_id(evaluation_id, 0, 1): 1},
                {peer.id: peer.attempt_count + 1},
                {first.id: 0},
            ):
                with pytest.raises(ValueError) as refusal:
                    evaluations.run_again("s", evaluation_id, "retry", expected_attempts=selection)
                assert not isinstance(refusal.value, EvaluationStateConflictError)
            assert evaluation_reads.get("s", evaluation_id) == before
            assert queue.read(EVALUATIONS_QUEUE, first.id) is None
            assert queue.read(EVALUATIONS_QUEUE, peer.id) == peer
            # A scored attempt is not a failed one.
            queue.finish(EVALUATIONS_QUEUE, peer.id, "peer", {"score": 1.0})
            with pytest.raises(ValueError) as refusal:
                evaluations.run_again("s", evaluation_id, "retry", expected_attempts={peer.id: peer.attempt_count})
            assert not isinstance(refusal.value, EvaluationStateConflictError)

    asyncio.run(run())


def test_a_running_evaluation_fails_and_runs_no_rollout_again_when_the_queue_lost_one(
    dispatcher_stack, tmp_path: Path
) -> None:
    # A lost scored rollout: see test_retry_after_a_failure_stop_leaves_unstarted_rollouts_for_resume.
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            # The test settles by itself: the results thread can end the evaluation before the peer finishes.
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = evaluations.start(
                "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            )
            evaluation_id = accepted.evaluation_id
            first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first.id, "first", "provider unavailable", retryable=False)
            evaluations.results.settle("s", evaluation_id)
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            evaluations.results.settle("s", evaluation_id)
            # The queue loses the first rollout while its evaluation runs, as an older retention did (issue #1888).
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            queue.finish(EVALUATIONS_QUEUE, peer.id, "peer", {"score": RolloutScore(1.0).to_json()})
            evaluations.results.settle("s", evaluation_id)
            assert queue.take(EVALUATIONS_QUEUE, "again", [EVALUATION_ROLLOUT_KIND]) is None
            assert queue.read(EVALUATIONS_QUEUE, first.id) is None
            ended = evaluation_reads.get("s", evaluation_id)
            assert (ended.state, ended.error, ended.stop_reason) == ("failed", ROLLOUTS_LOST_ERROR, "rollouts_lost")

    asyncio.run(run())


def test_a_rollout_that_the_queue_loss_ended_has_no_cause_of_its_earlier_attempt(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = evaluations.start(
                "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            )
            evaluation_id = accepted.evaluation_id
            first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first.id, "first", "the sandbox stopped", retryable=False)
            evaluations.results.settle("s", evaluation_id)
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            # The provider fails the attempt of the peer, and the queue lets the peer run again.
            record = {"attempt": 1, "cause": "provider_unavailable"}
            again = queue.fail(
                EVALUATIONS_QUEUE,
                peer.id,
                "peer",
                "the provider failed",
                retryable=True,
                metadata={FAILURE_CAUSE_METADATA: record},
            )
            assert (again.state, again.attempt_count) == ("queued", 1)
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            evaluations.results.settle("s", evaluation_id)
            # Control ended the peer because the queue lost the first rollout, not the provider.
            rows = evaluation_reads.rollouts_json("s", evaluation_id, calls=False)
            [row] = [row for row in rows or [] if row["state"] == "failed"]
            assert (row["error"], row["outcome"], row["cause"]) == (ROLLOUTS_LOST_ERROR, "unscored", "harness_error")
            with dispatcher.lifecycle.access.locked("s") as current:
                progress = current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1]
            assert progress is not None and progress["failed_by_cause"] == {"harness_error": 1}

    asyncio.run(run())


# Fixes: 689242c48
@settings(max_examples=3, deadline=None)
@given(st.integers(30, 400), st.integers(1000, 7200))
@example(100, 3600)
def test_retention_keeps_the_items_of_an_evaluation_until_the_retention_after_its_end(retention, skew) -> None:
    with (
        TemporaryDirectory() as directory,
        ExitStack() as dispatcher_stack,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        tmp_path = Path(directory)
        dispatcher = dispatcher_stack.enter_context(
            dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        )
        evaluations = assemble_evaluations(dispatcher)
        evaluation_reads = evaluations.reads
        queue = dispatcher.coordination.work_queue
        sweeper = dispatcher.lifecycle.sweeper
        sweeper.retention_seconds = float(retention)

        def sweep_at(now: float) -> set[str]:
            # The queue's clock is ahead of this process's clock, which gives an evaluation its end.
            with monkeypatch.context() as patched:
                patched.setattr(work_retention, "time", SimpleNamespace(time=lambda: now))
                # Only the sweep sees that time: a worker would find its lease expired.
                sweeping = threading.get_ident()
                patched.setattr(
                    queue.database,
                    "current_time",
                    lambda: now + skew if threading.get_ident() == sweeping else time.time(),
                )
                sweeper.sweep()
            return {item.id for item in queue.items(EVALUATIONS_QUEUE, scenario="s")}

        async def run() -> None:
            async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
                artifact_id = await created(client, tmp_path, "add", "sort")
                accepted = evaluations.start(
                    "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
                )
                evaluation_id = accepted.evaluation_id
                first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
                queue.fail(EVALUATIONS_QUEUE, first.id, "first", "provider unavailable", retryable=False)
                evaluations.results.settle("s", evaluation_id)
                peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
                # The first rollout ended long before the retention, but its evaluation runs.
                assert sweep_at(time.time() + 1000) == {first.id, peer.id}
                queue.finish(EVALUATIONS_QUEUE, peer.id, "peer", {"score": RolloutScore(1.0).to_json()})
                evaluations.results.settle("s", evaluation_id)
                ended = evaluation_reads.get("s", evaluation_id)
                assert ended.state == "finished"
                assert sweep_at(ended.finished_at + retention / 2) == {first.id, peer.id}
                assert sweep_at(ended.finished_at + retention * 1.5) == set()

        asyncio.run(run())


def test_a_rollout_refused_for_capacity_lets_a_ready_sibling_run_and_runs_after_its_wait(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )
    worker.first_deferral_seconds = 1.0

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "large", "small")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            large = small = await taken(queue, "refused")
            deferrals = 0
            while small.id == large.id:
                # On a slow machine, the wait can end before the sibling is taken. A new refusal waits twice as long.
                large = small
                worker.defer(large, "waiting for sandbox capacity: no node has 12 vCPUs free")
                deferrals += 1
                wait_ends = queue.read(EVALUATIONS_QUEUE, large.id).available_at
                assert wait_ends >= large.started_at + worker.first_deferral_seconds
                # The refused rollout holds no place of the limit, so the ready sibling runs during its wait.
                evaluations.results.settle("s", evaluation_id)
                small = await taken(queue, "refused")
                assert small.id != large.id or time.time() >= wait_ends
            assert small.id == rollout_item_id(evaluation_id, 1, 0)
            assert queue.take(EVALUATIONS_QUEUE, "competing", [EVALUATION_ROLLOUT_KIND]) is None
            queue.finish(EVALUATIONS_QUEUE, small.id, "refused", {"score": RolloutScore(0.0).to_json()})
            evaluations.results.settle("s", evaluation_id)
            # No rollout changes when the wait ends: the results thread settles at that time by itself. The polls go on
            # during the wait, so that a take before its end fails here.
            again = queue.take(EVALUATIONS_QUEUE, "placed", [EVALUATION_ROLLOUT_KIND])
            while again is None:
                assert time.time() < wait_ends + WAIT_SECONDS, "the refused rollout does not come back"
                await asyncio.sleep(0.05)
                again = queue.take(EVALUATIONS_QUEUE, "placed", [EVALUATION_ROLLOUT_KIND])
            assert time.time() >= wait_ends
            assert (again.id, again.attempt_count, again.stopped_attempt_count) == (
                large.id,
                deferrals + 1,
                deferrals,
            )
            assert again.deferred_attempt_count == deferrals, "the wait keeps its deferral count"
            queue.finish(EVALUATIONS_QUEUE, again.id, "placed", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, evaluation_id)
            assert (ended["state"], ended["mean_score"]) == ("finished", 0.5)

    asyncio.run(run())


def test_a_cancel_that_races_a_park_ends_the_parked_rollout_as_cancelled(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            held = await taken(queue, "refused")
            cancel_items = queue.cancel_items

            def parked_first(*args, **kwargs):
                # The worker parks the rollout after the cancel read the rollouts, and before it ends them.
                worker.defer(held, "waiting for sandbox capacity: full")
                return cancel_items(*args, **kwargs)

            monkeypatch.setattr(queue, "cancel_items", parked_first)
            evaluations.cancel("s", evaluation_id)
            monkeypatch.undo()
            parked = queue.read(EVALUATIONS_QUEUE, held.id)
            assert parked.final and parked.metadata[RETRY_WAIT_METADATA] is False
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            cancelled = await (await client.get(route, headers=AUTH)).json()
            assert (cancelled["state"], cancelled["progress"]["cancelled"]) == ("failed", 1)
            resumed = await client.post(f"{route}/resume", headers=AUTH)
            assert resumed.status == 202, await resumed.text()

    asyncio.run(run())


def test_a_resume_gives_parked_rollouts_a_fresh_deferral_count_also_when_they_wait_for_the_limit(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            # Both rollouts find no capacity and wait, then a cancel ends them.
            for _ in range(2):
                worker.defer(await taken(queue, "refused"), "waiting for sandbox capacity: full")
            evaluations.cancel("s", evaluation_id)
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            # The limit queues one at once; the other waits for it, and both start their waits from the first.
            first = await taken(queue, "refused")
            assert first.deferred_attempt_count == 0
            queue.finish(EVALUATIONS_QUEUE, first.id, "refused", {"score": RolloutScore(1.0).to_json()})
            second = await taken(queue, "refused")
            assert second.id != first.id and second.deferred_attempt_count == 0

    asyncio.run(run())


def test_a_retry_after_a_cancel_that_found_a_parked_rollout_ends_as_cancelled(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="w")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            # The first rollout fails; the second finds no capacity and waits. Then a client cancels.
            first = await taken(queue)
            queue.fail(EVALUATIONS_QUEUE, first.id, "w", "boom", retryable=False)
            second = await taken(queue)
            worker.defer(second, "waiting for sandbox capacity: full")
            cancelled = evaluations.cancel("s", evaluation_id)
            assert (cancelled.error, cancelled.stop_reason) == (CANCELLED_ERROR, "cancelled")
            parked = queue.read(EVALUATIONS_QUEUE, second.id)
            assert (parked.error, parked.metadata[RETRY_WAIT_METADATA]) == (CANCELLED_ERROR, False)
            # A retry runs the failed rollout; the evaluation ends again as the cancel ended it.
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            again = await taken(queue)
            assert again.id == first.id
            queue.finish(EVALUATIONS_QUEUE, again.id, "w", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, evaluation_id)
            assert (ended["state"], ended["error"]) == ("failed", CANCELLED_ERROR)

    asyncio.run(run())


def test_a_cancel_and_a_resume_right_after_a_park_leave_the_resumed_rollout_queued(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            held = await taken(queue, "refused")
            give_back = queue.give_back

            def cancelled_and_resumed(*args, **kwargs):
                # A client cancels and resumes the evaluation just after the worker gave the rollout back.
                given = give_back(*args, **kwargs)
                evaluations.cancel("s", evaluation_id)
                evaluations.run_again("s", evaluation_id, "resume")
                return given

            monkeypatch.setattr(queue, "give_back", cancelled_and_resumed)
            worker.defer(held, "waiting for sandbox capacity: full")
            monkeypatch.undo()
            # The resume queued the rollout again; the worker's park did not end it afterwards.
            resumed = queue.read(EVALUATIONS_QUEUE, held.id)
            assert resumed.state == "queued" and not resumed.metadata.get(RETRY_WAIT_METADATA)
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await (await client.get(route, headers=AUTH)).json())["state"] == "running"

    asyncio.run(run())


def test_rollouts_refused_for_capacity_never_exceed_the_limit_with_concurrent_workers(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    endpoints = LocalCandidateEndpoints(dispatcher.lifecycle.candidates)
    task_names = ("a", "b", "c", "d")
    done = threading.Event()
    most_active: list[int] = []
    failures: list[BaseException] = []

    def active_rollouts() -> int:
        rollouts = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND, payload=False)
        return sum(not item.final for item in rollouts)

    def work(worker_id: str) -> None:
        worker = EvaluationRolloutWorker(queue, endpoints, worker_id=worker_id)
        worker.first_deferral_seconds = 0.2
        try:
            while not done.is_set():
                item = queue.take(EVALUATIONS_QUEUE, worker_id, [EVALUATION_ROLLOUT_KIND])
                if item is None:
                    time.sleep(0.01)
                    continue
                most_active.append(active_rollouts())
                # Each of the first two tasks finds no capacity at its first two attempts.
                if item_position(item.id)[1] < 2 and item.deferred_attempt_count < 2:
                    worker.defer(item, "waiting for sandbox capacity: full")
                else:
                    queue.finish(EVALUATIONS_QUEUE, item.id, worker_id, {"score": RolloutScore(1.0).to_json()})
        except BaseException as error:
            failures.append(error)

    def settle(evaluation_id: str) -> None:
        try:
            while not done.is_set():
                evaluations.results.settle("s", evaluation_id)
                most_active.append(active_rollouts())
        except BaseException as error:
            failures.append(error)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, *task_names)
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            threads = [threading.Thread(target=work, args=(name,)) for name in ("w1", "w2")]
            threads.append(threading.Thread(target=settle, args=(evaluation_id,)))
            for thread in threads:
                thread.start()
            try:
                ended = await finished(client, evaluation_id)
            finally:
                done.set()
                for thread in threads:
                    thread.join()
            assert not failures
            assert (ended["state"], ended["mean_score"]) == ("finished", 1.0)
            assert max(most_active) <= 1

    asyncio.run(run())


@pytest.mark.parametrize(
    ("initial_pin", "initial_prepared", "next_pin", "next_prepared"),
    [
        (False, False, True, True),
        (True, True, False, False),
    ],
    ids=["unpinned-to-pinned", "pinned-to-unpinned"],
)
def test_an_in_flight_evaluation_preserves_its_recorded_task_mode_across_rolling_deploy(
    dispatcher_stack, tmp_path: Path, initial_pin: bool, initial_prepared: bool, next_pin: bool, next_prepared: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    old_control = assemble_evaluations(
        dispatcher, pin_task_files=initial_pin, requires_prepared_templates=initial_prepared
    )
    new_control = assemble_evaluations(dispatcher, pin_task_files=next_pin, requires_prepared_templates=next_prepared)

    def scored(item_id: str) -> None:
        assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == item_id
        queue.finish(EVALUATIONS_QUEUE, item_id, "w", {"score": RolloutScore(1.0).to_json()})

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=old_control))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            # The old deployment stops: only new_control settles the evaluation from here on.
            old_control.results.close()

            first_item = queue.items(EVALUATIONS_QUEUE, scenario="s")[0]
            first_rollout = rollout_of(first_item)
            assert (first_rollout.task_digest is not None) is initial_pin
            scored(first_item.id)

            # After rolling deploy switches task-mode settings, new_control settles the next rollout using the
            # evaluation's recorded task mode rather than the new deployment's default.
            new_control.results.settle("s", evaluation_id)
            items = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(items) == 2
            second_rollout = rollout_of(items[1])
            assert (second_rollout.task_digest is not None) is initial_pin
            assert second_rollout.requires_prepared_templates is first_rollout.requires_prepared_templates

            scored(items[1].id)
            new_control.results.settle("s", evaluation_id)
            stored = new_control.reads.get("s", evaluation_id)
            assert stored is not None and stored.state == "finished" and stored.mean_score == 1.0

    asyncio.run(run())


@pytest.mark.parametrize("fixed_selection", [False, True])
def test_a_retry_keeps_max_concurrent_rollouts_and_queues_the_others_as_rollouts_end(
    dispatcher_stack, tmp_path: Path, fixed_selection: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def taken_under_the_limit() -> WorkItem:
        item = await taken(queue)
        assert sum(not other.final for other in queue.items(EVALUATIONS_QUEUE, scenario="s")) <= 2
        return item

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 2,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            for _ in range(4):
                item = await taken_under_the_limit()
                queue.fail(EVALUATIONS_QUEUE, item.id, "w", "agent setup timed out", retryable=False)
            assert (await finished(client, accepted["evaluation_id"]))["progress"]["failed"] == 4

            # Two rollouts go back to the queue; the other two wait, and no rollout counts as ended.
            if fixed_selection:
                expected = {item.id: item.attempt_count for item in queue.items(EVALUATIONS_QUEUE, scenario="s")}
                evaluations = assemble_evaluations(dispatcher)
                evaluations.run_again("s", accepted["evaluation_id"], "retry", expected_attempts=expected)
                before = queue.items(EVALUATIONS_QUEUE, scenario="s")
                evaluations.run_again("s", accepted["evaluation_id"], "retry", expected_attempts=expected)
                assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before
            else:
                assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["state"], row["attempt_count"], row["error"]) for row in listed] == [
                ("queued", 1, "agent setup timed out"),
                ("queued", 1, "agent setup timed out"),
                ("waiting", 1, None),
                ("waiting", 1, None),
            ]
            progress = (await (await client.get(route, headers=AUTH)).json())["progress"]
            assert (progress["ended"], progress["failed"], progress["cancelled"]) == (0, 0, 0)

            # Each rollout that ends lets one that waits go back to the queue, and the evaluation ends with all four.
            for value in (1.0, 0.0, 1.0, 1.0):
                item = await taken_under_the_limit()
                assert item.attempt_count == 2
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 0.75)
            assert not any(
                item.metadata.get("waits_for_retry") for item in queue.items(EVALUATIONS_QUEUE, scenario="s")
            )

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


# Fixes: a29af32bb
@settings(max_examples=4, deadline=None)
@given(st.integers(1, 4))
def test_the_original_evaluation_cap_is_still_enforced_after_retry(limit):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        dispatcher = dispatcher_for(root, live=served_weights_live(ArtifactRuntime()))
        queue = dispatcher.coordination.work_queue

        async def run():
            async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
                artifact = await created(client, root, "add", "sort")
                body = {
                    "artifact_id": artifact,
                    "harness": {"name": "terminus-2"},
                    "rollouts_per_task": 2,
                    "max_concurrent_rollouts": limit,
                }
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
                evaluation = (await response.json())["evaluation_id"]
                for attempt in range(2):
                    if attempt:
                        retried = await client.post(f"/reef/scenarios/s/evaluations/{evaluation}/retry", headers=AUTH)
                        assert retried.status == 202
                    for _ in range(4):
                        item = await taken(queue)
                        assert 1 <= sum(not row.final for row in queue.items(EVALUATIONS_QUEUE, scenario="s")) <= limit
                        queue.fail(EVALUATIONS_QUEUE, item.id, "w", "unavailable", retryable=False)
                    assert (await finished(client, evaluation))["progress"]["failed"] == 4

        try:
            asyncio.run(run())
        finally:
            dispatcher.close()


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
