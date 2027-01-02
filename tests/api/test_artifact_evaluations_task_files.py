"""The task files, archived tasks and task modes that artifact evaluations and their retries use."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tarfile
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations, create_app
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    rollout_of,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.data.local_tasks import files_digest
from tests.support.artifact_evaluations import AUTH, TOKEN, ArtifactRuntime, created, taken
from tests.support.harbor_tasks import task_for
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for, install_policy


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
