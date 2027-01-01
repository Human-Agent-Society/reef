"""The harness service (``reef serve --service harness``): it serves a harness client, and control commits imports.

Control and the harness service run as two dispatchers over one record store, one artifact repository and one
coordination store, as two processes on one host do.
"""

from __future__ import annotations

import asyncio
import threading
from contextlib import closing
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

import reef.control.operations.harness_imports as harness_imports
from reef.control.api.app import create_harness_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness_imports import HarnessSyncWorker
from reef.control.scenario.admission import ScenarioLimits
from reef.core.work.harness import HARNESS_SYNC_QUEUE
from reef.execution.workers import SERVICE_NAMES
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.harness_jobs import PI_SEED, HarnessJobs, harness_jobs
from tests.support.harness_service import create_harness_scenario, file_request, harness_repository
from tests.support.polling import wait_until

HEADERS = {"x-reef-scenario": "demo"}
SKILL = "---\nname: fix\ndescription: Fix the failing test first.\n---\n\nRun the tests, then fix.\n"
MINE = {"plugin/rules.md": "Mine.\n", "plugin/skills/fix/SKILL.md": SKILL}
INFERENCE_URL = "http://inference.example:8902"


def open_service(
    tmp_path: Path,
    repository,
    components: frozenset[str],
    *,
    jobs_method=lambda workspace, services: None,
    limits: ScenarioLimits | None = None,
) -> tuple[HarnessJobs, Dispatcher]:
    """One process's dispatcher over the shared stores and ``repository``; each process builds its own live objects.

    Its jobs run the method ``jobs_method`` of a workspace, and its scenario load admission is ``limits`` when set,
    as ``reef.max-loaded-scenarios`` sets it for the deployment.
    """
    jobs, live = harness_jobs(tmp_path, jobs_method)
    return (
        jobs,
        assemble_dispatcher(
            repository,
            live=live,
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            scenario_admission=limits,
            coordination=open_coordination("sqlite", agent_record_dir=str(tmp_path), record_database_url=None),
            components=components,
        ).start(),
    )


@pytest.mark.integration
def test_harness_service_isolation_preserves_the_last_commit_after_conflicting_replays(
    dispatcher_stack, tmp_path: Path
) -> None:
    repository = harness_repository(tmp_path)
    with (
        open_service(tmp_path, repository, frozenset(SERVICE_NAMES))[1] as combined,
        pytest.raises(ValueError, match="without control"),
    ):
        create_harness_app(combined)
    _, control = open_service(tmp_path, repository, frozenset(SERVICE_NAMES) - {"harness"})
    with pytest.raises(ValueError, match="without control"):
        create_harness_app(control)
    create_harness_scenario(control, "demo")
    # The assembly of a control process without the harness service starts this worker.
    control.workers.add(HarnessSyncWorker(control.coordination.work_queue, control, worker_id="harness-sync-test"))
    harness = dispatcher_stack.enter_context(open_service(tmp_path, repository, frozenset({"harness"}))[1])

    async def run() -> None:
        app = create_harness_app(harness, inference_url=INFERENCE_URL)
        async with TestClient(TestServer(app)) as client:
            served = await (await client.get("/reef/harness", params={"form": "source"}, headers=HEADERS)).json()
            assert served["files"] == dict(PI_SEED.files)
            base = served["artifact_id"]
            # A client's layer sends its model calls to the inference service that the deployment names.
            layer = await client.get(
                "/reef/harness",
                params={"form": "client", "service_url": "http://harness.example:8907", "root": "/home/me/.reef"},
                headers=HEADERS,
            )
            text = "".join((await layer.json())["files"].values())
            assert f"{INFERENCE_URL}/reef/scenarios/demo" in text and "harness.example" not in text
            # An import goes to control, which commits it as the active selection.
            response = await client.post(
                "/reef/harness/import", headers=HEADERS, json={"files": MINE, "base_artifact_id": base}
            )
            assert response.status == 200, await response.text()
            imported = await response.json()
            assert imported["changed"] is True and imported["parent_artifact_id"] == base
            # The harness service reads the snapshot that control committed.
            source = await (await client.get("/reef/harness", params={"form": "source"}, headers=HEADERS)).json()
            assert source["artifact_id"] == imported["artifact_id"] and source["files"]["rules.md"] == "Mine.\n"
            catalog = await (await client.get("/reef/harness/artifacts", headers=HEADERS)).json()
            assert catalog["artifacts"][-1]["artifact_id"] == imported["artifact_id"]
            # The same files again are a new import, which merges onto the tree they made: nothing changes.
            again = await client.post(
                "/reef/harness/import", headers=HEADERS, json={"files": MINE, "base_artifact_id": base}
            )
            assert again.status == 200 and (await again.json())["changed"] is False
            # Control's refusals keep their status: a file that both sides changed, an import without its base,
            # an unknown scenario and an unknown base.
            conflicting = {**MINE, "plugin/rules.md": "Theirs.\n"}
            refusals = (
                (HEADERS, {"files": conflicting, "base_artifact_id": base}, 409, "artifact_conflict"),
                (HEADERS, {"files": MINE}, 400, "invalid_request"),
                ({"x-reef-scenario": "missing"}, {"files": MINE, "base_artifact_id": base}, 404, "scenario_not_found"),
                (HEADERS, {"files": MINE, "base_artifact_id": "artifact:none"}, 404, "artifact_not_found"),
            )
            for headers, body, status, code in refusals:
                refused = await client.post("/reef/harness/import", headers=headers, json=body)
                assert (refused.status, (await refused.json())["error"]["code"]) == (status, code)
            unknown = await client.get("/reef/harness/artifacts", headers={"x-reef-scenario": "missing"})
            assert (unknown.status, (await unknown.json())["error"]["code"]) == (404, "scenario_not_found")
            # The pages and the writes stay with control.
            assert (await client.get("/reef/harness/artifacts/0/page", headers=HEADERS)).status == 404
            assert (await client.get("/reef/status")).status == 404
            final = await (await client.get("/reef/harness/artifacts", headers=HEADERS)).json()
            assert final == catalog
            assert [row["artifact_id"] for row in final["artifacts"] if row["active"]] == [imported["artifact_id"]]

    try:
        asyncio.run(run())
    finally:
        control.close()


@pytest.mark.integration
def test_a_queued_harness_import_survives_offline_control_then_load_contention_and_commits_once(
    dispatcher_stack, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(harness_imports, "SYNC_WAIT_SECONDS", 0.2)
    repository = harness_repository(tmp_path)
    _, control = open_service(tmp_path, repository, frozenset(SERVICE_NAMES) - {"harness"})
    demo = create_harness_scenario(control, "demo")
    base = demo.artifact_catalog.artifacts()[0]["artifact_id"]
    control.close()
    harness = dispatcher_stack.enter_context(open_service(tmp_path, repository, frozenset({"harness"}))[1])

    async def queue_offline() -> None:
        async with TestClient(TestServer(create_harness_app(harness))) as client:
            source = await (await client.get("/reef/harness", params={"form": "source"}, headers=HEADERS)).json()
            body = {"files": MINE, "base_artifact_id": source["artifact_id"]}
            response = await client.post("/reef/harness/import", headers=HEADERS, json=body)
            assert response.status == 503 and "send it again" in await response.text()

    asyncio.run(queue_offline())
    # The app closed the harness service's dispatcher; the shared queue still holds the import for control.
    with closing(open_coordination("sqlite", agent_record_dir=str(tmp_path), record_database_url=None)) as shared:
        (item,) = shared.work_queue.read_changes(HARNESS_SYNC_QUEUE, 0)
    assert item.state == "queued" and item.scenario == "demo"
    monkeypatch.setattr(harness_imports, "SYNC_WAIT_SECONDS", 1.0)
    running, release = threading.Event(), threading.Event()

    def method(workspace, services) -> None:  # the training job of "busy": it holds the only load slot
        running.set()
        release.wait(60)

    jobs, control = open_service(
        tmp_path,
        repository,
        frozenset(SERVICE_NAMES) - {"harness"},
        jobs_method=method,
        limits=ScenarioLimits(max_loaded_scenarios=1),
    )
    try:
        wait_until(lambda: control.lifecycle.unload_if_idle("demo"), message="the demo scenario stayed loaded")
        busy = create_harness_scenario(control, "busy")
        file_request(busy, jobs, "r1")
        control.lifecycle.local_workers.wake(busy)
        assert running.wait(20)
        # The assembly of a control process without the harness service starts this worker.
        control.workers.add(HarnessSyncWorker(control.coordination.work_queue, control, worker_id="harness-sync"))
        resumed = open_service(tmp_path, repository, frozenset({"harness"}))[1]

        async def run() -> None:
            async with TestClient(TestServer(create_harness_app(resumed))) as client:
                body = {"files": MINE, "base_artifact_id": base}
                refused = await client.post("/reef/harness/import", headers=HEADERS, json=body)
                error = (await refused.json())["error"]
                # The import is valid: it waits in the queue, so the client can send it again.
                assert (refused.status, error["code"], error["retryable"]) == (503, "harness_import_pending", True)
                (deferred,) = control.coordination.work_queue.items(HARNESS_SYNC_QUEUE)
                assert deferred.id == item.id

                def waiting() -> bool:
                    current = control.coordination.work_queue.read(HARNESS_SYNC_QUEUE, item.id)
                    return current is not None and current.deferred_attempt_count > 0

                wait_until(waiting, message="the import did not wait for capacity")

                release.set()
                monkeypatch.setattr(harness_imports, "SYNC_WAIT_SECONDS", 60.0)
                accepted = await client.post("/reef/harness/import", headers=HEADERS, json=body)
                answer = await accepted.json()
                assert (accepted.status, answer["changed"]) == (200, True)
                # One import, one item and one commit.
                assert len(control.coordination.work_queue.items(HARNESS_SYNC_QUEUE)) == 1
                rows = (await (await client.get("/reef/harness/artifacts", headers=HEADERS)).json())["artifacts"]
                assert [row["artifact_id"] for row in rows] == [base, answer["artifact_id"]]
                assert answer["parent_artifact_id"] == base

        asyncio.run(run())
    finally:
        release.set()
        control.close()
