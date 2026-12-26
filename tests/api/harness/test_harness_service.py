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
from tests.support.harness_jobs import PI_SEED, HarnessJobs, harness_jobs
from tests.support.harness_service import create_harness_scenario, file_request, harness_repository
from tests.support.polling import wait_until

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
    return jobs, assemble_dispatcher(
        repository,
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        scenario_admission=limits,
        coordination=open_coordination("sqlite", agent_record_dir=str(tmp_path), record_database_url=None),
        components=components,
    ).start()


@pytest.mark.unit
def test_the_harness_service_serves_the_tree_and_control_commits_its_imports(dispatcher_stack, tmp_path: Path) -> None:
    repository = harness_repository(tmp_path)
    _, control = open_service(tmp_path, repository, frozenset(SERVICE_NAMES) - {"harness"})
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

    try:
        asyncio.run(run())
    finally:
        control.close()


@pytest.mark.unit
def test_an_import_that_control_does_not_take_answers_503_and_stays_queued(
    dispatcher_stack, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(harness_imports, "SYNC_WAIT_SECONDS", 0.2)
    repository = harness_repository(tmp_path)
    _, control = open_service(tmp_path, repository, frozenset(SERVICE_NAMES) - {"harness"})
    create_harness_scenario(control, "demo")
    control.close()
    harness = dispatcher_stack.enter_context(open_service(tmp_path, repository, frozenset({"harness"}))[1])

    async def run() -> None:
        async with TestClient(TestServer(create_harness_app(harness))) as client:
            source = await (await client.get("/reef/harness", params={"form": "source"}, headers=HEADERS)).json()
            body = {"files": MINE, "base_artifact_id": source["artifact_id"]}
            response = await client.post("/reef/harness/import", headers=HEADERS, json=body)
            assert response.status == 503 and "send it again" in await response.text()

    asyncio.run(run())
    # The app closed the harness service's dispatcher; the shared queue still holds the import for control.
    with closing(open_coordination("sqlite", agent_record_dir=str(tmp_path), record_database_url=None)) as shared:
        (item,) = shared.work_queue.read_changes(HARNESS_SYNC_QUEUE, 0)
    assert item.state == "queued" and item.scenario == "demo"


@pytest.mark.unit
@pytest.mark.unit
def test_an_import_while_control_has_no_load_slot_answers_a_retryable_503(tmp_path: Path) -> None:
    """The harness service answers 503 and retryable while control cannot load the scenario, as control's own route
    does: ``reef.max-loaded-scenarios`` is 1, and a training job of another scenario holds the slot."""
    running, release = threading.Event(), threading.Event()

    def method(workspace, services) -> None:  # the training job of "busy": it holds the only load slot
        running.set()
        release.wait(60)

    repository = harness_repository(tmp_path)
    jobs, control = open_service(
        tmp_path,
        repository,
        frozenset(SERVICE_NAMES) - {"harness"},
        jobs_method=method,
        limits=ScenarioLimits(max_loaded_scenarios=1),
    )
    try:
        demo = create_harness_scenario(control, "demo")
        base = demo.artifact_catalog.artifacts()[0]["artifact_id"]
        wait_until(lambda: control.lifecycle.unload_if_idle("demo"), message="the demo scenario stayed loaded")
        busy = create_harness_scenario(control, "busy")
        file_request(busy, jobs, "r1")
        control.lifecycle.local_workers.wake(busy)
        assert running.wait(20)
        # The assembly of a control process without the harness service starts this worker.
        control.workers.add(HarnessSyncWorker(control.coordination.work_queue, control, worker_id="harness-sync"))
        harness = open_service(tmp_path, repository, frozenset({"harness"}))[1]

        async def run() -> None:
            async with TestClient(TestServer(create_harness_app(harness))) as client:
                body = {"files": {"plugin/rules.md": "Mine.\n"}, "base_artifact_id": base}
                refused = await client.post("/reef/harness/import", headers=HEADERS, json=body)
                error = (await refused.json())["error"]
                # The import is valid: control answers that it cannot take it now, so the client can retry.
                assert (refused.status, error["retryable"]) == (503, True)

        asyncio.run(run())
    finally:
        release.set()
        control.close()


@pytest.mark.unit
def test_the_harness_app_runs_the_harness_service_without_control(tmp_path: Path) -> None:
    _, control = open_service(tmp_path, harness_repository(tmp_path), frozenset(SERVICE_NAMES))
    try:
        with pytest.raises(ValueError, match="without control"):
            create_harness_app(control)
    finally:
        control.close()
