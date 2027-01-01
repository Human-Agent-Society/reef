"""Raw step file reads stay bounded, authenticated, and within the selected scenario."""

import asyncio
import io
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.scenario import Scenario
from reef.core.work.training import job_records_content
from reef.harness.tree.tree import TreePatch
from reef.train.harness_backend.records import MAX_RECORD_BYTES, read_job_records
from tests.support.harness_jobs import HarnessJobs, changed_rules, harness_jobs
from tests.support.harness_service import (
    catalog,
    create_harness_scenario,
    harness_dispatcher,
    train_request,
    wait_for_rows,
)

SCENARIO = "agents"


def request_dispatcher(tmp_path: Path, method) -> tuple[Dispatcher, Scenario, HarnessJobs]:
    """A pi scenario that trains on requests; every step keeps its record under the harness state directory."""
    jobs, live = harness_jobs(tmp_path, method)
    dispatcher = harness_dispatcher(tmp_path, live)
    return dispatcher, create_harness_scenario(dispatcher, SCENARIO), jobs


def test_record_scope_and_limits(tmp_path: Path) -> None:
    root = tmp_path / "a"
    step = root / "1-2"
    step.mkdir(parents=True)
    (step / "calls.json").write_text('[{"reply":"hello"}]')
    other = tmp_path / "b" / "1"
    other.mkdir(parents=True)
    (other / "secret.json").write_text('"private"')
    (step / "link.json").symlink_to(other / "secret.json")
    (step / "agents").symlink_to(other, target_is_directory=True)
    assert read_job_records(root, str(step), None)["files"] == [{"path": "calls.json", "bytes": 19}]
    assert json.loads(read_job_records(root, str(step), "calls.json")["text"])[0]["reply"] == "hello"
    for relative in ("../1/calls.json", str(other / "secret.json"), "link.json", "agents/secret.json"):
        with pytest.raises(ValueError):
            read_job_records(root, str(step), relative)
    with pytest.raises(ValueError, match="outside"):
        read_job_records(root, str(other), "secret.json")
    with pytest.raises(FileNotFoundError):
        read_job_records(root, str(step), "absent.json")
    (step / "large.json").write_bytes(b"x" * (MAX_RECORD_BYTES + 1))
    with pytest.raises(ValueError, match="4 MiB"):
        read_job_records(root, str(step), "large.json")
    assert read_job_records(root, str(root / "missing"), None)["status"] == "missing"


def test_step_record_http_contract(tmp_path: Path) -> None:
    def method(workspace, services):
        workspace.write_tree(workspace.tree().apply(TreePatch(changed_rules("marker rules\n"))))
        workspace.write_output("added a rule", {"rules": 1})

    dispatcher, scenario, jobs = request_dispatcher(tmp_path, method)

    async def run() -> None:
        client = TestClient(TestServer(create_app(dispatcher, tokens="test-token")))
        await client.start_server()
        headers = {"Authorization": "Bearer test-token", "x-reef-scenario": SCENARIO}
        try:
            response = await client.post("/reef/train", json=train_request("add a rule", jobs), headers=headers)
            assert response.status == 200
            await wait_for_rows(scenario, 2)
            url = "/reef/harness/artifacts/1/records"
            assert (await client.get(url)).status == 401
            response = await client.get(url, headers=headers)
            assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
            inventory = await response.json()
            assert inventory["status"] == "retained"
            listed = {entry["path"] for entry in inventory["files"]}
            assert {"calls.json", "output/notes.json", "material/request.json", "material/evaluation.json"} <= listed
            response = await client.get(url, params={"path": "output/notes.json"}, headers=headers)
            assert response.status == 200
            assert json.loads((await response.json())["text"]) == {"rules": 1}
            assert (await client.get(url, params={"path": "../secret.json"}, headers=headers)).status == 400
            assert (await client.get(url, params={"path": "absent.json"}, headers=headers)).status == 404
            assert (await client.get("/reef/harness/artifacts/99/records", headers=headers)).status == 404
            response = await client.get("/reef/harness/artifacts/0/records", headers=headers)
            assert (await response.json())["status"] == "not_recorded"
            # History outlives queue retention. A missing selected object must never fall back to stale legacy files.
            job_id = catalog(scenario)[0]["metrics"]["training_job"]["job_id"]
            queue = dispatcher.coordination.work_queue
            selected = queue.retained_job_records(SCENARIO, job_id)
            assert selected and selected != job_records_content(job_id)
            contents = scenario.repository.backend.contents
            contents.store(job_records_content(job_id), contents.materialize(selected))
            contents.discard(selected)
            response = await client.get(url, headers=headers)
            assert await response.json() == {"status": "missing", "files": []}
            # A pre-upgrade step has only the legacy name.
            queue.forget_job_records(SCENARIO)
            response = await client.get(url, headers=headers)
            assert (await response.json())["status"] == "retained"
        finally:
            await client.close()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_failed_method_records_remain_linked_after_reload_and_retry(tmp_path: Path, monkeypatch) -> None:
    replies = iter([None, "done"])

    def urlopen(request, timeout=None):
        reply = next(replies)
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": reply,
                                "reasoning": "failed call thinking" if reply is None else "retry thinking",
                            }
                        }
                    ]
                }
            ).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    def method(workspace, services):
        services.models.served.chat([{"role": "user", "content": workspace.request().text}])

    dispatcher, _, jobs = request_dispatcher(tmp_path, method)

    async def run() -> None:
        client = TestClient(TestServer(create_app(dispatcher, tokens="test-token")))
        await client.start_server()
        headers = {"Authorization": "Bearer test-token", "x-reef-scenario": SCENARIO}
        try:
            for step, text in enumerate(("fail", "retry"), 1):
                response = await client.post("/reef/train", json=train_request(text, jobs), headers=headers)
                assert response.status == 200
                from tests.support.polling import async_wait_until

                expected = step + 1
                await async_wait_until(
                    lambda expected=expected: (
                        len(catalog(dispatcher.lifecycle.registry.get_or_create(SCENARIO))) >= expected
                    ),
                    interval_seconds=0.05,
                    message="the training request did not commit",
                )
                scenario = dispatcher.lifecycle.registry.get_or_create(SCENARIO)
                row = catalog(scenario)[0]
                metrics = row["metrics"]
                assert metrics["training_request"]["text"] == text
                if step == 1:
                    assert metrics["error"] == "ModelBindingError: model endpoint returned non-text content"
                    assert metrics["skipped"] == "request failed"
                    assert Path(metrics["step_record"]).name == "1"
                else:
                    # The failed request committed step 1, so the retry is step 2 and its record is named so.
                    assert Path(metrics["step_record"]).name == "2"
                url = f"/reef/harness/artifacts/{step}/records"
                response = await client.get(url, headers=headers)
                assert (await response.json())["status"] == "retained"
                response = await client.get(url, params={"path": "calls.json"}, headers=headers)
                recorded = json.loads((await response.json())["text"])[0]
                expected = "failed call thinking" if step == 1 else "retry thinking"
                assert recorded["response"]["choices"][0]["message"]["reasoning"] == expected
        finally:
            await client.close()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
