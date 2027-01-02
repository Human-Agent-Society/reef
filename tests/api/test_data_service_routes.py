"""The data service's routes: imports and exports at a URI, item archives, artifact files, jobs and signed URLs;
and control's cancel of a job and the contract's capabilities."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import pytest
from aiohttp import content_disposition_filename, parse_content_disposition, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from yarl import URL

from reef.artifact.artifact import Artifact
from reef.artifact.backend import DefaultStart, FileDownload
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.components import ComponentSpec
from reef.artifact.files import DirectoryFiles
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import ArtifactSources
from reef.control.api.app import create_app
from reef.control.operations import data_transfer
from reef.control.scenario.live_objects import LiveObjects
from reef.core.errors import RequestStatusError
from reef.core.http.auth import Caller, RequestAuthorizer
from reef.core.http.routes import PublicRoute, RouteTarget
from reef.core.http.web import attachment_header
from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.data import DATA_IMPORT_KIND, DATA_QUEUE, ItemCount
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOBS_QUEUE, job_kind
from reef.core.work.training_requests import REQUEST_CANCELLED_ERROR
from reef.data.worker import DataImport
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.service.job_queue import job_json
from tests.support.harbor_tasks import task_for
from tests.support.job_data import job_data_ref
from tests.support.polling import async_wait_for_value
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime
from tests.support.trajectory_uploads import (
    TOKEN,
    atif,
    dispatcher_for,
    served,
    trajectory_lines,
    upload_live,
    upload_trajectories,
)

AUTH = {"Authorization": f"Bearer {TOKEN}"}
DATA = "/reef/namespaces/acme/data"


def queued_job(job_id: str, scenario: str) -> NewWork:
    """A Tinker training job of ``scenario`` with no samples, as control adds it to the jobs queue."""
    job = TrainingJob(
        job_id, "tinker", "tinker:base", job_data_ref(JobData(f"{scenario}:data:1")), {"lr": 1e-5}, scenario=scenario
    )
    return NewWork(JOBS_QUEUE, job_id, scenario, job_kind("tinker"), JobPayload.of(job).to_json(), serial_key=scenario)


def test_a_repeated_transfer_with_one_key_returns_the_first_and_another_body_conflicts(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "batch.jsonl").write_bytes(trajectory_lines("t1"))
    imported = {"uri": source.as_uri(), "metadata": {"kind": "trajectory"}}
    exported = {"uri": (tmp_path / "export.tar.gz").as_uri()}

    async def check(client: TestClient) -> None:
        async def start(segment: str, body: dict[str, Any], *keys: str, owner: str = "acme") -> tuple[int, Any]:
            headers = [*AUTH.items(), *(("Idempotency-Key", key) for key in keys)]
            path = f"/reef/namespaces/{owner}/data/{segment}"
            response = await client.post(path, headers=headers, json=body)
            return response.status, await response.json()

        ids = set()
        # The longest key, with a space and punctuation. One key names an import and an export apart.
        key = "run 1/~" + "k" * 249
        for segment, body in (("imports", imported), ("exports", exported)):
            status, first = await start(segment, body, key)
            assert status == 202, first
            ended = await finished(client, f"{DATA}/{segment}/{first['id']}")
            assert ended["state"] == "finished", ended
            assert await start(segment, body, key) == (202, ended)
            status, refused = await start(segment, {**body, "uri": "file:///other"}, key)
            assert (status, refused["error"]["code"], refused["error"]["retryable"]) == (
                409,
                "idempotency_conflict",
                False,
            )
            ids.add(first["id"])
        for answer in (
            await start("imports", imported, key, owner="other"),
            await start("imports", imported, "another"),
            await start("imports", imported),
            await start("imports", imported),
        ):
            assert answer[0] == 202, answer
            ids.add(answer[1]["id"])
        assert len(ids) == 6

        for keys in (("",), ("k" * 257,), ("caf\u00e9",), ("one", "two")):
            status, refused = await start("imports", imported, *keys)
            assert (status, refused["error"]["code"]) == (400, "invalid_request"), keys

    served(dispatcher_for(tmp_path, live=upload_live()), check)


async def finished(client: TestClient, location: str) -> dict[str, Any]:
    async def read_status() -> dict[str, Any] | None:
        status = await (await client.get(location, headers=AUTH)).json()
        return status if status["state"] in ("finished", "failed") else None

    return await async_wait_for_value(
        read_status,
        interval_seconds=0.05,
        message=f"{location} did not end",
    )


def test_an_import_names_a_single_task_after_its_whole_directory_name(tmp_path: Path) -> None:
    write_harbor_task(task_for("task", "record-1", 9000), tmp_path)
    (tmp_path / "task").rename(tmp_path / "task#1?a b")

    async def check(client: TestClient) -> None:
        # The reader of file:// takes '#' and '?' as they are, and decodes percent escapes.
        for uri in (f"file://{tmp_path}/task#1?a b/", f"file://{tmp_path}/task%231%3Fa%20b"):
            started = await client.post(
                f"{DATA}/imports", headers=AUTH, json={"uri": uri, "metadata": {"kind": "task"}}
            )
            ended = await finished(client, f"{DATA}/imports/{(await started.json())['id']}")
            assert ended["state"] == "finished", ended
            listing = await (await client.get(DATA, headers=AUTH)).json()
            assert [item["id"] for item in listing["items"]] == ["task#1?a b"]

    served(dispatcher_for(tmp_path / "reef", live=upload_live()), check)


def test_an_import_from_a_uri_stores_tasks_and_trajectories_and_an_export_writes_them_back(tmp_path: Path) -> None:
    tasks = tmp_path / "source-tasks"
    for name in ("task-a", "task-b"):
        write_harbor_task(task_for(name, "record-1", 9000), tasks)
    trajectories = tmp_path / "source-trajectories"
    trajectories.mkdir()
    # One ATIF document a line; a file of another type is not read.
    (trajectories / "batch.jsonl").write_bytes(trajectory_lines("t1", "t2"))
    (trajectories / "t3.json").write_text(json.dumps(atif("t3")))
    exported = tmp_path / "out" / "export.tar.gz"
    exported.parent.mkdir()
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        started = []
        for uri, kind in ((tasks.as_uri(), "task"), (trajectories.as_uri(), "trajectory")):
            response = await client.post(
                f"{DATA}/imports", headers=AUTH, json={"uri": uri, "metadata": {"kind": kind}}
            )
            assert response.status == 202, await response.text()
            started.append((await response.json())["id"])
        for transfer_id in started:
            status = await finished(client, f"{DATA}/imports/{transfer_id}")
            assert status["state"] == "finished", status
            assert status["result"] == {"items": 2}
        listing = await (await client.get(DATA, headers=AUTH)).json()
        assert sorted(item["id"] for item in listing["items"]) == ["t1", "t2", "task-a", "task-b"]
        with tarfile.open(
            fileobj=io.BytesIO(await (await client.get(f"{DATA}/task-a/archive", headers=AUTH)).read())
        ) as tar:
            assert "task-a/task.toml" in tar.getnames()

        response = await client.post(f"{DATA}/exports", headers=AUTH, json={"uri": exported.as_uri()})
        assert response.status == 202, await response.text()
        status = await finished(client, f"{DATA}/exports/{(await response.json())['id']}")
        assert status["state"] == "finished" and status["result"]["items"] == 4, status
        with tarfile.open(exported) as tar:
            manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
            by_id = {entry["id"]: entry for entry in manifest}
            assert json.loads(tar.extractfile(by_id["t1"]["path"]).read()) == atif("t1")
            assert f"{by_id['task-a']['path']}/task.toml" in tar.getnames()
        # An export never replaces a file, and an unknown transfer is not found.
        again = await client.post(f"{DATA}/exports", headers=AUTH, json={"uri": exported.as_uri()})
        failed = await finished(client, f"{DATA}/exports/{(await again.json())['id']}")
        assert failed["state"] == "failed" and "FileExistsError" in failed["error"]
        assert (await client.get(f"{DATA}/imports/data_import:nothing", headers=AUTH)).status == 404
        # An import that cannot succeed fails at its first attempt: a retry reads the same input.
        missing = await client.post(
            f"{DATA}/imports",
            headers=AUTH,
            json={"uri": (tmp_path / "missing").as_uri(), "metadata": {"kind": "trajectory"}},
        )
        missing_id = (await missing.json())["id"]
        assert (await finished(client, f"{DATA}/imports/{missing_id}"))["state"] == "failed"
        assert dispatcher.coordination.work_queue.read(DATA_QUEUE, missing_id).attempt_count == 1
        refused = await client.post(f"{DATA}/imports", headers=AUTH, json={"uri": "x", "metadata": {"kind": "task"}})
        assert refused.status == 400
        # An export's scenario is a string or null: another value is refused before the export is queued.
        refused = await client.post(f"{DATA}/exports", headers=AUTH, json={"uri": exported.as_uri(), "scenario": 5})
        assert refused.status == 400 and "scenario is a string or null" in await refused.text()

    served(dispatcher, check)


def test_an_import_stores_its_items_only_while_each_expected_set_instance_is_current(tmp_path: Path) -> None:
    tasks = tmp_path / "source-tasks"
    for name in ("task-a", "task-b"):
        write_harbor_task(task_for(name, "record-1", 9000), tasks)
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        made = await client.post(f"{DATA}/sets/benchmark", headers=AUTH, json={"name": "math"})
        math = (await made.json())["instance_id"]
        metadata = {"kind": "task", "benchmarks": ["math"]}
        stale = {"uri": tasks.as_uri(), "metadata": metadata, "set_instances": {"benchmark": {"math": "other"}}}
        started = await client.post(f"{DATA}/imports", headers=AUTH, json=stale)
        assert started.status == 202, await started.text()
        assert (await started.json())["request"] == stale
        failed = await finished(client, f"{DATA}/imports/{(await started.json())['id']}")
        assert failed["state"] == "failed" and "SetRevisionConflictError" in failed["error"], failed
        assert dispatcher.coordination.work_queue.read(DATA_QUEUE, failed["id"]).attempt_count == 1
        listing = await (await client.get(DATA, params={"kind": "task"}, headers=AUTH)).json()
        assert listing["items"] == []

        current = {**stale, "set_instances": {"benchmark": {"math": math}}}
        started = await client.post(f"{DATA}/imports", headers=AUTH, json=current)
        status = await finished(client, f"{DATA}/imports/{(await started.json())['id']}")
        assert status["state"] == "finished" and status["result"] == {"items": 2}, status
        # A set that the metadata does not name, or a value of another form, is refused before the import is queued.
        for set_instances in ({"benchmark": {"lite": math}}, {"benchmark": {"math": "a b"}}, {}):
            refused = await client.post(
                f"{DATA}/imports", headers=AUTH, json={**stale, "set_instances": set_instances}
            )
            assert refused.status == 400, set_instances

    served(dispatcher, check)


def test_an_export_by_set_writes_only_the_owners_benchmark_or_trajectory_set_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force pagination so set exports page with ``after`` and ``EXPORT_READ_ITEMS``.
    monkeypatch.setattr(data_transfer, "EXPORT_READ_ITEMS", 1)

    def task_archive(*names: str) -> bytes:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for port, name in enumerate(names, start=9000):
                tar.add(write_harbor_task(task_for(name, "record-1", port), tmp_path / name), arcname=name)
        return buffer.getvalue()

    bench_export = tmp_path / "out" / "bench.tar.gz"
    traj_export = tmp_path / "out" / "traj.tar.gz"
    empty_export = tmp_path / "out" / "empty.tar.gz"
    bench_export.parent.mkdir()
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        other = "/reef/namespaces/globex/data"
        # Upload tasks into acme and globex benchmarks.
        for base, names, benchmarks in (
            (DATA, ("task-a", "task-b"), ["bench-a"]),
            (DATA, ("task-c",), ["bench-b"]),
            (other, ("globex-task",), ["bench-a"]),
        ):
            response = await client.post(
                f"{base}/tasks",
                params={"metadata": json.dumps({"benchmarks": benchmarks})},
                headers={**AUTH, "Content-Type": "application/gzip"},
                data=task_archive(*names),
            )
            assert response.status == 201, await response.text()

        # Upload trajectories into acme and globex trajectory sets.
        assert (await upload_trajectories(client, AUTH, "t1", "t2", "t3", scenario=None, base=DATA)).status == 201
        assert (await upload_trajectories(client, AUTH, "g1", scenario=None, base=other)).status == 201
        for base, ids, set_name in (
            (DATA, ["t1", "t2"], "day/1"),
            (DATA, ["t3"], "day/2"),
            (other, ["g1"], "day/1"),
        ):
            patched = await client.post(
                f"{base}/metadata", headers=AUTH, json={"ids": ids, "patch": {"trajectory_sets": [set_name]}}
            )
            assert patched.status == 200, await patched.text()

        # Export acme's benchmark.
        bench_body = {"uri": bench_export.as_uri(), "set": {"kind": "benchmark", "name": "bench-a"}}
        response = await client.post(f"{DATA}/exports", headers=AUTH, json=bench_body)
        assert response.status == 202, await response.text()
        status = await finished(client, f"{DATA}/exports/{(await response.json())['id']}")
        assert status["state"] == "finished", status
        assert status["request"] == bench_body
        assert status["result"]["items"] == 2 and status["result"]["bytes"] > 0
        with tarfile.open(bench_export) as tar:
            manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
            assert [entry["id"] for entry in manifest] == ["task-a", "task-b"]
            for entry in manifest:
                assert entry["kind"] == "task"
                assert entry["metadata"]["owner"] == "acme"
                assert entry["metadata"]["benchmarks"] == ["bench-a"]
                assert f"{entry['path']}/task.toml" in tar.getnames()

        # Export acme's trajectory set.
        traj_body = {"uri": traj_export.as_uri(), "set": {"kind": "trajectory_set", "name": "day/1"}}
        response = await client.post(f"{DATA}/exports", headers=AUTH, json=traj_body)
        assert response.status == 202, await response.text()
        status = await finished(client, f"{DATA}/exports/{(await response.json())['id']}")
        assert status["state"] == "finished", status
        assert status["request"] == traj_body
        assert status["result"]["items"] == 2 and status["result"]["bytes"] > 0
        with tarfile.open(traj_export) as tar:
            manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
            assert [entry["id"] for entry in manifest] == ["t1", "t2"]
            for entry in manifest:
                assert entry["kind"] == "trajectory"
                assert entry["metadata"]["owner"] == "acme"
                assert entry["metadata"]["trajectory_sets"] == ["day/1"]
                assert json.loads(tar.extractfile(entry["path"]).read()) == atif(entry["id"])

        # Export a set with no matching items for acme.
        empty_body = {"uri": empty_export.as_uri(), "set": {"kind": "benchmark", "name": "missing"}}
        response = await client.post(f"{DATA}/exports", headers=AUTH, json=empty_body)
        assert response.status == 202, await response.text()
        status = await finished(client, f"{DATA}/exports/{(await response.json())['id']}")
        assert status["state"] == "finished" and status["result"]["items"] == 0, status
        with tarfile.open(empty_export) as tar:
            assert tar.extractfile("manifest.jsonl").read() == b""

        # Invalid or conflicting set requests are refused before queuing.
        for bad_body in (
            {"uri": empty_export.as_uri(), "ids": ["t1"], "set": {"kind": "trajectory_set", "name": "day/1"}},
            {"uri": empty_export.as_uri(), "set": {"kind": "benchmark", "name": "bench-a"}, "kind": "task"},
            {"uri": empty_export.as_uri(), "set": {"kind": "benchmark", "name": "bench-a"}, "scenario": "math"},
            {"uri": empty_export.as_uri(), "set": {"kind": "unknown", "name": "bench-a"}},
            {"uri": empty_export.as_uri(), "set": None},
        ):
            assert (await client.post(f"{DATA}/exports", headers=AUTH, json=bad_body)).status == 400, bad_body

    served(dispatcher, check)


def test_a_trajectory_import_checks_every_line_then_stores_and_reports_one_batch_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two lines fill a batch.
    monkeypatch.setattr(data_transfer, "MAX_IMPORT_BATCH_CHARACTERS", 2 * len(trajectory_lines("t1")) - 1)
    sources = {name: tmp_path / name for name in ("good", "repeated", "bad", "broken", "empty", "conflict")}
    for source in sources.values():
        source.mkdir()
    (sources["good"] / "a.jsonl").write_bytes(trajectory_lines("t1", "t2", "t3"))
    (sources["good"] / "b.jsonl.gz").write_bytes(gzip.compress(trajectory_lines("t4", "t5")))
    (sources["repeated"] / "a.jsonl").write_bytes(trajectory_lines("u1", "u2", "u3"))
    (sources["repeated"] / "b.jsonl").write_bytes(trajectory_lines("u4", "u1"))
    (sources["bad"] / "a.jsonl").write_bytes(trajectory_lines("w1", "w2", "w3"))
    (sources["bad"] / "b.jsonl").write_bytes(trajectory_lines("w4") + b'{"session_id": "w5"}\n')
    (sources["broken"] / "a.jsonl.gz").write_bytes(gzip.compress(trajectory_lines("v1"))[:-8])
    (sources["empty"] / "a.jsonl").write_bytes(trajectory_lines("y1"))
    (sources["empty"] / "b.jsonl.gz").write_bytes(b"")
    (sources["conflict"] / "a.jsonl").write_bytes(trajectory_lines("x1", "x2", "x3"))
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def check(client: TestClient) -> None:
        other_x3 = json.dumps({**atif("x3"), "agent": {"name": "other"}}) + "\n"
        stored_x3 = await upload_trajectories(client, AUTH, scenario=None, base=DATA, lines=other_x3.encode())
        assert stored_x3.status == 201
        statuses = {}
        for name, source in sources.items():
            response = await client.post(
                f"{DATA}/imports", headers=AUTH, json={"uri": source.as_uri(), "metadata": {"kind": "trajectory"}}
            )
            assert (await response.json())["progress"] is None
            statuses[name] = await finished(client, f"{DATA}/imports/{(await response.json())['id']}")
        assert statuses["good"]["result"] == {"items": 5} and statuses["good"]["progress"] == {"items": 5}
        progress = dispatcher.coordination.work_queue.read(DATA_QUEUE, statuses["good"]["id"]).progress
        assert [entry["items"] for entry in progress] == [2, 4, 5]
        # A bad line fails the import for good before it stores an item, also after two full batches of lines.
        errors = {
            "repeated": "b.jsonl line 2: session_id 'u1' is on an earlier line of a.jsonl",
            "bad": "b.jsonl line 2: trajectory must have an ATIF schema_version",
            "broken": "a.jsonl.gz is not UTF-8 text or not complete gzip",
            "empty": "b.jsonl.gz is not UTF-8 text or not complete gzip: it is empty",
        }
        for name, error in errors.items():
            status = statuses[name]
            assert status["state"] == "failed" and status["progress"] is None and error in status["error"], status
            assert dispatcher.coordination.work_queue.read(DATA_QUEUE, status["id"]).attempt_count == 1
        # A conflict with a stored item stops the import, and keeps the batches before it.
        conflict = statuses["conflict"]
        assert conflict["state"] == "failed" and conflict["progress"] == {"items": 2}, conflict
        assert "ItemConflictError" in conflict["error"]
        listing = await (await client.get(DATA, headers=AUTH)).json()
        stored = sorted(item["id"] for item in listing["items"])
        assert stored == ["t1", "t2", "t3", "t4", "t5", "x1", "x2", "x3"]

    served(dispatcher, check)


def test_a_retried_trajectory_import_stores_and_reports_nothing_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two lines fill a batch.
    monkeypatch.setattr(data_transfer, "MAX_IMPORT_BATCH_CHARACTERS", 2 * len(trajectory_lines("t1")) - 1)
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.jsonl").write_bytes(trajectory_lines("t1", "t2", "t3", "t4", "t5"))
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    job = DataImport(dispatcher.data, ArtifactSources.from_setting(()))
    payload = {"owner": "acme", "uri": source.as_uri(), "metadata": {"kind": "trajectory"}}
    try:
        # The test takes the item itself, as two workers one after the other.
        dispatcher.workers.stop()
        dispatcher.coordination.work_queue.append(NewWork(DATA_QUEUE, "import-1", "acme", DATA_IMPORT_KIND, payload))
        for worker_id in ("w1", "w2"):
            item = dispatcher.coordination.work_queue.take(DATA_QUEUE, worker_id, [DATA_IMPORT_KIND])
            assert item is not None and job.run(item) == ItemCount(5)
            dispatcher.coordination.work_queue.give_back(DATA_QUEUE, item.id, worker_id)
        progress = dispatcher.coordination.work_queue.read(DATA_QUEUE, "import-1").progress
        assert [entry["items"] for entry in progress] == [2, 4, 5]
    finally:
        dispatcher.close()


def test_an_item_archive_downloads_with_the_token_or_with_a_signed_url_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_800_000_000
    monkeypatch.setattr("reef.core.http.auth.time", SimpleNamespace(time=lambda: now))

    async def check(client: TestClient) -> None:
        nonlocal now
        assert (await upload_trajectories(client, AUTH, "t1", scenario=None, base=DATA)).status == 201
        archive = f"{DATA}/t1/archive"
        assert json.loads(await (await client.get(archive, headers=AUTH)).read()) == atif("t1")
        assert (await client.get(archive)).status == 401

        signed = await (await client.get(f"{archive}?signed=1&expires_in=60", headers=AUTH)).json()
        assert signed["expires_at"] == now + 60
        response = await client.get(signed["url"])
        assert response.status == 200 and json.loads(await response.read()) == atif("t1")
        # The signature opens that download alone, and only until it expires.
        assert (await client.get(signed["url"].replace("/t1/", "/t2/"))).status == 401
        extended = signed["url"].replace(f"expires={now + 60}", f"expires={now + 120}")
        assert (await client.get(extended)).status == 401
        assert (await client.get(f"{archive}?signed=1&expires_in=0", headers=AUTH)).status == 400
        now += 61
        assert (await client.get(signed["url"])).status == 401

    served(dispatcher_for(tmp_path, live=upload_live()), check)


def test_an_artifacts_files_list_and_download_and_the_jobs_of_a_scenario_read_from_the_queue(tmp_path: Path) -> None:
    # The root snapshot that each scenario starts with holds one file.
    dispatcher = dispatcher_for(tmp_path, live=upload_live(start=DefaultStart(files={"model.txt": "w0"})))
    dispatcher.coordination.work_queue.append(queued_job("job-1", "s"))

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status == 201
        artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
        artifact_id = artifacts["artifacts"][0]["artifact_id"]
        files_route = f"/reef/scenarios/s/artifacts/{artifact_id}/files"
        listing = await (await client.get(files_route, headers=AUTH)).json()
        paths = [entry["path"] for entry in listing["files"]]
        assert paths and all(entry["bytes"] >= 0 for entry in listing["files"])
        # The in-memory repository signs no URLs, so data serves the files itself.
        assert all(entry["url"] is None and entry["url_expires_at"] is None for entry in listing["files"])
        signed = await (await client.get(f"{files_route}?path={paths[0]}&signed=1", headers=AUTH)).json()
        downloaded = await client.get(signed["url"])
        assert downloaded.status == 200
        assert (await client.get(f"{files_route}?path=missing", headers=AUTH)).status == 404
        # The signature covers what the download reads, the component too.
        named = await (
            await client.get(f"{files_route}?path={paths[0]}&component=weights&signed=1", headers=AUTH)
        ).json()
        assert "component=weights" in named["url"]
        assert (await client.get(named["url"].replace("component=weights", "component=other"))).status == 401

        jobs = await (await client.get("/reef/scenarios/s/jobs", headers=AUTH)).json()
        assert [(job["id"], job["state"]) for job in jobs["jobs"]] == [("job-1", "queued")]
        (job,) = jobs["jobs"]
        assert (job["parameters"], job["sample_count"], job["sample_kind"], job["request"]) == (
            {"lr": 1e-5},
            0,
            None,
            None,
        )
        assert job["created_at"].endswith("+00:00") and (job["started_at"], job["ended_at"]) == (None, None)
        # The deployment has no experiment tracker, so no run records the job.
        assert job["experiment"] is None
        assert (await client.get("/reef/scenarios/nothing/jobs", headers=AUTH)).status == 404

    served(dispatcher, check)


@pytest.mark.skipif(os.name == "nt", reason="cross-process checkout locks use flock")
def test_download_retains_the_checkout_until_aiohttp_opens_the_file(tmp_path, monkeypatch):
    from reef.artifact.git_lfs_cache import pin_checkout

    entry = tmp_path / ("a" * 40)
    entry.mkdir()
    (entry / "model").write_bytes(b"weights")
    monkeypatch.setattr("reef.control.operations.scenario_files.artifact_directory", lambda *args: pin_checkout(entry))
    prepare = web.FileResponse.prepare

    async def delayed(response, request):
        # Between returning the response and opening the download, other readers evict cold snapshots.
        await asyncio.sleep(0)
        for revision in ("b", "c"):
            newer = tmp_path / (revision * 40)
            newer.mkdir()
            pin_checkout(newer)
        return await prepare(response, request)

    monkeypatch.setattr(web.FileResponse, "prepare", delayed)

    async def check(client: TestClient) -> None:
        response = await client.get("/reef/scenarios/s/artifacts/id/files?path=model", headers=AUTH)
        assert response.status == 200 and await response.read() == b"weights"

    served(dispatcher_for(tmp_path, live=upload_live()), check)


def test_a_base_root_lists_and_downloads_its_base_file(tmp_path: Path) -> None:
    base = BaseRoot({"model": "/models/qwen", "lora_rank": "8"})
    dispatcher = dispatcher_for(tmp_path, live=upload_live(start=DefaultStart(files={BASE_FILE: base.to_text()})))

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status == 201
        artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
        (creation,) = artifacts["artifacts"]
        assert creation["operation"] == "creation" and creation["source"]["kind"] == "default"
        files_route = f"/reef/scenarios/s/artifacts/{creation['artifact_id']}/files"
        listing = await (await client.get(files_route, headers=AUTH)).json()
        assert [(entry["path"], entry["bytes"]) for entry in listing["files"]] == [(BASE_FILE, len(base.to_text()))]
        downloaded = await client.get(f"{files_route}?path={BASE_FILE}", headers=AUTH)
        assert downloaded.status == 200
        assert BaseRoot.from_bytes(await downloaded.read()) == base

    served(dispatcher, check)


class SigningBackend(InMemoryRepositoryBackend):
    """An in-memory repository that signs a URL for each file of a snapshot, as an object store does."""

    #: Seconds that pass between the call and the signature, as with a slow object store.
    signing_delay_seconds = 0

    def file_downloads(self, ref: SnapshotRef, expires_in_seconds: int) -> tuple[FileDownload, ...]:
        files = DirectoryFiles(self.materialize(ref).local_path)
        expires_at = int(time.time()) + self.signing_delay_seconds + expires_in_seconds
        return tuple(
            FileDownload(path, files.file(path).stat().st_size, f"https://store.example/{path}", expires_at)
            for path in files.paths()
        )


def test_an_artifacts_file_list_gives_the_repositorys_urls_without_materializing_the_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = SigningBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(
        tmp_path, live=upload_live(start=DefaultStart(files={"model.txt": "w0"})), factory=factory
    )

    def materialized(*args: object) -> None:
        raise AssertionError("the file list materialized the artifact")

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status == 201
        artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
        files_route = f"/reef/scenarios/s/artifacts/{artifacts['artifacts'][0]['artifact_id']}/files"
        monkeypatch.setattr("reef.control.operations.scenario_files.artifact_directory", materialized)
        before = int(time.time())
        listing = await (await client.get(f"{files_route}?expires_in=600", headers=AUTH)).json()
        assert [(entry["path"], entry["bytes"], entry["url"]) for entry in listing["files"]] == [
            ("model.txt", 2, "https://store.example/model.txt")
        ]
        assert before + 600 <= listing["files"][0]["url_expires_at"] <= int(time.time()) + 600
        assert (await client.get(f"{files_route}?expires_in=0", headers=AUTH)).status == 400

    served(dispatcher, check)


#: A model of many shards beside a harness of two files.
SHARDS = {f"model-{index:03}.safetensors": "weights" for index in range(128)}
TREE = {"rules.md": "be brief", "skills/a.md": "skill"}


def sharded_live(*components: str) -> LiveObjects:
    """A deployment that serves ``components`` of a ``SHARDS`` model and a ``TREE`` harness, which no job trains."""
    weights = DeclaredFacts(ComponentSpec(), DefaultStart(files=SHARDS), name="weights")
    harness = DeclaredFacts(ComponentSpec(kind="harness"), DefaultStart(files=TREE), name="harness")
    return LiveObjects(
        runtime=StubInferenceRuntime(),
        training=weights if "weights" in components else None,
        harness=harness if "harness" in components else None,
    )


async def files_route_of(client: TestClient, component: str) -> str:
    """The files route of the one artifact of ``component`` in the scenario ``s``, without its query."""
    listing = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
    (artifact_id,) = [row["artifact_id"] for row in listing["artifacts"] if row["component"] == component]
    return f"/reef/scenarios/s/artifacts/{artifact_id}/files"


def test_a_file_of_one_component_is_listed_and_downloaded_without_the_other_files(tmp_path: Path) -> None:
    signed: list[str] = []
    fetched: list[tuple[str | None, tuple[str, ...]]] = []

    class SelectingBackend(SigningBackend):
        """Signs and fetches only the files that it is asked for, as an object store can, and counts them."""

        def file_downloads(self, ref: SnapshotRef, expires_in_seconds: int) -> tuple[FileDownload, ...]:
            raise AssertionError("the file list signed the whole snapshot")

        def component_downloads(
            self, ref: SnapshotRef, prefix: str, expires_in_seconds: int
        ) -> tuple[FileDownload, ...]:
            files = DirectoryFiles(self.materialize(ref).local_path)
            selected = [path for path in files.paths() if path.startswith(prefix)]
            signed.extend(selected)
            expires_at = int(time.time()) + expires_in_seconds
            return tuple(
                FileDownload(path, files.file(path).stat().st_size, f"https://store.example/{path}", expires_at)
                for path in selected
            )

        def materialize_component_files(
            self, ref: SnapshotRef, name: str | None, paths: tuple[str, ...] | None
        ) -> Artifact:
            whole = super().materialize_component_files(ref, name, paths)
            if paths is None:
                return whole
            fetched.append((name, paths))
            directory = Path(tempfile.mkdtemp(dir=tmp_path))
            for path in paths:
                if (whole.local_path / path).is_file():
                    (directory / path).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(whole.local_path / path, directory / path)
            return Artifact(whole.ref, None, local_path=directory, metadata=whole.metadata)

    dispatcher = dispatcher_for(
        tmp_path,
        live=sharded_live("weights", "harness"),
        factory=SelectingBackend.factory(directory=tmp_path / "repository"),
    )

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status == 201
        route = f"{await files_route_of(client, 'harness')}?component=harness"
        listing = await (await client.get(route, headers=AUTH)).json()
        assert [(entry["path"], entry["url"]) for entry in listing["files"]] == [
            (path, f"https://store.example/harness/{path}") for path in TREE
        ]
        assert signed == ["harness/rules.md", "harness/skills/a.md"]
        assert fetched == []

        downloaded = await client.get(f"{route}&path=skills/a.md", headers=AUTH)
        assert (downloaded.status, await downloaded.read()) == (200, b"skill")
        assert fetched == [("harness", ("skills/a.md",))]
        assert (await client.get(f"{route}&path=missing", headers=AUTH)).status == 404
        # A directory is not a file.
        assert (await client.get(f"{route}&path=skills", headers=AUTH)).status == 404
        fetched.clear()
        # No file of an artifact has such a path, so the backend is not asked for it.
        for path in ("../weights/model-000.safetensors", "/rules.md", "./rules.md", "skills//a.md", "."):
            refused = await client.get(f"{route}&path={path}", headers=AUTH)
            assert (refused.status, (await refused.json())["error"]["code"]) == (404, "artifact_not_found"), path
        refused = await client.get(f"{route}&path=a%00b", headers=AUTH)
        assert (refused.status, (await refused.json())["error"]["code"]) == (400, "invalid_request")
        assert fetched == []

    served(dispatcher, check)


def test_a_backend_that_only_signs_whole_snapshots_lists_the_files_of_one_component(tmp_path: Path) -> None:
    factory = SigningBackend.factory(directory=tmp_path / "repository")

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status == 201
        route = f"{await files_route_of(client, 'harness')}?component=harness"
        listing = await (await client.get(route, headers=AUTH)).json()
        assert [(entry["path"], entry["url"]) for entry in listing["files"]] == [
            (path, f"https://store.example/harness/{path}") for path in TREE
        ]
        downloaded = await client.get(f"{route}&path=rules.md", headers=AUTH)
        assert (downloaded.status, await downloaded.read()) == (200, b"be brief")

    served(dispatcher_for(tmp_path, live=sharded_live("weights", "harness"), factory=factory), check)


def test_non_admin_custom_caller_gets_artifact_file_metadata_without_backend_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RoleAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            del route, target
            user = request.headers.get("x-user", "")
            if user in ("download", "reader", "root"):
                return Caller(principal=user, admin=user == "root")
            raise RequestStatusError("login required", code="unauthenticated", status=401)

    factory = SigningBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(
        tmp_path, live=upload_live(start=DefaultStart(files={"model.txt": "w0"})), factory=factory
    )

    async def run() -> None:
        app = create_app(dispatcher, tokens=TOKEN, authorizer=RoleAuthorizer())
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/reef/scenarios", headers={"x-user": "root"}, json={"name": "s"})).status == 201
            artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers={"x-user": "root"})).json()
            files_route = f"/reef/scenarios/s/artifacts/{artifacts['artifacts'][0]['artifact_id']}/files"
            before = int(time.time())
            admin_response = await client.get(f"{files_route}?expires_in=600", headers={"x-user": "root"})
            assert admin_response.status == 200
            assert admin_response.headers["Cache-Control"] == "no-store"
            admin_listing = await admin_response.json()
            assert [(entry["path"], entry["bytes"], entry["url"]) for entry in admin_listing["files"]] == [
                ("model.txt", 2, "https://store.example/model.txt")
            ]
            assert before + 600 <= admin_listing["files"][0]["url_expires_at"] <= int(time.time()) + 600

            # An admin-issued signed listing URL keeps backend-signed file URLs for its recipient.
            issued = await client.get(f"{files_route}?expires_in=600&signed=1", headers={"x-user": "root"})
            assert issued.status == 200
            issued_answer = await issued.json()
            signed_url, signed_until = issued_answer["url"], issued_answer["expires_at"]
            signed_response = await client.get(signed_url)
            assert signed_response.status == 200
            assert signed_response.headers["Cache-Control"] == "no-store"
            signed_listing = await signed_response.json()
            assert [(entry["path"], entry["bytes"], entry["url"]) for entry in signed_listing["files"]] == [
                ("model.txt", 2, "https://store.example/model.txt")
            ]
            # The backend URLs end when the signed link ends, also when the holder appends an unsigned expires_in.
            assert signed_until - 1 <= signed_listing["files"][0]["url_expires_at"] <= signed_until
            stretched = await (await client.get(f"{signed_url}&expires_in=86400")).json()
            assert signed_until - 1 <= stretched["files"][0]["url_expires_at"] <= signed_until
            # A backend whose clock passes one second boundary before it signs still gives the URL.
            monkeypatch.setattr(SigningBackend, "signing_delay_seconds", 1)
            crossed = await (await client.get(signed_url)).json()
            assert crossed["files"][0]["url"] == "https://store.example/model.txt"
            # A URL that the backend signs too late to end with the signed link is withheld.
            monkeypatch.setattr(SigningBackend, "signing_delay_seconds", 5)
            late = await (await client.get(signed_url)).json()
            assert late["files"] == [{"path": "model.txt", "bytes": 2, "url": None, "url_expires_at": None}]
            monkeypatch.setattr(SigningBackend, "signing_delay_seconds", 0)

            for user in ("reader", "download"):
                reader_response = await client.get(f"{files_route}?expires_in=600", headers={"x-user": user})
                assert reader_response.status == 200
                assert reader_response.headers["Cache-Control"] == "no-store"
                reader_listing = await reader_response.json()
                assert reader_listing["files"] == [
                    {"path": "model.txt", "bytes": 2, "url": None, "url_expires_at": None}
                ]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_a_client_cancels_a_training_job_of_its_scenario_and_an_ended_job_stays_as_it_is(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    dispatcher.coordination.work_queue.append(queued_job("job-1", "s"))
    dispatcher.coordination.work_queue.append(queued_job("job-t", "t"))

    async def check(client: TestClient) -> None:
        for name in ("s", "t"):
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status == 201
        cancel = "/reef/scenarios/s/jobs/job-1/cancel"
        answer = await (await client.post(cancel, headers=AUTH)).json()
        assert answer["scenario"] == "s"
        assert (answer["job"]["state"], answer["job"]["error"]) == ("failed", REQUEST_CANCELLED_ERROR)
        # A job that never ran has no start; the cancel ended it.
        assert answer["job"]["started_at"] is None and answer["job"]["ended_at"] is not None
        # The cancel is idempotent: the job ended, so a second cancel changes nothing.
        again = await (await client.post(cancel, headers=AUTH)).json()
        assert again["job"] == answer["job"]
        jobs = await (await client.get("/reef/scenarios/s/jobs", headers=AUTH)).json()
        assert [job["state"] for job in jobs["jobs"]] == ["failed"]
        # A job of another scenario, an unknown job and an unknown scenario are not found.
        assert (await client.post("/reef/scenarios/s/jobs/job-t/cancel", headers=AUTH)).status == 404
        assert (await client.post("/reef/scenarios/s/jobs/missing/cancel", headers=AUTH)).status == 404
        assert (await client.post("/reef/scenarios/nothing/jobs/job-1/cancel", headers=AUTH)).status == 404
        assert dispatcher.coordination.work_queue.read(JOBS_QUEUE, "job-t").state == "queued"

    served(dispatcher, check)


def test_a_client_reads_a_single_training_job_of_its_scenario(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    dispatcher.coordination.work_queue.append(queued_job("job-1", "s"))
    dispatcher.coordination.work_queue.append(queued_job("job-t", "t"))

    async def check(client: TestClient) -> None:
        for name in ("s", "t"):
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status == 201
        response = await client.get("/reef/scenarios/s/jobs/job-1", headers=AUTH)
        assert response.status == 200
        assert response.headers["Cache-Control"] == "no-store"
        expected = job_json(dispatcher.coordination.work_queue.read(JOBS_QUEUE, "job-1"))
        assert await response.json() == expected
        for path, code in (
            ("/reef/scenarios/nothing/jobs/job-1", "scenario_not_found"),
            ("/reef/scenarios/s/jobs/missing", "not_found"),
            ("/reef/scenarios/s/jobs/job-t", "not_found"),
        ):
            missing = await client.get(path, headers=AUTH)
            assert missing.status == 404, path
            body = await missing.json()
            assert body["error"]["code"] == code
            assert body["error"]["retryable"] is False
            assert body["request_id"]

    served(dispatcher, check)


def test_a_listing_with_a_byte_limit_pages_to_the_last_item(tmp_path: Path) -> None:
    async def check(client: TestClient) -> None:
        assert (await upload_trajectories(client, AUTH, "t1", "t2", "t3", scenario=None, base=DATA)).status == 201
        size = len(json.dumps(atif("t1"), separators=(",", ":")))
        listing = f"{DATA}?kind=trajectory&content=1&max_bytes={2 * size}"
        first = await (await client.get(listing, headers=AUTH)).json()
        assert [item["content"] for item in first["items"]] == [atif("t1"), atif("t2")]
        last = await (await client.get(f"{listing}&after={first['next']}", headers=AUTH)).json()
        assert ([item["id"] for item in last["items"]], last["next"]) == (["t3"], None)

        for refused in (
            "kind=trajectory&content=1&max_bytes=0",
            "kind=trajectory&content=1&max_bytes=x",
            "kind=trajectory&max_bytes=10",
            "kind=record&content=1&max_bytes=10",
            "content=1&max_bytes=10",
        ):
            assert (await client.get(f"{DATA}?{refused}", headers=AUTH)).status == 400, refused

    served(dispatcher_for(tmp_path, live=upload_live()), check)


@settings(max_examples=12, deadline=None)
@given(
    st.lists(
        st.text(st.characters(exclude_characters="/\0", exclude_categories=["Cs"]), max_size=80).map("i{}".format),
        min_size=1,
        max_size=5,
        unique=True,
    )
)
@example(['i say "hi"', "i two\nlines", "i\r\nX-Injected: 1", "i\u00e9\\", "i" * 300, "i" + "\u6f22" * 300])
def test_each_stored_item_reads_downloads_and_deletes_by_its_id(item_ids: list[str]) -> None:
    answers: list[tuple[str, list[int], str | None, set[str]]] = []

    async def check(client: TestClient) -> None:
        lines = {"Content-Type": "application/x-ndjson", **AUTH}
        body = "\n".join(json.dumps(atif(item_id)) for item_id in item_ids)
        assert (await client.post(f"{DATA}/trajectories", headers=lines, data=body)).status == 201
        for item_id in item_ids:
            item = URL(f"{DATA}/{quote(item_id, safe='')}", encoded=True)
            archive = URL(f"{item}/archive", encoded=True)
            read = await client.get(item, headers=AUTH)
            head = await client.head(archive, headers=AUTH)
            download = await client.get(archive, headers=AUTH)
            stored = await read.json()
            assert (stored["id"], stored["content"], await download.json()) == (item_id, atif(item_id), atif(item_id))
            name = content_disposition_filename(parse_content_disposition(download.headers["Content-Disposition"])[1])
            deleted = await client.delete(item, headers=AUTH)
            statuses = [response.status for response in (read, head, download, deleted)]
            answers.append((item_id, statuses, name, set(download.headers)))

    with TemporaryDirectory() as directory:
        served(dispatcher_for(Path(directory), live=upload_live()), check)
    for item_id, statuses, name, headers in answers:
        assert statuses == [200] * 4 and "X-Injected" not in headers, item_id
        # A file system takes the name, and it is the ID's unless that is too long.
        assert name is not None and len(name.encode()) <= 255 and name.endswith(".json"), item_id
        stem = name.removesuffix(".json")
        assert item_id == stem or (item_id.startswith(stem) and len(f"{item_id}.json".encode()) > 255), item_id
    assert len(answers) == len(item_ids)


def test_the_name_of_a_long_task_archive_keeps_its_whole_extension() -> None:
    for name, kept in (("t" * 249, "t" * 248), ("t" * 248, "t" * 248)):
        assert attachment_header(f"{name}.tar.gz")["Content-Disposition"] == f'attachment; filename="{kept}.tar.gz"'
