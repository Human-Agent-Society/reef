"""Tests for atomic and idempotent ``file://`` export retries (#3176)."""

from __future__ import annotations

import errno
import gzip
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from reef.control.data_access import DataAccess
from reef.control.operations.data_transfer import (
    EXPORT_HEADER,
    ArchiveWriters,
    FileWriter,
    add_bytes,
    start_transfer,
    transfer_status,
)
from reef.data.worker import DataExport, DataWorker
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.store import coordination_on
from reef.storage.sql.data.store import SQLiteDataStore

TRAJECTORY = {
    "schema_version": "ATIF-v1.4",
    "session_id": "t1",
    "agent": {"name": "a", "version": "1"},
    "steps": [{"step_id": 1, "source": "user", "message": "hello"}],
}


def opened_data(work: Path, *, lease_seconds: float = 1.0) -> DataAccess:
    queue = coordination_on(SQLiteCoordinationDatabase(work / "queue"), lease_seconds=lease_seconds).work_queue
    return DataAccess(SQLiteDataStore(work / "data", LocalTaskFileStore(work / "tasks")), queue, None)


def wait_for_transfer(data: DataAccess, transfer_id: str, *, timeout_seconds: float = 30.0) -> dict[str, Any]:
    worker = DataWorker(data.queue, [DataExport(data, ArchiveWriters())], worker_id="healthy-worker")
    deadline = time.monotonic() + timeout_seconds
    while (status := transfer_status(data, "acme", "exports", transfer_id))["state"] not in ("finished", "failed"):
        assert time.monotonic() < deadline, status
        worker.run_once()
        time.sleep(0.05)
    return status


def write_sample_archive(path: Path, *, export_id: str | None = None, payload: bytes = b'{"id":"t1"}\n') -> None:
    with (
        tarfile.open(path, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={EXPORT_HEADER: export_id})
        if export_id is not None
        else tarfile.open(path, "w:gz")
    ) as tar:
        add_bytes(tar, "items/0.json", payload)
        add_bytes(tar, "manifest.jsonl", payload)


def leftover_temp_files(directory: Path) -> list[Path]:
    return [entry for entry in directory.iterdir() if entry.name.endswith(".tmp")]


def test_file_export_retries_after_mid_write_enospc_without_leaving_partial_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = opened_data(tmp_path)
    data.require_store().create("acme", [NewItem("t1", TRAJECTORY, {"kind": "trajectory"})])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "export.tar.gz"
    transfer_id = str(start_transfer(data, "acme", "exports", {"uri": target.as_uri()})["id"])

    real_named_temp = tempfile.NamedTemporaryFile
    failures: list[int] = []

    class FullDiskFile:
        """Wraps a staging temp file to fail the first write with ``ENOSPC`` after writing partial bytes."""

        def __init__(self, wrapped: Any) -> None:
            self.wrapped = wrapped
            self.name = wrapped.name

        def __enter__(self) -> FullDiskFile:
            return self

        def __exit__(self, *args: object) -> None:
            self.wrapped.close()

        def write(self, chunk: bytes) -> int:
            self.wrapped.write(chunk[:100])
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self) -> None:
            self.wrapped.flush()

        def fileno(self) -> int:
            return self.wrapped.fileno()

    def fail_once(*args: Any, **kwargs: Any) -> Any:
        handle = real_named_temp(*args, **kwargs)
        if kwargs.get("dir") == out_dir and not failures:
            failures.append(1)
            return FullDiskFile(handle)
        return handle

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", fail_once)
    failing_worker = DataWorker(data.queue, [DataExport(data, ArchiveWriters())], worker_id="failing-worker")
    assert failing_worker.run_once()
    assert failures == [1]
    assert not target.exists()
    assert leftover_temp_files(out_dir) == []

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", real_named_temp)
    status = wait_for_transfer(data, transfer_id)
    assert status["state"] == "finished", status
    assert status["result"]["items"] == 1
    assert leftover_temp_files(out_dir) == []
    with tarfile.open(target, "r:gz") as tar:
        assert tar.pax_headers.get(EXPORT_HEADER) == transfer_id
        manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
        assert [entry["id"] for entry in manifest] == ["t1"]
        assert json.loads(tar.extractfile(manifest[0]["path"]).read()) == TRAJECTORY


def test_file_export_retries_idempotently_after_worker_killed_post_write_across_clock_tick(tmp_path: Path) -> None:
    data = opened_data(tmp_path)
    task_dir = tmp_path / "task-a"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text('[metadata]\nname = "task-a"\n', encoding="utf-8")
    data.require_store().create(
        "acme",
        [
            NewItem("t1", TRAJECTORY, {"kind": "trajectory"}),
            NewItem("task-a", task_dir, {"kind": "task"}),
        ],
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "export.tar.gz"
    transfer_id = str(start_transfer(data, "acme", "exports", {"uri": target.as_uri()})["id"])

    kill_script = textwrap.dedent(
        """
        import logging, os, signal
        from pathlib import Path
        from reef.control.data_access import DataAccess
        from reef.control.operations.data_transfer import ArchiveWriters
        from reef.data.worker import DataExport, DataWorker
        from reef.storage.data.local_tasks import LocalTaskFileStore
        from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
        from reef.storage.sql.coordination.store import coordination_on
        from reef.storage.sql.data.store import SQLiteDataStore

        logging.disable(logging.CRITICAL)
        work = Path(os.environ["REEF_TEST_WORK"])

        class KilledBeforeReport(DataWorker):
            def finish_item(self, item, result):
                os.kill(os.getpid(), signal.SIGKILL)

        queue = coordination_on(SQLiteCoordinationDatabase(work / "queue"), lease_seconds=1.0).work_queue
        data = DataAccess(SQLiteDataStore(work / "data", LocalTaskFileStore(work / "tasks")), queue, None)
        KilledBeforeReport(queue, [DataExport(data, ArchiveWriters())], worker_id="killed-worker").run_once()
        """
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "REEF_TEST_WORK": str(tmp_path),
    }
    killed = subprocess.run([sys.executable, "-c", kill_script], env=env, check=False)
    assert killed.returncode == -signal.SIGKILL
    assert target.is_file() and target.stat().st_size > 0
    original_inode = target.stat().st_ino
    assert leftover_temp_files(out_dir) == []

    # Advance past both the 1 s lease and the wall-clock second so gzip writes a different mtime header on retry.
    time.sleep(1.15)
    status = wait_for_transfer(data, transfer_id)
    assert status["state"] == "finished", status
    assert status["result"]["items"] == 2
    assert target.stat().st_ino == original_inode
    assert leftover_temp_files(out_dir) == []
    with tarfile.open(target, "r:gz") as tar:
        assert tar.pax_headers.get(EXPORT_HEADER) == transfer_id
        manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
        by_id = {entry["id"]: entry for entry in manifest}
        assert sorted(by_id) == ["t1", "task-a"]
        assert json.loads(tar.extractfile(by_id["t1"]["path"]).read()) == TRAJECTORY
        assert f"{by_id['task-a']['path']}/task.toml" in tar.getnames()


def test_distinct_exports_of_same_items_in_same_second_refuse_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pin gzip's timestamp so both distinct exports get the exact same gzip header mtime deterministically.
    monkeypatch.setattr(gzip.time, "time", lambda: 1_800_000_000.0)
    data = opened_data(tmp_path)
    data.require_store().create("acme", [NewItem("t1", TRAJECTORY, {"kind": "trajectory"})])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "export.tar.gz"

    first_id = str(start_transfer(data, "acme", "exports", {"uri": target.as_uri()})["id"])
    assert wait_for_transfer(data, first_id)["state"] == "finished"
    first_bytes = target.read_bytes()

    second_id = str(start_transfer(data, "acme", "exports", {"uri": target.as_uri()})["id"])
    second_status = wait_for_transfer(data, second_id)
    assert second_status["state"] == "failed", second_status
    assert "FileExistsError" in str(second_status["error"])
    assert target.read_bytes() == first_bytes
    assert leftover_temp_files(out_dir) == []
    with tarfile.open(target, "r:gz") as tar:
        assert tar.pax_headers.get(EXPORT_HEADER) == first_id


@pytest.mark.parametrize(
    "case",
    [
        "unrelated_bytes",
        "missing_header",
        "empty_header",
        "mismatched_header",
        "truncated_mid_stream",
        "truncated_trailer",
        "symlink_to_matching",
        "directory",
    ],
)
def test_file_writer_refuses_invalid_or_unrelated_existing_target(tmp_path: Path, case: str) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id="data_export:expected")
    target = out_dir / "target.tar.gz"
    expected_bytes: bytes | None = None

    if case == "unrelated_bytes":
        expected_bytes = b"unrelated existing file"
        target.write_bytes(expected_bytes)
    elif case == "missing_header":
        write_sample_archive(target, export_id=None)
        expected_bytes = target.read_bytes()
    elif case == "empty_header":
        write_sample_archive(target, export_id="")
        expected_bytes = target.read_bytes()
    elif case == "mismatched_header":
        write_sample_archive(target, export_id="data_export:other")
        expected_bytes = target.read_bytes()
    elif case == "truncated_mid_stream":
        raw = archive.read_bytes()
        expected_bytes = raw[: len(raw) // 2]
        target.write_bytes(expected_bytes)
    elif case == "truncated_trailer":
        expected_bytes = archive.read_bytes()[:-1]
        target.write_bytes(expected_bytes)
    elif case == "symlink_to_matching":
        real = tmp_path / "real.tar.gz"
        real.write_bytes(archive.read_bytes())
        target.symlink_to(real)
    elif case == "directory":
        target.mkdir()

    with pytest.raises(FileExistsError):
        writer.write(target.as_uri(), archive)

    assert leftover_temp_files(out_dir) == []
    if case == "symlink_to_matching":
        assert target.is_symlink()
    elif case == "directory":
        assert target.is_dir()
    else:
        assert target.read_bytes() == expected_bytes


def test_file_writer_refuses_matching_bytes_without_header_and_truncated_source(tmp_path: Path) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    no_header = tmp_path / "no-header.tar.gz"
    write_sample_archive(no_header, export_id=None)
    existing = out_dir / "existing.tar.gz"
    existing.write_bytes(no_header.read_bytes())
    with pytest.raises(FileExistsError):
        writer.write(existing.as_uri(), no_header)
    assert leftover_temp_files(out_dir) == []

    good = tmp_path / "good.tar.gz"
    write_sample_archive(good, export_id="data_export:expected")
    matching = out_dir / "matching.tar.gz"
    matching.write_bytes(good.read_bytes())
    truncated_source = tmp_path / "truncated.tar.gz"
    truncated_source.write_bytes(good.read_bytes()[:-1])
    with pytest.raises(FileExistsError):
        writer.write(matching.as_uri(), truncated_source)
    assert leftover_temp_files(out_dir) == []
