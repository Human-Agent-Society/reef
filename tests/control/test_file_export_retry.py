"""Tests for atomic and idempotent ``file://`` export retries (#3176)."""

from __future__ import annotations

import errno
import gzip
import json
import os
import signal
import stat
import subprocess
import sys
import tarfile
import textwrap
import time
from pathlib import Path
from typing import IO, Any

import pytest

from reef.control.data_access import DataAccess
from reef.control.operations import file_export
from reef.control.operations.data_transfer import (
    EXPORT_HEADER,
    ArchiveWriters,
    FileWriter,
    add_bytes,
    run_export,
    start_transfer,
    transfer_status,
)
from reef.control.operations.file_export import export_archive_info, export_staging_path
from reef.core.work.data import DATA_QUEUE, DataExportRequest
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
    worker = DataWorker(data.queue, [DataExport(data, ArchiveWriters())], worker_id="healthy-worker", slots=1)
    deadline = time.monotonic() + timeout_seconds
    while (status := transfer_status(data, "acme", "exports", transfer_id))["state"] not in ("finished", "failed"):
        assert time.monotonic() < deadline, status
        worker.run_once()
        time.sleep(0.05)
    return status


def archive_id(data: DataAccess, transfer_id: str) -> str:
    """The ID that the worker writes into the archive of the export ``transfer_id``."""
    item = data.queue.read(DATA_QUEUE, transfer_id)
    return f"{item.id}:{item.created_sequence}"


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


@pytest.mark.integration
def test_file_export_retries_after_mid_write_enospc_without_leaving_partial_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = opened_data(tmp_path)
    data.require_store().create("acme", [NewItem("t1", TRAJECTORY, {"kind": "trajectory"})])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "export.tar.gz"
    transfer_id = str(start_transfer(data, "acme", "exports", {"uri": target.as_uri()})["id"])

    def run_out_of_space(source: IO[bytes], destination: IO[bytes]) -> None:
        destination.write(source.read(100))
        destination.flush()
        assert os.fstat(destination.fileno()).st_size == 100
        raise OSError(errno.ENOSPC, "No space left on device")

    # With one slot, run_once returns only after the worker reports this attempt.
    with monkeypatch.context() as patch:
        patch.setattr(file_export, "copy_and_sync", run_out_of_space)
        worker = DataWorker(data.queue, [DataExport(data, ArchiveWriters())], worker_id="failing-worker", slots=1)
        assert worker.run_once()
    failed = transfer_status(data, "acme", "exports", transfer_id)
    assert failed["state"] == "queued" and "No space left on device" in str(failed["error"]), failed
    assert not target.exists()
    assert leftover_temp_files(out_dir) == []

    status = wait_for_transfer(data, transfer_id)
    assert status["state"] == "finished", status
    assert status["result"]["items"] == 1
    assert leftover_temp_files(out_dir) == []
    with tarfile.open(target, "r:gz") as tar:
        assert tar.pax_headers.get(EXPORT_HEADER) == archive_id(data, transfer_id)
        manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
        assert [entry["id"] for entry in manifest] == ["t1"]
        assert json.loads(tar.extractfile(manifest[0]["path"]).read()) == TRAJECTORY


@pytest.mark.integration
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
        KilledBeforeReport(queue, [DataExport(data, ArchiveWriters())], worker_id="killed-worker", slots=1).run_once()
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
    original_bytes = target.read_bytes()
    assert leftover_temp_files(out_dir) == []

    # Advance past both the 1 s lease and the wall-clock second so gzip writes a different mtime header on retry.
    time.sleep(1.15)
    status = wait_for_transfer(data, transfer_id)
    assert status["state"] == "finished", status
    assert status["result"] == {"items": 2, "bytes": len(original_bytes)}
    assert target.stat().st_ino == original_inode
    assert target.read_bytes() == original_bytes
    assert leftover_temp_files(out_dir) == []
    with tarfile.open(target, "r:gz") as tar:
        assert tar.pax_headers.get(EXPORT_HEADER) == archive_id(data, transfer_id)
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
        assert tar.pax_headers.get(EXPORT_HEADER) == archive_id(data, first_id)


def test_a_key_reused_after_retention_does_not_take_the_archive_of_the_deleted_export(tmp_path: Path) -> None:
    data = opened_data(tmp_path)
    data.require_store().create("acme", [NewItem("t1", TRAJECTORY, {"kind": "trajectory"})])
    target = tmp_path / "export.tar.gz"
    everything = {"uri": target.as_uri()}
    first_id = str(start_transfer(data, "acme", "exports", everything, key="nightly")["id"])
    assert wait_for_transfer(data, first_id)["state"] == "finished"
    first_bytes = target.read_bytes()

    assert data.queue.maintenance.delete_final(finished_before=time.time() + 1) == 1
    tasks_only = {**everything, "kind": "task"}
    assert start_transfer(data, "acme", "exports", tasks_only, key="nightly")["id"] == first_id
    status = wait_for_transfer(data, first_id)
    assert status["state"] == "failed" and "FileExistsError" in str(status["error"]), status
    assert target.read_bytes() == first_bytes


@pytest.mark.parametrize(
    "case",
    [
        "unrelated_bytes",
        "missing_header",
        "empty_header",
        "mismatched_header",
        "truncated_mid_stream",
        "truncated_trailer",
        "missing_manifest",
        "duplicate_manifest",
        "symlink_manifest",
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
    elif case == "missing_manifest":
        with tarfile.open(
            target, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={EXPORT_HEADER: "data_export:expected"}
        ) as tar:
            add_bytes(tar, "items/0.json", b'{"id":"t1"}\n')
        expected_bytes = target.read_bytes()
    elif case == "duplicate_manifest":
        with tarfile.open(
            target, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={EXPORT_HEADER: "data_export:expected"}
        ) as tar:
            add_bytes(tar, "manifest.jsonl", b'{"id":"t1"}\n')
            add_bytes(tar, "manifest.jsonl", b'{"id":"t2"}\n')
        expected_bytes = target.read_bytes()
    elif case == "symlink_manifest":
        with tarfile.open(
            target, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={EXPORT_HEADER: "data_export:expected"}
        ) as tar:
            link = tarfile.TarInfo("manifest.jsonl")
            link.type = tarfile.SYMTYPE
            link.linkname = "items/0.json"
            tar.addfile(link)
            add_bytes(tar, "items/0.json", b'{"id":"t1"}\n')
        expected_bytes = target.read_bytes()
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


def test_file_writer_preserves_umask_permissions_and_handles_long_utf8_filename(tmp_path: Path) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id="data_export:expected")
    name = "😀" * 61 + ".tar.gz"
    assert len(name.encode("utf-8")) == 251
    target = out_dir / name

    previous_umask = os.umask(0o022)
    try:
        writer.write(target.as_uri(), archive)
    finally:
        os.umask(previous_umask)

    assert target.read_bytes() == archive.read_bytes()
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert leftover_temp_files(out_dir) == []


def test_file_writer_falls_back_when_hard_links_unsupported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id="data_export:expected", payload=b'{"id":"t1"}\n{"id":"t2"}\n')

    def no_hard_links(src: object, dst: object) -> None:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", no_hard_links)

    target = out_dir / "export.tar.gz"
    previous_umask = os.umask(0o022)
    try:
        assert writer.write_export(target.as_uri(), archive) is None
    finally:
        os.umask(previous_umask)
    assert target.read_bytes() == archive.read_bytes()
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert leftover_temp_files(out_dir) == []

    # Matching existing target is retained and reports the retained archive's metadata.
    retained_target = out_dir / "retained.tar.gz"
    write_sample_archive(retained_target, export_id="data_export:expected", payload=b'{"id":"t1"}\n')
    retained_bytes = retained_target.read_bytes()
    retained = writer.write_export(retained_target.as_uri(), archive)
    assert retained is not None
    assert retained.items == 1
    assert retained.size_bytes == len(retained_bytes)
    assert retained_target.read_bytes() == retained_bytes
    assert leftover_temp_files(out_dir) == []

    # Mismatched existing target is refused untouched.
    other_target = out_dir / "other.tar.gz"
    write_sample_archive(other_target, export_id="data_export:other")
    other_bytes = other_target.read_bytes()
    with pytest.raises(FileExistsError):
        writer.write_export(other_target.as_uri(), archive)
    assert other_target.read_bytes() == other_bytes
    assert leftover_temp_files(out_dir) == []

    # Copy failure after exclusive creation removes the partial target.
    failed_target = out_dir / "partial.tar.gz"
    real_path_open = Path.open

    class FailingWriter:
        """Wraps a newly created fallback target file to fail mid-copy with ``ENOSPC``."""

        def __init__(self, wrapped: Any) -> None:
            self.wrapped = wrapped

        def __enter__(self) -> FailingWriter:
            return self

        def __exit__(self, *args: object) -> None:
            self.wrapped.close()

        def write(self, chunk: bytes) -> int:
            self.wrapped.write(chunk[:16])
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self) -> None:
            self.wrapped.flush()

        def fileno(self) -> int:
            return self.wrapped.fileno()

    def fail_target_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real_path_open(self, mode, *args, **kwargs)
        if self == failed_target and mode == "xb":
            return FailingWriter(handle)
        return handle

    monkeypatch.setattr(Path, "open", fail_target_open)
    with pytest.raises(OSError) as exc_info:
        writer.write_export(failed_target.as_uri(), archive)
    assert exc_info.value.errno == errno.ENOSPC
    assert not failed_target.exists()
    assert leftover_temp_files(out_dir) == []


def test_file_writer_does_not_fall_back_on_eacces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id="data_export:expected")
    target = out_dir / "export.tar.gz"

    def deny_link(src: object, dst: object) -> None:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "link", deny_link)
    with pytest.raises(PermissionError) as exc_info:
        writer.write_export(target.as_uri(), archive)
    assert exc_info.value.errno == errno.EACCES
    assert not target.exists()
    assert leftover_temp_files(out_dir) == []


def test_retry_reports_retained_archive_metadata_when_selection_grows(tmp_path: Path) -> None:
    data = opened_data(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "export.tar.gz"

    # First exercise a 0-item retained archive to ensure ExportResult(0, size) is not treated as falsy.
    empty_id = str(start_transfer(data, "acme", "exports", {"uri": target.as_uri()})["id"])
    request = DataExportRequest(owner="acme", uri=target.as_uri())
    first_empty = run_export(data, ArchiveWriters(), request, export_id=archive_id(data, empty_id))
    assert first_empty.items == 0
    empty_inode = target.stat().st_ino
    empty_bytes = target.read_bytes()

    data.require_store().create("acme", [NewItem("t1", TRAJECTORY, {"kind": "trajectory"})])
    empty_status = wait_for_transfer(data, empty_id)
    assert empty_status["state"] == "finished", empty_status
    assert empty_status["result"] == {"items": 0, "bytes": len(empty_bytes)}
    assert target.stat().st_ino == empty_inode
    assert target.read_bytes() == empty_bytes

    # Now exercise a 1-item retained archive retried after a second item enters the selection.
    second_target = out_dir / "export-growing.tar.gz"
    transfer_id = str(start_transfer(data, "acme", "exports", {"uri": second_target.as_uri()})["id"])
    first_result = run_export(
        data,
        ArchiveWriters(),
        DataExportRequest(owner="acme", uri=second_target.as_uri()),
        export_id=archive_id(data, transfer_id),
    )
    assert first_result.items == 1
    original_inode = second_target.stat().st_ino
    retained_bytes = second_target.read_bytes()

    second_trajectory = {**TRAJECTORY, "session_id": "t2"}
    data.require_store().create("acme", [NewItem("t2", second_trajectory, {"kind": "trajectory"})])

    status = wait_for_transfer(data, transfer_id)
    assert status["state"] == "finished", status
    assert status["result"] == {"items": 1, "bytes": len(retained_bytes)}
    assert second_target.stat().st_ino == original_inode
    assert second_target.read_bytes() == retained_bytes
    assert leftover_temp_files(out_dir) == []
    with tarfile.open(second_target, "r:gz") as tar:
        manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
        assert [entry["id"] for entry in manifest] == ["t1"]


def test_export_archive_info_counts_large_crlf_and_chunk_boundary_manifests(tmp_path: Path) -> None:
    archive = tmp_path / "manifest-boundary.tar.gz"
    # Place CRLF right across the 1 MiB read boundary, followed by blank lines and a line with no trailing newline.
    first_line = b'{"id":"t1","pad":"' + b"x" * (1024 * 1024 - len(b'{"id":"t1","pad":"') - 3) + b'"}\r'
    manifest = first_line + b'\n\n\r\n{"id":"t2"}\n{"id":"t3"}'
    with tarfile.open(
        archive, "w:gz", format=tarfile.PAX_FORMAT, pax_headers={EXPORT_HEADER: "data_export:boundary"}
    ) as tar:
        add_bytes(tar, "manifest.jsonl", manifest)
    assert export_archive_info(archive) == ("data_export:boundary", 3, archive.stat().st_size)


@pytest.mark.parametrize("hard_links_supported", [True, False])
def test_retained_export_fsyncs_target_before_dir_and_propagates_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hard_links_supported: bool
) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id="data_export:expected", payload=b'{"id":"t1"}\n{"id":"t2"}\n')
    target = out_dir / "retained.tar.gz"
    write_sample_archive(target, export_id="data_export:expected", payload=b'{"id":"t1"}\n')
    target_stat = target.stat()
    retained_bytes = target.read_bytes()

    if not hard_links_supported:

        def no_hard_links(src: object, dst: object) -> None:
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        monkeypatch.setattr(os, "link", no_hard_links)

    real_fsync = os.fsync
    real_fsync_dir = file_export.fsync_dir
    events: list[str] = []

    def record_fsync(fd: int) -> None:
        if os.path.samestat(os.fstat(fd), target_stat):
            events.append("target")
        real_fsync(fd)

    def record_fsync_dir(path: Path) -> None:
        if path == out_dir:
            events.append("dir")
        real_fsync_dir(path)

    monkeypatch.setattr(os, "fsync", record_fsync)
    monkeypatch.setattr(file_export, "fsync_dir", record_fsync_dir)

    result = writer.write_export(target.as_uri(), archive)
    assert result is not None
    assert result.items == 1
    assert result.size_bytes == len(retained_bytes)
    assert events == ["target", "dir"]
    assert target.read_bytes() == retained_bytes

    events.clear()

    def fail_target_fsync(fd: int) -> None:
        if os.path.samestat(os.fstat(fd), target_stat):
            events.append("target-fail")
            raise OSError(errno.EIO, "Input/output error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_target_fsync)
    with pytest.raises(OSError) as exc_info:
        writer.write_export(target.as_uri(), archive)
    assert exc_info.value.errno == errno.EIO
    assert events == ["target-fail"]
    assert target.read_bytes() == retained_bytes
    assert leftover_temp_files(out_dir) == []


def test_fallback_keeps_complete_target_when_fsync_dir_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id="data_export:expected")
    target = out_dir / "export.tar.gz"

    def no_hard_links(src: object, dst: object) -> None:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    def fail_fsync_dir(path: Path) -> None:
        raise OSError(errno.EIO, "Directory sync failed")

    monkeypatch.setattr(os, "link", no_hard_links)
    monkeypatch.setattr(file_export, "fsync_dir", fail_fsync_dir)

    with pytest.raises(OSError) as exc_info:
        writer.write_export(target.as_uri(), archive)
    assert exc_info.value.errno == errno.EIO
    assert target.read_bytes() == archive.read_bytes()
    assert leftover_temp_files(out_dir) == []


def test_retry_reclaims_abandoned_staging_file_before_publication(tmp_path: Path) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    export_id = "data_export:killed-before-link"
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id=export_id, payload=os.urandom(8192))
    target = out_dir / "export.tar.gz"
    stale = export_staging_path(out_dir, export_id)
    assert len(stale.name.encode("utf-8")) == 49
    # Simulate a kill after the global PAX header reached disk but before publication completed.
    stale.write_bytes(archive.read_bytes()[:-1])

    assert writer.write_export(target.as_uri(), archive) is None
    assert target.read_bytes() == archive.read_bytes()
    assert not stale.exists()
    assert leftover_temp_files(out_dir) == []


def test_retry_unlinks_stale_hard_linked_staging_file_without_truncating_target(tmp_path: Path) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    export_id = "data_export:killed-after-link"
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id=export_id, payload=b'{"id":"t1"}\n{"id":"t2"}\n')
    target = out_dir / "export.tar.gz"
    write_sample_archive(target, export_id=export_id, payload=b'{"id":"t1"}\n')
    original_inode = target.stat().st_ino
    original_bytes = target.read_bytes()
    stale = export_staging_path(out_dir, export_id)
    os.link(target, stale)
    assert target.stat().st_nlink == 2

    retained = writer.write_export(target.as_uri(), archive)
    assert retained is not None
    assert retained.items == 1
    assert retained.size_bytes == len(original_bytes)
    assert target.stat().st_ino == original_inode
    assert target.stat().st_nlink == 1
    assert target.read_bytes() == original_bytes
    assert not stale.exists()
    assert leftover_temp_files(out_dir) == []


def test_retry_does_not_touch_active_locked_staging_file_and_cleans_unlocked_on_retained(tmp_path: Path) -> None:
    import fcntl

    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    export_id = "data_export:concurrent"
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id=export_id, payload=os.urandom(8192))
    target = out_dir / "export.tar.gz"
    active = export_staging_path(out_dir, export_id)
    active_bytes = archive.read_bytes()[:-1]
    active.write_bytes(active_bytes)

    fd = os.open(active, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active_inode = os.fstat(fd).st_ino
        assert writer.write_export(target.as_uri(), archive) is None
        assert target.read_bytes() == archive.read_bytes()
        assert active.exists()
        assert active.stat().st_ino == active_inode
        assert active.read_bytes() == active_bytes
        assert leftover_temp_files(out_dir) == [active]

        # Even on a retained-export retry, the locked staging file stays untouched.
        retained = writer.write_export(target.as_uri(), archive)
        assert retained is not None
        assert active.exists()
        assert active.read_bytes() == active_bytes
        assert leftover_temp_files(out_dir) == [active]
    finally:
        os.close(fd)

    # Once the lock is released, a retry reclaims the abandoned owned staging file.
    retained = writer.write_export(target.as_uri(), archive)
    assert retained is not None
    assert not active.exists()
    assert leftover_temp_files(out_dir) == []


def test_flock_enolck_falls_back_in_open_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl

    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    export_id = "data_export:nfs-enolck"
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id=export_id)
    target = out_dir / "export.tar.gz"
    stale = export_staging_path(out_dir, export_id)
    stale_bytes = archive.read_bytes()
    stale.write_bytes(stale_bytes)

    flock_calls = 0

    def raise_enolck(fd: int, operation: int) -> None:
        nonlocal flock_calls
        flock_calls += 1
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", raise_enolck)

    assert writer.write_export(target.as_uri(), archive) is None
    assert flock_calls >= 2
    assert target.read_bytes() == archive.read_bytes()
    assert stale.read_bytes() == stale_bytes

    # Retained-export retry also invokes cleanup_deterministic_staging and tolerates ENOLCK.
    before_retry = flock_calls
    retained = writer.write_export(target.as_uri(), archive)
    assert retained is not None
    assert flock_calls >= before_retry + 2
    assert target.read_bytes() == archive.read_bytes()
    assert stale.read_bytes() == stale_bytes
    assert leftover_temp_files(out_dir) == [stale]


def test_locked_staging_file_is_read_via_fd_without_reopening_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    export_id = "data_export:cifs-mandatory-lock"
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id=export_id, payload=b'{"id":"t1"}\n{"id":"t2"}\n')
    staging = export_staging_path(out_dir, export_id)

    real_open_regular_file = file_export.open_regular_file
    real_path_open = Path.open

    def deny_staging_open_regular(path: Path) -> Any:
        if path == staging:
            raise PermissionError(errno.EACCES, "Permission denied by mandatory lock")
        return real_open_regular_file(path)

    def deny_staging_path_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == staging:
            raise PermissionError(errno.EACCES, "Permission denied by mandatory lock")
        return real_path_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(file_export, "open_regular_file", deny_staging_open_regular)
    monkeypatch.setattr(Path, "open", deny_staging_path_open)

    # Idempotent retry reads expected staging metadata through staging_fd rather than reopening staging.
    retained_target = out_dir / "retained.tar.gz"
    write_sample_archive(retained_target, export_id=export_id, payload=b'{"id":"t1"}\n')
    retained_bytes = retained_target.read_bytes()
    retained = writer.write_export(retained_target.as_uri(), archive)
    assert retained is not None
    assert retained.items == 1
    assert retained.size_bytes == len(retained_bytes)
    assert retained_target.read_bytes() == retained_bytes
    assert leftover_temp_files(out_dir) == []

    # Copy fallback without hard links copies staging bytes through staging_fd rather than reopening staging.
    def no_hard_links(src: object, dst: object) -> None:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", no_hard_links)
    fallback_target = out_dir / "fallback.tar.gz"
    assert writer.write_export(fallback_target.as_uri(), archive) is None
    assert fallback_target.read_bytes() == archive.read_bytes()
    assert leftover_temp_files(out_dir) == []


@pytest.mark.parametrize("foreign_case", ["export_b", "empty", "raw_bytes", "hard_linked_export_b"])
def test_foreign_files_at_staging_path_are_preserved(tmp_path: Path, foreign_case: str) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    export_a = "data_export:owner-a"
    export_b = "data_export:owner-b"
    archive_a = tmp_path / "a.tar.gz"
    archive_b = tmp_path / "b.tar.gz"
    write_sample_archive(archive_a, export_id=export_a, payload=b'{"id":"a"}\n')
    write_sample_archive(archive_b, export_id=export_b, payload=b'{"id":"b"}\n')

    staging_a = export_staging_path(out_dir, export_a)
    other_link = out_dir / "b-link.tar.gz"
    if foreign_case == "export_b":
        assert writer.write_export(staging_a.as_uri(), archive_b) is None
    elif foreign_case == "empty":
        staging_a.write_bytes(b"")
    elif foreign_case == "raw_bytes":
        staging_a.write_bytes(b"unrelated destination bytes")
    elif foreign_case == "hard_linked_export_b":
        assert writer.write_export(other_link.as_uri(), archive_b) is None
        os.link(other_link, staging_a)

    foreign_inode = staging_a.stat().st_ino
    foreign_bytes = staging_a.read_bytes()

    target_a = out_dir / "a.tar.gz"
    assert writer.write_export(target_a.as_uri(), archive_a) is None
    assert target_a.read_bytes() == archive_a.read_bytes()
    assert staging_a.exists()
    assert staging_a.stat().st_ino == foreign_inode
    assert staging_a.read_bytes() == foreign_bytes

    # Direct cleanup_deterministic_staging must also leave unowned files intact.
    file_export.cleanup_deterministic_staging(out_dir, export_a)
    assert staging_a.exists()
    assert staging_a.stat().st_ino == foreign_inode
    assert staging_a.read_bytes() == foreign_bytes
    assert leftover_temp_files(out_dir) == [staging_a]


def test_write_export_preserves_archive_and_target_at_deterministic_staging_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = FileWriter()
    export_id = "data_export:same-as-staging"

    # Case 1: input archive itself sits at the deterministic staging path (and via a hard-link alias).
    input_dir = tmp_path / "input-case"
    input_dir.mkdir()
    archive_at_staging = export_staging_path(input_dir, export_id)
    write_sample_archive(archive_at_staging, export_id=export_id, payload=b'{"id":"t1"}\n')
    archive_inode = archive_at_staging.stat().st_ino
    archive_bytes = archive_at_staging.read_bytes()
    target = input_dir / "export.tar.gz"

    assert writer.write_export(target.as_uri(), archive_at_staging) is None
    assert target.read_bytes() == archive_bytes
    assert archive_at_staging.exists()
    assert archive_at_staging.stat().st_ino == archive_inode
    assert archive_at_staging.read_bytes() == archive_bytes

    alias_archive = tmp_path / "alias.tar.gz"
    os.link(archive_at_staging, alias_archive)
    alias_target = input_dir / "alias-export.tar.gz"
    assert writer.write_export(alias_target.as_uri(), alias_archive) is None
    assert alias_target.read_bytes() == archive_bytes
    assert archive_at_staging.exists()
    assert archive_at_staging.read_bytes() == archive_bytes

    # Case 2: destination target equals the deterministic staging path (fresh, retry, and fallback copy).
    dest_dir = tmp_path / "dest-case"
    dest_dir.mkdir()
    source = tmp_path / "source.tar.gz"
    write_sample_archive(source, export_id=export_id, payload=b'{"id":"t1"}\n')
    source_bytes = source.read_bytes()
    target_at_staging = export_staging_path(dest_dir, export_id)

    assert writer.write_export(target_at_staging.as_uri(), source) is None
    assert target_at_staging.read_bytes() == source_bytes
    dest_inode = target_at_staging.stat().st_ino
    assert leftover_temp_files(dest_dir) == [target_at_staging]

    retained = writer.write_export(target_at_staging.as_uri(), source)
    assert retained is not None
    assert retained.items == 1
    assert retained.size_bytes == len(source_bytes)
    assert target_at_staging.stat().st_ino == dest_inode
    assert target_at_staging.read_bytes() == source_bytes
    assert leftover_temp_files(dest_dir) == [target_at_staging]

    fallback_dir = tmp_path / "fallback-case"
    fallback_dir.mkdir()
    fallback_target = export_staging_path(fallback_dir, export_id)

    def no_hard_links(src: object, dst: object) -> None:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", no_hard_links)
    assert writer.write_export(fallback_target.as_uri(), source) is None
    assert fallback_target.read_bytes() == source_bytes
    assert leftover_temp_files(fallback_dir) == [fallback_target]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX non-root directory permission check")
def test_write_export_requires_directory_read_permission_before_publishing(tmp_path: Path) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "write-only"
    out_dir.mkdir()
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id="data_export:dir-perm")
    target = out_dir / "export.tar.gz"

    out_dir.chmod(0o333)
    try:
        with pytest.raises(PermissionError):
            writer.write_export(target.as_uri(), archive)
    finally:
        out_dir.chmod(0o755)

    assert not target.exists()
    assert leftover_temp_files(out_dir) == []


def test_retry_by_ids_returns_retained_archive_after_item_deleted(tmp_path: Path) -> None:
    data = opened_data(tmp_path)
    store = data.require_store()
    second_trajectory = {**TRAJECTORY, "session_id": "t2"}
    store.create(
        "acme",
        [
            NewItem("t1", TRAJECTORY, {"kind": "trajectory"}),
            NewItem("t2", second_trajectory, {"kind": "trajectory"}),
        ],
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "export.tar.gz"
    transfer_id = str(start_transfer(data, "acme", "exports", {"uri": target.as_uri(), "ids": ["t1", "t2"]})["id"])

    first_result = run_export(
        data,
        ArchiveWriters(),
        DataExportRequest(owner="acme", uri=target.as_uri(), ids=("t1", "t2")),
        export_id=archive_id(data, transfer_id),
    )
    assert first_result.items == 2
    original_inode = target.stat().st_ino
    retained_bytes = target.read_bytes()
    stale = export_staging_path(out_dir, archive_id(data, transfer_id))
    stale.write_bytes(retained_bytes[:-1])

    assert store.delete("acme", "t2") is True
    status = wait_for_transfer(data, transfer_id)
    assert status["state"] == "finished", status
    assert status["result"] == {"items": 2, "bytes": len(retained_bytes)}
    assert target.stat().st_ino == original_inode
    assert target.read_bytes() == retained_bytes
    assert not stale.exists()
    assert leftover_temp_files(out_dir) == []

    # When the destination itself is the deterministic staging path, pre-rebuild retry must keep it intact.
    staging_dest_dir = tmp_path / "staging-dest"
    staging_dest_dir.mkdir()
    dest_id = "data_export:dest-is-staging"
    staging_target = export_staging_path(staging_dest_dir, dest_id)
    write_sample_archive(staging_target, export_id=dest_id, payload=b'{"id":"t1"}\n')
    staging_target_bytes = staging_target.read_bytes()
    staging_target_inode = staging_target.stat().st_ino
    req = DataExportRequest(owner="acme", uri=staging_target.as_uri(), ids=("t2",))
    retried = run_export(data, ArchiveWriters(), req, export_id=dest_id)
    assert retried.items == 1
    assert retried.size_bytes == len(staging_target_bytes)
    assert staging_target.stat().st_ino == staging_target_inode
    assert staging_target.read_bytes() == staging_target_bytes


def test_self_referencing_symlink_at_staging_path_falls_back_cleanly(tmp_path: Path) -> None:
    writer = FileWriter()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    export_id = "data_export:symlink-loop"
    archive = tmp_path / "export.tar.gz"
    write_sample_archive(archive, export_id=export_id)
    staging = export_staging_path(out_dir, export_id)
    staging.symlink_to(staging)
    target = out_dir / "export.tar.gz"

    assert writer.write_export(target.as_uri(), archive) is None
    assert target.read_bytes() == archive.read_bytes()
    assert staging.is_symlink()
    assert os.readlink(staging) == str(staging)
    assert leftover_temp_files(out_dir) == [staging]
