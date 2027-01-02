"""The private copies of imports and exports, and what a killed data service leaves of them."""

from __future__ import annotations

import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.settings import ServiceSettings
from reef.deploy.server import startup
from reef.storage.staging import STAGING_DIRECTORY, staging_directory
from tests.support.trajectory_uploads import trajectory_lines

TRANSFER = """
import json, sys
from contextlib import contextmanager
from pathlib import Path
from reef.artifact.sources import ArtifactSources, Checkpoint
from reef.control.data_access import DataAccess
from reef.control.operations.data_transfer import ArchiveWriters, run_export, run_import
from reef.core.work.data import DataExportRequest, DataImportRequest
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.deploy.server.startup import StagedDirectories
class Named(StagedDirectories):
    @contextmanager
    def directory(self):
        with super().directory() as directory:
            print(directory, flush=True)
            yield directory
class Held(Checkpoint):
    def check(self):
        print("held", flush=True)
        sys.stdin.read()
kind, work_dir, source = sys.argv[1:]
store = SQLiteDataStore(None, LocalTaskFileStore())
data = DataAccess(store, None, None, temporary=Named(Path(work_dir)))
if kind == "import":
    request = DataImportRequest.of_body("acme", {"uri": Path(source).as_uri(), "metadata": {"kind": "trajectory"}})
    run_import(data, ArtifactSources.from_setting(()), request, print, checkpoint=Held())
else:
    store.create("acme", [NewItem("t1", json.loads((Path(source) / "a.jsonl").read_text()), {"kind": "trajectory"})])
    request = DataExportRequest.of_body("acme", {"uri": (Path(source) / "x.tar.gz").as_uri(), "ids": ["t1"]})
    run_export(data, ArchiveWriters(), request, checkpoint=Held())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no flock, so a sweep removes nothing")
@settings(max_examples=4, deadline=None)
@given(st.lists(st.sampled_from(["import", "export"]), min_size=1, max_size=2), st.booleans())
@example(["import", "export"], True)
def test_the_next_transfer_removes_the_copies_of_killed_ones_and_no_other(kinds, one_lives):
    with TemporaryDirectory() as root:
        work_dir, source = Path(root) / "work", Path(root) / "source"
        work_dir.mkdir()
        source.mkdir()
        (source / "a.jsonl").write_bytes(trajectory_lines("t1"))
        command = [sys.executable, "-c", TRANSFER]
        processes = [
            subprocess.Popen([*command, kind, work_dir, source], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            for kind in [*kinds, *(["import"] if one_lives else [])]
        ]
        try:
            copies = []
            for process in processes:
                copies.append(Path(process.stdout.readline().decode().strip()))
                assert process.stdout.readline() == b"held\n"
            assert all(copy.is_dir() for copy in copies)
            for process in processes[: len(kinds)]:
                process.kill()
                process.wait()
            with staging_directory(work_dir) as directory:
                left = {path for path in (work_dir / STAGING_DIRECTORY).iterdir() if path.is_dir()} - {directory}
            assert left == set(copies[len(kinds) :])
        finally:
            for process in processes:
                process.kill()
                process.communicate()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no flock, so a sweep removes nothing")
def test_a_data_service_removes_the_copies_of_killed_transfers_when_it_starts(tmp_path: Path) -> None:
    config = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_repository=str(tmp_path / "artifacts.git"),
        tokens=("secret",),
    )
    work_dir = Path(config.artifact_work_dir) / "data"
    copy = work_dir / STAGING_DIRECTORY / "killed"
    copy.mkdir(parents=True)
    work_dir.chmod(0o755)
    dispatcher = startup.build_dispatcher(config, environ={}, components=frozenset({"data"}))
    try:
        assert not copy.exists() and stat.S_IMODE(work_dir.stat().st_mode) == 0o700
        with dispatcher.data.temporary.directory() as directory:
            assert directory.parent == copy.parent
    finally:
        dispatcher.close()
