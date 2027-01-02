"""The staging directories that a rename publishes, and what a killed writer leaves of them."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.git_lfs import GitLFSArtifactBackend, GitLFSRepositoryBackend
from reef.storage import staging as staging_module
from reef.storage.data.segments import LocalDirectoryStore
from reef.storage.staging import STAGING_DIRECTORY, staging_directory, sweep_staging

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Windows has no flock, so a sweep removes nothing")

WRITER = """
import shutil, sys
from pathlib import Path
from reef.storage.data import segments
def copy(source, target):
    shutil.copytree(source, target)
    print("copied", flush=True)
    sys.stdin.read()
segments.shutil = type("Held", (), {"copytree": staticmethod(copy)})
segments.LocalDirectoryStore(Path(sys.argv[1])).write_directory("jobs/a", Path(sys.argv[2]))
"""


def staged(root: Path) -> list[Path]:
    return sorted((root / STAGING_DIRECTORY).iterdir())


@settings(max_examples=5, deadline=None)
@given(killed=st.integers(0, 2), live=st.integers(0, 3), delete=st.booleans())
@example(killed=2, live=1, delete=True)
def test_the_next_write_or_delete_removes_only_the_copies_of_killed_writers(killed, live, delete):
    with TemporaryDirectory() as temporary, ExitStack() as writers:
        root, source = Path(temporary) / "root", Path(temporary) / "source"
        source.mkdir()
        (source / "data.bin").write_bytes(b"x" * 1000)
        store = LocalDirectoryStore(root)
        store.write_directory("jobs/kept", source)
        processes = [
            subprocess.Popen(
                [sys.executable, "-c", WRITER, root, source], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
            for _ in range(killed)
        ]
        for process in processes:
            with process:
                assert process.stdout is not None and process.stdout.readline() == b"copied\n"
                process.kill()
        filling = [writers.enter_context(staging_directory(root / "jobs")) for _ in range(live)]
        for directory in filling:
            (directory / "part").write_bytes(b"y")
        if delete:
            store.delete_directory("jobs/kept")
        else:
            store.write_directory("jobs/b", source)
        # A directory and its lock file for each live writer.
        assert len(staged(root / "jobs")) == 2 * live
        assert all((directory / "part").read_bytes() == b"y" for directory in filling)


def test_a_writer_whose_lock_file_a_sweep_took_first_gets_another_directory(tmp_path, monkeypatch):
    own_lock, swept = staging_module.own_lock, []

    def sweep_first(descriptor, lock, *, wait):
        if wait and not swept:
            swept.append(lock)
            sweep_staging(tmp_path)
            assert not lock.exists()
        return own_lock(descriptor, lock, wait=wait)

    monkeypatch.setattr(staging_module, "own_lock", sweep_first)
    with staging_directory(tmp_path) as directory:
        assert directory.is_dir() and directory.with_suffix(".lock") != swept[0]
        sweep_staging(tmp_path)
        assert directory.is_dir()
    assert staged(tmp_path) == []


def test_a_checkout_sweep_removes_the_unfinished_checkouts_of_killed_processes(tmp_path):
    cache = tmp_path / "cache"
    dead = cache / STAGING_DIRECTORY / "dead"
    (dead / "artifact").mkdir(parents=True)
    dead.with_suffix(".lock").touch()
    backends = GitLFSArtifactBackend(
        GitLFSRepositoryBackend, tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=cache
    )
    with staging_directory(tmp_path) as elsewhere:
        backends.reclaim_local_checkouts()
        assert elsewhere.is_dir()
    assert staged(cache) == []


def test_a_failed_fill_leaves_nothing(tmp_path):
    with pytest.raises(RuntimeError), staging_directory(tmp_path) as directory:
        (directory / "part").write_bytes(b"y")
        raise RuntimeError("the fill failed")
    assert staged(tmp_path) == []


def test_a_sweep_removes_a_directory_that_came_back_after_its_lock_file_went(tmp_path):
    with staging_directory(tmp_path) as live:
        orphan = tmp_path / STAGING_DIRECTORY / "orphan"
        orphan.mkdir()
        sweep_staging(tmp_path)
        assert not orphan.exists() and live.is_dir()
    assert staged(tmp_path) == []


def test_a_directory_is_written_on_the_file_system_of_its_key(tmp_path, monkeypatch):
    """``job-data`` can be a mount of its own, which no rename crosses."""
    source = tmp_path / "source"
    source.mkdir()
    mount = tmp_path / "other-disk"
    mount.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    (root / "job-data").symlink_to(mount)
    real_replace = os.replace

    def replace(old, new):
        if Path(old).resolve().is_relative_to(mount) != Path(new).resolve().is_relative_to(mount):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_replace(old, new)

    monkeypatch.setattr(os, "replace", replace)
    uri = LocalDirectoryStore(root).write_directory("job-data/a", source)
    assert uri == (mount / "a").as_uri() and staged(mount) == []


def test_windows_gets_no_lock_file(tmp_path, monkeypatch):
    with monkeypatch.context() as windows:
        windows.setattr(staging_module, "os", SimpleNamespace(name="nt"))
        with staging_directory(tmp_path) as directory:
            assert staged(tmp_path) == [directory]
    assert staged(tmp_path) == []
