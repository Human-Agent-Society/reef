"""The Git LFS backend flushes objects, refs and config to disk before it reports a write."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact import git_lfs_clone, git_lfs_local, git_lfs_objects, git_lfs_tree
from reef.artifact.artifact import (
    Artifact,
    ArtifactPublicationError,
)
from reef.artifact.git_client import GitClient, RefUpdate
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.repository import Repository
from reef.storage import durable_files
from tests.support.git_lfs import GitLFSServer
from tests.support.reef_git_lfs import root_tree, run_git


@pytest.mark.integration
def test_local_git_lfs_writes_fsync_objects_config_and_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Local bare repository initialization, LFS staging (hard-link and copy paths), content store,
    snapshot publication, pre-existing repo upgrade, and registration archival all persist durable
    ``core.fsync`` settings and fsync staged files and parent directories before returning."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    fsynced_dirs: list[Path] = []
    fsynced_files: list[Path] = []
    real_fsync_dir = durable_files.fsync_dir
    real_fsync_file = durable_files.fsync_file

    def spy_fsync_dir(directory: Path) -> None:
        fsynced_dirs.append(directory.resolve())
        real_fsync_dir(directory)

    def spy_fsync_file(file_path: Path) -> None:
        fsynced_files.append(file_path.resolve())
        real_fsync_file(file_path)

    monkeypatch.setattr(durable_files, "fsync_dir", spy_fsync_dir)
    monkeypatch.setattr(durable_files, "fsync_file", spy_fsync_file)

    remote = tmp_path / "artifacts.git"
    expected_config = dict(git_lfs_clone.git_fsync_config())
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    backend = factory.build_backend("agent")
    for key, value in expected_config.items():
        assert run_git("--git-dir", str(remote), "config", "--local", "--get", key) == value
    assert remote.parent.resolve() in fsynced_dirs
    assert any(path.name == "config" and path.parent.name.startswith(f".{remote.name}-") for path in fsynced_files)

    # Pre-existing local bare repository without core.fsync gets upgraded on open_repository.
    for key in expected_config:
        run_git("--git-dir", str(remote), "config", "--local", "--unset", key)
    fsynced_dirs.clear()
    fsynced_files.clear()
    backend = factory.build_backend("agent")
    for key, value in expected_config.items():
        assert run_git("--git-dir", str(remote), "config", "--local", "--get", key) == value
    assert (remote / "config").resolve() in fsynced_files
    assert remote.resolve() in fsynced_dirs

    # Store with both a sole-name LFS file (hard-link path) and a shared-inode LFS file (copy path).
    content_dir = tmp_path / "content"
    content_dir.mkdir()
    sole_bytes = b"sole-weight-bytes"
    shared_bytes = b"shared-weight-bytes"
    (content_dir / "sole.safetensors").write_bytes(sole_bytes)
    shared_file = content_dir / "shared.safetensors"
    shared_file.write_bytes(shared_bytes)
    os.link(shared_file, tmp_path / "shared-other-link")
    sole_oid = hashlib.sha256(sole_bytes).hexdigest()
    shared_oid = hashlib.sha256(shared_bytes).hexdigest()
    fsynced_dirs.clear()
    fsynced_files.clear()
    backend.contents.store("content-1", content_dir)
    for oid in (sole_oid, shared_oid):
        object_dir = (remote / "lfs" / "objects" / oid[:2] / oid[2:4]).resolve()
        assert object_dir in fsynced_dirs
    assert any(path.parent == (remote / "lfs" / "objects" / ".tmp").resolve() for path in fsynced_files)
    content_ref = backend.contents.ref("content-1")
    assert (remote / content_ref).parent.resolve() in fsynced_dirs
    assert (remote / "objects").resolve() in fsynced_dirs

    # Register and publish both advance refs and fsync ref/objects/cache directories.
    root_dir = tmp_path / "root"
    root_dir.mkdir()
    (root_dir / "rules.md").write_text("seed\n", encoding="utf-8")
    root = backend.register(Artifact.local(root_dir), metadata={})
    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    (candidate_dir / "rules.md").write_text("updated\n", encoding="utf-8")
    fsynced_dirs.clear()
    published = backend.publish(Artifact.local(candidate_dir), expected_parent=root)
    assert (remote / backend.ref_name).parent.resolve() in fsynced_dirs
    assert (remote / "objects").resolve() in fsynced_dirs
    assert (tmp_path / "cache").resolve() in fsynced_dirs
    assert backend.materialize(published).local_path is not None

    # Archive updates refs atomically with durable git config and fsyncs both ref ancestor chains.
    fsynced_dirs.clear()
    archived = factory.archive_persisted_registration("agent")
    assert archived
    assert (remote / archived[0]).parent.resolve() in fsynced_dirs
    # Git removes the now-empty scenarios directory on delete, so its parent (refs/reef) is fsynced.
    assert (remote / backend.ref_name).parent.parent.resolve() in fsynced_dirs


@pytest.mark.integration
def test_remote_git_lfs_push_skips_local_repository_fsync(
    tmp_path: Path, git_lfs_server: GitLFSServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote repositories do not invoke local bare repository fsync helpers."""
    local_push_fsyncs: list[Path] = []
    local_config_calls: list[Path] = []
    monkeypatch.setattr(
        git_lfs_local,
        "fsync_local_push",
        lambda repo, updates, before: local_push_fsyncs.append(repo),
    )
    monkeypatch.setattr(
        git_lfs_clone,
        "configure_local_repository_fsync",
        lambda repo, git: local_config_calls.append(repo),
    )
    backend = GitLFSRepositoryBackend(
        "agent", git_lfs_server.url, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    root = backend.register(
        root_tree(tmp_path / "root", {"model.safetensors": "payload", "notes.txt": "hi"}), metadata={}
    )
    assert backend.current() == root
    assert local_push_fsyncs == []
    assert local_config_calls == []


def test_git_fsync_config_falls_back_for_older_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Git >= 2.36 uses ``core.fsync=all`` and ``core.fsyncMethod=fsync``; older Git falls back to
    ``core.fsyncObjectFiles=true``."""
    real_run = subprocess.run
    version_output = "git version 2.35.8"

    def fake_run(command: Sequence[str], *args: Any, **kwargs: Any) -> Any:
        if tuple(command) == ("git", "--version"):
            return subprocess.CompletedProcess(command, 0, stdout=version_output, stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    git_lfs_clone.git_fsync_config.cache_clear()
    try:
        assert git_lfs_clone.git_fsync_config() == (("core.fsyncObjectFiles", "true"),)
        version_output = "git version 2.43.0"
        git_lfs_clone.git_fsync_config.cache_clear()
        assert git_lfs_clone.git_fsync_config() == (("core.fsync", "all"), ("core.fsyncMethod", "fsync"))
    finally:
        git_lfs_clone.git_fsync_config.cache_clear()


@pytest.mark.integration
def test_concurrent_fsync_config_upgrade_is_serialized_across_threads_and_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent scenario opens against an unconfigured bare repository serialize ``core.fsync`` upgrades
    across both threads and processes without racing Git's config lock file."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    expected_config = dict(git_lfs_clone.git_fsync_config())
    assert expected_config

    remote = tmp_path / "shared.git"
    run_git("init", "--bare", "-q", str(remote))
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")

    hold_reads = True

    def release_reads() -> None:
        nonlocal hold_reads
        hold_reads = False

    barrier = threading.Barrier(16, action=release_reads)
    real_run = GitClient.run
    write_calls: list[tuple[str, ...]] = []
    write_lock = Lock()

    def barrier_run(client: GitClient, command: Sequence[str], **options: Any) -> str:
        cmd = tuple(command)
        if hold_reads and "config" in cmd and "--local" in cmd and "--get" in cmd and str(remote.resolve()) in cmd:
            with contextlib.suppress(threading.BrokenBarrierError):
                barrier.wait(timeout=10)
        elif "config" in cmd and "--local" in cmd and "--get" not in cmd and str(remote.resolve()) in cmd:
            with write_lock:
                write_calls.append(cmd)
        return real_run(client, command, **options)

    monkeypatch.setattr(GitClient, "run", barrier_run)
    with ThreadPoolExecutor(max_workers=16) as pool:
        backends = list(pool.map(factory.build_backend, (f"scenario-{idx}" for idx in range(16))))
    assert len(backends) == 16
    for key, value in expected_config.items():
        assert run_git("--git-dir", str(remote), "config", "--local", "--get", key) == value
    assert len(write_calls) == len(expected_config)

    # A subsequent concurrent wave observes the settings and skips config writes entirely.
    hold_reads = False
    write_calls.clear()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(factory.build_backend, (f"scenario-{idx}" for idx in range(16, 24))))
    assert write_calls == []

    # Unset the keys and upgrade concurrently from separate Python processes.
    for key in expected_config:
        run_git("--git-dir", str(remote), "config", "--local", "--unset", key)
    repo_root = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ,
        "PYTHONPATH": repo_root,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
    }
    script = (
        "import sys; from pathlib import Path; "
        "from reef.artifact.git_client import GitClient; "
        "from reef.artifact.git_lfs_clone import configure_local_repository_fsync; "
        "repo = Path(sys.argv[1]); "
        "configure_local_repository_fsync(repo, GitClient(Path(sys.argv[2])))"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(remote), str(tmp_path / f"proc-{idx}")],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for idx in range(8)
    ]
    for process in processes:
        _, stderr = process.communicate(timeout=30)
        assert process.returncode == 0, stderr
    for key, value in expected_config.items():
        assert run_git("--git-dir", str(remote), "config", "--local", "--get", key) == value


@pytest.mark.integration
def test_fsync_local_refs_flushes_ref_files_and_changed_packed_refs_before_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``fsync_local_refs`` flushes surviving loose ref files and changed ``packed-refs`` before flushing
    their parent directories, and skips ``packed-refs`` when unchanged."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    backend = factory.build_backend("agent")
    root = backend.register(root_tree(tmp_path / "root", {"rules.md": "seed\n"}), metadata={})
    run_git("--git-dir", str(remote), "pack-refs", "--all")

    events: list[tuple[str, Path]] = []
    real_fsync_file = durable_files.fsync_file
    real_fsync_dir = durable_files.fsync_dir

    def record_file(path: Path) -> None:
        events.append(("file", path.resolve()))
        real_fsync_file(path)

    def record_dir(path: Path) -> None:
        events.append(("dir", path.resolve()))
        real_fsync_dir(path)

    monkeypatch.setattr(durable_files, "fsync_file", record_file)
    monkeypatch.setattr(durable_files, "fsync_dir", record_dir)

    # Archiving deletes the packed ref (rewriting packed-refs) and creates a loose archived ref.
    archived = factory.archive_persisted_registration("agent")
    assert archived
    archived_path = (remote / archived[0]).resolve()
    packed_refs_path = (remote / "packed-refs").resolve()
    assert ("file", archived_path) in events
    assert ("file", packed_refs_path) in events
    assert events.index(("file", archived_path)) < events.index(("dir", archived_path.parent))
    assert events.index(("file", packed_refs_path)) < events.index(("dir", remote.resolve()))

    # Direct fsync_local_push skips packed-refs when its snapshot is unchanged.
    events.clear()
    before_packed = git_lfs_local.file_state(remote / "packed-refs")
    git_lfs_local.fsync_local_push(
        remote,
        (RefUpdate(archived[0], root.revision),),
        {},
        before_packed_refs=before_packed,
    )
    assert ("file", archived_path) in events
    assert ("file", packed_refs_path) not in events
    assert events.index(("file", archived_path)) < events.index(("dir", archived_path.parent))


def test_hash_object_batches_bound_argument_bytes_and_preserve_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``hash_object_batches`` splits ``git hash-object --no-filters`` calls by argument byte size (accounting
    for environment overhead) so deep paths never hit ``E2BIG`` while preserving exact CRLF bytes."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    fixed_args = ("git", "hash-object", "--no-filters", "-w", "--")
    entries = [(f"dir_{idx:03d}/" + ("a" * 80) + ".txt", "100644") for idx in range(20)]

    # Simulate a tight SC_ARG_MAX so batches must split well below COMMAND_BATCH_SIZE.
    real_sysconf = os.sysconf
    with monkeypatch.context() as patched:
        patched.setattr(os, "sysconf", lambda name: 20_000 if name == "SC_ARG_MAX" else real_sysconf(name))
        patched.setattr(os, "environ", {"PATH": os.environ.get("PATH", ""), "PAD": "x" * 1000})
        batches = list(git_lfs_tree.hash_object_batches(tmp_path, entries, fixed_args, extra_env_bytes=512))
    assert len(batches) > 1
    assert [entry for batch in batches for entry in batch] == entries

    # Verify file_changes invokes multiple hash-object --no-filters calls and preserves CRLF bytes.
    real_batches = git_lfs_tree.hash_object_batches
    recorded_hash_calls: list[tuple[str, ...]] = []
    real_run = GitClient.run

    def spy_run(client: GitClient, command: Sequence[str], **options: Any) -> str:
        if len(command) >= 2 and command[0] == "git" and command[1] == "hash-object":
            recorded_hash_calls.append(tuple(command))
        return real_run(client, command, **options)

    def small_batches(
        root: Path, items: Sequence[tuple[str, str]], fixed: Sequence[str], extra_env_bytes: int
    ) -> list[list[tuple[str, str]]]:
        all_items = list(real_batches(root, items, fixed, extra_env_bytes))
        flat = [item for chunk in all_items for item in chunk]
        return [flat[idx : idx + 2] for idx in range(0, len(flat), 2)]

    monkeypatch.setattr(GitClient, "run", spy_run)
    monkeypatch.setattr(git_lfs_tree, "hash_object_batches", small_batches)
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / ".gitattributes").write_bytes(b"* text=auto\n")
    names = [f"file-{idx}.txt" for idx in range(5)]
    for name in names:
        (source / name).write_bytes(f"line-{name}\r\n".encode())
    changes, _ = backend._workspace.file_changes(source, (".gitattributes", *names))
    commit = backend._workspace.commit(changes, parent=None, message="batched")
    assert len(recorded_hash_calls) == 3
    assert all("--no-filters" in call for call in recorded_hash_calls)
    for name in names:
        raw = subprocess.run(
            ["git", "--git-dir", str(backend._workspace.clone_dir / ".git"), "cat-file", "blob", f"{commit}:{name}"],
            check=True,
            capture_output=True,
        ).stdout
        assert raw == f"line-{name}\r\n".encode()


@pytest.mark.integration
def test_reused_local_lfs_object_and_failed_local_push_and_cache_snapshot_are_fsynced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reused local LFS objects still fsync file and parent dir, failed local pushes still attempt
    ``fsync_local_push`` while preserving the original error, and ``cache_snapshot`` fsyncs copied payloads."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")

    payload = b"reused-weight-payload"
    oid = hashlib.sha256(payload).hexdigest()
    stored_object = (remote / "lfs" / "objects" / oid[:2] / oid[2:4] / oid).resolve()
    content_dir = tmp_path / "content"
    content_dir.mkdir()
    (content_dir / "model.safetensors").write_bytes(payload)
    backend.contents.store("first", content_dir)

    fsynced_files: list[Path] = []
    fsynced_dirs: list[Path] = []
    real_fsync_file = durable_files.fsync_file
    real_fsync_dir = durable_files.fsync_dir

    def spy_file(path: Path) -> None:
        fsynced_files.append(path.resolve())
        real_fsync_file(path)

    def spy_dir(path: Path) -> None:
        fsynced_dirs.append(path.resolve())
        real_fsync_dir(path)

    monkeypatch.setattr(durable_files, "fsync_file", spy_file)
    monkeypatch.setattr(durable_files, "fsync_dir", spy_dir)

    # Second store with a copy of the same bytes reuses the stored LFS object.
    reused_dir = tmp_path / "reused"
    reused_dir.mkdir()
    (reused_dir / "model.safetensors").write_bytes(payload)
    backend.contents.store("second", reused_dir)
    assert stored_object in fsynced_files
    assert stored_object.parent in fsynced_dirs

    # Failed local push calls fsync_local_push with the original snapshot; a successful flush preserves the push
    # error, while a flush OSError propagates with the original ArtifactPublicationError as __cause__.
    push_fsync_calls: list[tuple[Path, dict[str, tuple[int, int, int]]]] = []
    real_git = GitClient.git
    snapshot_before = git_lfs_local.object_directory_states(remote)

    def failing_push(client: GitClient, *args: str) -> str:
        if args and args[0] == "push":
            raise ArtifactPublicationError("receive-pack failed after ref update")
        return real_git(client, *args)

    def ok_fsync_push(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: dict[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        push_fsync_calls.append((repo, dict(before)))

    def failing_fsync_push(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: dict[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        push_fsync_calls.append((repo, dict(before)))
        raise OSError(errno.EIO, "fsync failed")

    monkeypatch.setattr(GitClient, "git", failing_push)
    monkeypatch.setattr(git_lfs_local, "fsync_local_push", ok_fsync_push)
    with pytest.raises(ArtifactPublicationError, match="receive-pack failed after ref update"):
        backend._workspace.push(RefUpdate(backend.ref_name, "a" * 40))
    assert push_fsync_calls == [(remote, snapshot_before)]

    push_fsync_calls.clear()
    monkeypatch.setattr(git_lfs_local, "fsync_local_push", failing_fsync_push)
    with pytest.raises(OSError, match="failed to flush local repository after failed push") as exc_info:
        backend._workspace.push(RefUpdate(backend.ref_name, "a" * 40))
    assert isinstance(exc_info.value.__cause__, ArtifactPublicationError)
    assert "receive-pack failed after ref update" in str(exc_info.value.__cause__)
    assert push_fsync_calls == [(remote, snapshot_before)]

    # cache_snapshot copies payloads (forced copy fallback) and fsyncs them before directory fsyncs.
    events: list[tuple[str, Path]] = []

    def record_file(path: Path) -> None:
        events.append(("file", path.resolve()))
        real_fsync_file(path)

    def record_dir(path: Path) -> None:
        events.append(("dir", path.resolve()))
        real_fsync_dir(path)

    monkeypatch.setattr(durable_files, "fsync_file", record_file)
    monkeypatch.setattr(durable_files, "fsync_dir", record_dir)
    monkeypatch.setattr("reef.artifact.git_lfs.link_or_copy", shutil.copy2)
    source_tree = tmp_path / "cache-source"
    (source_tree / "sub").mkdir(parents=True)
    (source_tree / "sub" / "payload.txt").write_text("hello\n", encoding="utf-8")
    revision = "b" * 40
    backend.cache_snapshot(revision, source_tree, ("sub/payload.txt",), {"reef-artifact.json": "{}"})
    assert any(kind == "file" and path.name == "payload.txt" for kind, path in events)
    payload_idx = next(idx for idx, (kind, path) in enumerate(events) if kind == "file" and path.name == "payload.txt")
    sub_dir_idx = next(idx for idx, (kind, path) in enumerate(events) if kind == "dir" and path.name == "sub")
    cache_dir_idx = next(
        idx for idx, (kind, path) in enumerate(events) if kind == "dir" and path == (tmp_path / "cache").resolve()
    )
    assert payload_idx < sub_dir_idx < cache_dir_idx


@pytest.mark.integration
def test_push_snapshot_does_not_succeed_when_failed_push_flush_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a local push updates the remote ref and then fails while ``fsync_local_push`` raises ``OSError``,
    ``push_snapshot`` must propagate the error with the original ``ArtifactPublicationError`` as ``__cause__``
    instead of treating the updated ref as a lost-reply success."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    root = backend.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})

    commit = backend.commit_snapshot_files(
        "",
        {"reef-artifact.json": json.dumps({"parent_revision": root.revision, "source": {}, "metadata": {}})},
        root.revision,
    )
    real_git = GitClient.git

    def push_then_fail(client: GitClient, *args: str) -> str:
        if args and args[0] == "push":
            real_git(client, *args)
            raise ArtifactPublicationError("receive-pack reply lost after ref update")
        return real_git(client, *args)

    def failing_fsync_push(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: dict[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        raise OSError(errno.EIO, "fsync failed")

    monkeypatch.setattr(GitClient, "git", push_then_fail)
    monkeypatch.setattr(git_lfs_local, "fsync_local_push", failing_fsync_push)
    with pytest.raises(OSError, match="failed to flush local repository after failed push") as exc_info:
        backend.push_snapshot(commit, None, RefUpdate(backend.ref_name, commit, expected=root.revision))
    assert isinstance(exc_info.value.__cause__, ArtifactPublicationError)
    assert "receive-pack reply lost after ref update" in str(exc_info.value.__cause__)
    assert run_git("--git-dir", str(remote), "rev-parse", backend.ref_name) == commit


@pytest.mark.integration
def test_synchronize_checkpoint_replays_pending_local_flush_in_process_and_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ``fsync_local_push`` raises ``OSError`` after ``git push`` already moved the ref, both in-process
    retries and a fresh restarted ``Repository`` keep failing (never reporting synchronized) until the replay
    succeeds, flush the recorded ref and touched object shards, and then delete the marker."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    root = backend.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})
    repository = Repository(
        backend,
        root,
        current_artifact=root,
        checkpoint_artifact=root,
        local_dir=tmp_path / "staged",
    )
    staged = repository.stage(1, root_tree(tmp_path / "next", {"rules.md": "updated\n"}), parent=root)
    committed = repository.publish(staged, expected_parent=root, advance_heads=False)
    repository.install_checkpoint(committed, expected=root, expected_checkpoint=root, activate=True)

    real_fsync_push = git_lfs_local.fsync_local_push
    real_fsync_dir = durable_files.fsync_dir
    fail_fsync = True
    fsync_calls: list[tuple[tuple[str, ...], list[str]]] = []
    fsynced_dirs: list[Path] = []

    def maybe_fail_fsync(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: Mapping[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        after = git_lfs_local.object_directory_states(repo)
        touched = sorted(
            {update.commit[:2] for update in updates if update.commit is not None}
            | {name for name, state in after.items() if before.get(name) != state}
        )
        fsync_calls.append((tuple(update.name for update in updates), touched))
        if fail_fsync:
            raise OSError(errno.EIO, "simulated local fsync failure")
        real_fsync_push(repo, updates, before, before_packed_refs=before_packed_refs)

    def spy_fsync_dir(path: Path) -> None:
        fsynced_dirs.append(path.resolve())
        real_fsync_dir(path)

    monkeypatch.setattr(git_lfs_local, "fsync_local_push", maybe_fail_fsync)
    monkeypatch.setattr(durable_files, "fsync_dir", spy_fsync_dir)

    marker = remote / git_lfs_local.PENDING_FSYNC_FILE
    with pytest.raises(OSError, match="simulated local fsync failure"):
        repository.synchronize_checkpoint()

    # The push moved the ref, the marker persists, and head sync is not marked complete.
    assert run_git("--git-dir", str(remote), "rev-parse", backend.ref_name) == committed.revision
    assert repository.backend_head is None
    assert marker.is_file()
    recorded_payload = json.loads(marker.read_text(encoding="utf-8"))
    assert {"name": backend.ref_name, "commit": committed.revision} in recorded_payload["updates"]
    assert committed.revision[:2] in recorded_payload["object_shards"]
    recorded_shards = set(recorded_payload["object_shards"])
    assert len(fsync_calls) == 1

    # In-process retry sees head == checkpoint yet still replays fsync_local_push and stays failed.
    with pytest.raises(OSError, match="simulated local fsync failure"):
        repository.synchronize_checkpoint()
    assert len(fsync_calls) == 2
    assert repository.backend_head is None
    assert marker.is_file()

    # Cross-restart: a brand-new backend and repository see the moved head and still replay the flush.
    restarted_backend = GitLFSRepositoryBackend(
        "agent", remote, work_dir=tmp_path / "restarted-work", cache_dir=tmp_path / "restarted-cache"
    )
    restarted = Repository(
        restarted_backend,
        root,
        current_artifact=committed,
        checkpoint_artifact=committed,
        local_dir=tmp_path / "restarted-staged",
    )
    with pytest.raises(OSError, match="simulated local fsync failure"):
        restarted.synchronize_checkpoint()
    assert len(fsync_calls) == 3
    assert restarted.backend_head is None
    assert marker.is_file()

    # Once the fault clears, replay flushes the recorded ref, touched shards, objects/pack, and objects,
    # removes the pending marker, and marks backend_head synchronized.
    fail_fsync = False
    fsynced_dirs.clear()
    restarted.synchronize_checkpoint()
    assert len(fsync_calls) == 4
    assert backend.ref_name in fsync_calls[-1][0]
    assert recorded_shards.issubset(set(fsync_calls[-1][1]))
    for shard in recorded_shards:
        shard_dir = remote / "objects" / shard
        if shard_dir.is_dir():
            assert shard_dir.resolve() in fsynced_dirs
    assert (remote / "objects" / "pack").resolve() in fsynced_dirs
    assert (remote / "objects").resolve() in fsynced_dirs
    assert restarted.backend_head == committed
    assert not marker.exists()

    # Archiving still works cleanly after pending-fsync tracking and cleanup.
    fsync_calls.clear()
    restarted.synchronize_checkpoint(read_head=True)
    assert fsync_calls == []
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "archive-work", cache_dir=tmp_path / "cache")
    assert factory.archive_persisted_registration("agent")


@pytest.mark.integration
def test_pending_fsync_keeps_in_memory_record_when_marker_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If persisting the pending flush marker raises ``OSError``, the workspace still keeps the pending record
    in memory, propagates the original push flush ``OSError``, and retries on the next ``synchronize_checkpoint``."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    root = backend.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})
    repository = Repository(
        backend,
        root,
        current_artifact=root,
        checkpoint_artifact=root,
        local_dir=tmp_path / "staged",
    )
    staged = repository.stage(1, root_tree(tmp_path / "next", {"rules.md": "updated\n"}), parent=root)
    committed = repository.publish(staged, expected_parent=root, advance_heads=False)
    repository.install_checkpoint(committed, expected=root, expected_checkpoint=root, activate=True)

    real_fsync_push = git_lfs_local.fsync_local_push
    fail_fsync = True
    fsync_calls = 0

    def maybe_fail_fsync(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: Mapping[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        if fail_fsync:
            raise OSError(errno.EIO, "original push fsync failure")
        real_fsync_push(repo, updates, before, before_packed_refs=before_packed_refs)

    def fail_write_json(path: Path, value: Mapping[str, Any]) -> None:
        raise OSError(errno.ENOSPC, "cannot write pending marker")

    monkeypatch.setattr(git_lfs_local, "fsync_local_push", maybe_fail_fsync)
    monkeypatch.setattr(durable_files, "write_json", fail_write_json)

    with pytest.raises(OSError, match="original push fsync failure"):
        repository.synchronize_checkpoint()
    assert not (remote / git_lfs_local.PENDING_FSYNC_FILE).exists()
    assert backend._workspace.journal is not None
    assert backend._workspace.journal.pending is not None
    assert repository.backend_head is None
    assert fsync_calls == 1

    with pytest.raises(OSError, match="original push fsync failure"):
        repository.synchronize_checkpoint()
    assert fsync_calls == 2
    assert repository.backend_head is None

    fail_fsync = False
    repository.synchronize_checkpoint()
    assert fsync_calls == 3
    assert backend._workspace.journal.pending is None
    assert repository.backend_head == committed


@pytest.mark.integration
def test_pending_fsync_keeps_in_memory_record_when_path_resolve_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """If ``Path.resolve()`` raises ``OSError`` while persisting a pending flush record, the original push flush
    ``OSError`` still propagates, the warning logs the unresolved marker path, and the in-memory record replays
    on ``ensure_durable()``."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    root = backend.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})
    committed = backend.publish(
        root_tree(tmp_path / "next", {"rules.md": "updated\n"}), expected_parent=root, advance_head=False
    )
    local_repo = backend._workspace.local_repository
    assert local_repo is not None
    fallback_marker = local_repo / git_lfs_local.PENDING_FSYNC_FILE

    real_fsync_push = git_lfs_local.fsync_local_push
    real_resolve = Path.resolve
    fail_fsync = True
    fail_resolve = False
    fsync_calls = 0
    resolve_failures = 0

    def maybe_fail_fsync(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: Mapping[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        nonlocal fail_resolve, fsync_calls
        fsync_calls += 1
        if fail_fsync:
            fail_resolve = True
            raise OSError(errno.EIO, "original push fsync failure")
        real_fsync_push(repo, updates, before, before_packed_refs=before_packed_refs)

    def maybe_fail_resolve(self: Path, strict: bool = False) -> Path:
        nonlocal resolve_failures
        if fail_resolve and self == local_repo:
            resolve_failures += 1
            raise OSError(errno.EACCES, "cannot resolve local repository")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(git_lfs_local, "fsync_local_push", maybe_fail_fsync)
    monkeypatch.setattr(Path, "resolve", maybe_fail_resolve)

    with (
        caplog.at_level(logging.WARNING, logger="reef.artifact.git_lfs_local"),
        pytest.raises(OSError, match="original push fsync failure"),
    ):
        backend.commit_snapshot(committed, expected_parent=root)
    assert fsync_calls == 1
    assert resolve_failures == 1
    assert not fallback_marker.exists()
    assert backend._workspace.journal is not None
    assert backend._workspace.journal.pending is not None
    assert str(fallback_marker) in caplog.text
    assert "cannot resolve local repository" in caplog.text

    fail_fsync = False
    fail_resolve = False
    backend.ensure_durable(committed)
    assert fsync_calls == 2
    assert backend._workspace.journal.pending is None


@pytest.mark.integration
def test_concurrent_pending_fsync_records_merge_and_flush_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent and sequential failed local flushes merge refs, commits, object shards, and ``packed-refs``
    instead of overwriting each other, and a single replay flushes every recorded item before clearing."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    first = GitLFSRepositoryBackend("one", remote, work_dir=tmp_path / "work-one", cache_dir=tmp_path / "cache")
    second = GitLFSRepositoryBackend("two", remote, work_dir=tmp_path / "work-two", cache_dir=tmp_path / "cache")
    first_root = first.register(root_tree(tmp_path / "root-one", {"a.txt": "1\n"}), metadata={})
    second_root = second.register(root_tree(tmp_path / "root-two", {"b.txt": "2\n"}), metadata={})

    first_next = first.publish(
        root_tree(tmp_path / "next-one", {"a.txt": "1b\n"}), expected_parent=first_root, advance_head=False
    )
    second_next = second.publish(
        root_tree(tmp_path / "next-two", {"b.txt": "2b\n"}), expected_parent=second_root, advance_head=False
    )

    real_fsync_push = git_lfs_local.fsync_local_push
    barrier = threading.Barrier(2)

    def fail_push_flush(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: Mapping[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        barrier.wait(timeout=10)
        raise OSError(errno.EIO, "concurrent flush failure")

    with monkeypatch.context() as patched:
        patched.setattr(git_lfs_local, "fsync_local_push", fail_push_flush)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(first.commit_snapshot, first_next, expected_parent=first_root),
                pool.submit(second.commit_snapshot, second_next, expected_parent=second_root),
            ]
            for future in futures:
                with pytest.raises(OSError, match="concurrent flush failure"):
                    future.result(timeout=30)

    marker = remote / git_lfs_local.PENDING_FSYNC_FILE
    merged = json.loads(marker.read_text(encoding="utf-8"))
    recorded_refs = {entry["name"] for entry in merged["updates"]}
    assert {first.ref_name, second.ref_name}.issubset(recorded_refs)

    # Merging an unscanned shard failure (object_shards=None) and packed_refs=True preserves both.
    second_record = git_lfs_local.PendingLocalFsync(
        updates=(RefUpdate(second.ref_name, second_next.revision),),
        object_shards=None,
        packed_refs=True,
    )
    combined = git_lfs_local.merge_pending_fsync(
        git_lfs_local.read_pending_fsync(marker) or second_record,
        second_record,
    )
    assert combined.object_shards is None
    assert combined.packed_refs is True
    durable_files.write_json(marker, combined.to_dict())

    replayed: list[tuple[tuple[str, ...], dict[str, tuple[int, int, int]], tuple[int, int, int, int] | None]] = []

    def spy_replay(
        repo: Path,
        updates: Sequence[RefUpdate],
        before: Mapping[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None = None,
    ) -> None:
        replayed.append((tuple(update.name for update in updates), dict(before), before_packed_refs))
        real_fsync_push(repo, updates, before, before_packed_refs=before_packed_refs)

    monkeypatch.setattr(git_lfs_local, "fsync_local_push", spy_replay)
    observer = GitLFSRepositoryBackend("one", remote, work_dir=tmp_path / "observer", cache_dir=tmp_path / "cache")
    observer.ensure_durable(first_next)
    assert len(replayed) == 1
    assert {first.ref_name, second.ref_name}.issubset(set(replayed[0][0]))
    assert replayed[0][1] == {}
    assert replayed[0][2] is None
    assert not marker.exists()


@pytest.mark.integration
def test_corrupt_pending_fsync_marker_raises_oserror_instead_of_reporting_durable(tmp_path: Path) -> None:
    """A malformed pending flush marker raises ``OSError`` so synchronization stays pending instead of ignoring it."""
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    root = backend.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})
    marker = remote / git_lfs_local.PENDING_FSYNC_FILE
    marker.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(OSError, match="invalid pending fsync record"):
        backend.ensure_durable(root)


@pytest.mark.integration
def test_remote_git_lfs_ensure_durable_is_a_noop(
    tmp_path: Path, git_lfs_server: GitLFSServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote repositories perform no local flush replay on ``ensure_durable``."""
    calls: list[Path] = []
    monkeypatch.setattr(
        git_lfs_local,
        "fsync_local_push",
        lambda repo, updates, before, *, before_packed_refs=None: calls.append(repo),
    )
    backend = GitLFSRepositoryBackend(
        "agent", git_lfs_server.url, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    root = backend.register(root_tree(tmp_path / "root", {"notes.txt": "hi"}), metadata={})
    backend.ensure_durable(root)
    assert calls == []
    assert backend._workspace.journal is None


# Fixes: 99c523b37
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=8), st.booleans())
@example([True, False, True], True)
@example([False], False)
def test_ref_durability_orders_both_creation_and_deletion_before_ancestors(survives, packed_changed):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        packed = root / "packed-refs"
        packed.touch()
        files = {packed} if packed_changed else set()
        directories = {root}
        names = []
        for i, present in enumerate(survives):
            path = root / "refs" / "heads" / f"branch-{i % 2}" / str(i)
            path.parent.mkdir(parents=True, exist_ok=True)
            names.append(path.relative_to(root).as_posix())
            directories.update((path.parent, path.parents[1], path.parents[2]))
            if present:
                path.touch()
                files.add(path)
        events = []
        patch.setattr(durable_files, "fsync_file", events.append)
        patch.setattr(durable_files, "fsync_dir", events.append)
        git_lfs_local.fsync_local_refs(root, names, fsync_packed_refs=packed_changed)
        assert len(events) == len(files) + len(directories)
        assert set(events[: len(files)]) == files
        assert set(events[len(files) :]) == directories
        for path in directories - {root}:
            assert events.index(path) < events.index(path.parent)
        # Repack and remove all loose refs. Their parent directories must still be flushed.
        for name in names:
            (root / name).unlink(missing_ok=True)
        events.clear()
        git_lfs_local.fsync_local_refs(root, names, fsync_packed_refs=True)
        assert events[0] == packed and events[-1] == root
        assert len(events) == len(directories) + 1 and set(events[1:]) == directories


def test_the_largest_files_are_stored_first_and_answered_in_the_order_of_the_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = {"a": 1, "b": 3000, "c": 0, "d": 200}
    for name, size in sizes.items():
        (tmp_path / name).write_bytes(name.encode() * size)
    linked: list[str] = []

    def link(source: str, target: str) -> None:
        linked.append(Path(source).name)
        os.link(source, target)

    monkeypatch.setattr(git_lfs_objects, "HASH_THREAD_COUNT", 1)
    monkeypatch.setattr(git_lfs_objects, "link_or_copy", link)
    stored = git_lfs_objects.link_lfs_objects(tmp_path, list(sizes), tmp_path / "objects", durable=False)
    assert linked == ["b", "d", "a"]
    digests = {name: hashlib.sha256(name.encode() * size).hexdigest() if size else "" for name, size in sizes.items()}
    assert [(object_id, size) for object_id, size, _ in stored] == [(digests[name], sizes[name]) for name in sizes]
