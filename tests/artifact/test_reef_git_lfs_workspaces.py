"""The clones and checkouts that the Git LFS backend keeps on one host."""

from __future__ import annotations

import base64
import contextlib
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact import git_lfs_workspace
from reef.artifact.artifact import (
    Artifact,
    ArtifactError,
    ArtifactPublicationError,
)
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs import GitLFSArtifactBackend, GitLFSRepositoryBackend
from reef.artifact.git_lfs_refs import encoded_scenario
from reef.artifact.git_lfs_workspace import WORKSPACE_LOCKS
from tests.support.polling import became_true
from tests.support.reef_git_lfs import GitCommands, root_tree, run_git


@pytest.mark.integration
def test_archiving_a_scenario_renames_its_ref_and_drops_its_work_clone(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The factory's archive moves ``refs/reef/scenarios/<name>`` under ``refs/reef/archived`` and removes
    the scenario's work clone; other scenarios stay, and the name is free again."""
    # Stop the clock of the commits so identical roots cannot differ only because time passed.
    monkeypatch.setattr(time, "time", lambda: 1_767_225_600.0)
    remote = tmp_path / "artifacts.git"
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    kept_ref = factory("kept").register(root_tree(tmp_path / "kept-root"), metadata={})
    doomed_ref = factory("doomed").register(root_tree(tmp_path / "doomed-root"), metadata={})
    assert kept_ref.revision != doomed_ref.revision
    assert set(factory.list_registrations()) == {"doomed", "kept"}
    encoded = base64.urlsafe_b64encode(b"doomed").decode().rstrip("=")
    assert (tmp_path / "work" / encoded).is_dir()

    archived = factory.archive_registration("doomed")

    assert factory.list_registrations() == ("kept",)
    assert not factory.has_registration("doomed")
    assert len(archived) == 2 and archived[0].startswith("refs/reef/archived/")
    assert run_git("--git-dir", str(remote), "rev-parse", archived[0]) == doomed_ref.revision
    assert not (tmp_path / "work" / encoded).exists()
    # The name creates fresh: a new backend registers a new root rather than continuing the archived chain.
    fresh = factory("doomed")
    assert fresh.metadata() is None
    again = fresh.register(root_tree(tmp_path / "again-root"), metadata={})
    assert again.parent_revision is None and again.revision != doomed_ref.revision


#: A Git service program that waits for the file ``go`` beside it, once it wrote the file ``held``.
HELD_SERVICE = """\
#!/bin/sh
touch "{directory}/held"
while [ ! -e "{directory}/go" ]; do sleep 0.02; done
exec git {service} "$@"
"""


@pytest.mark.integration
@pytest.mark.parametrize(("command", "delete"), [("fetch", "forget_local_state"), ("push", "archive_registration")])
def test_a_delete_ends_while_git_runs_in_the_clone(
    tmp_path: Path, fake_git_lfs: None, command: str, delete: str
) -> None:
    remote, cache = tmp_path / "artifacts.git", tmp_path / "cache"
    # Open the clone before the head exists so reading the head runs git fetch against remote.origin.uploadpack.
    writer = GitLFSRepositoryBackend("demo", remote, work_dir=tmp_path / "writer", cache_dir=cache)
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=cache)
    backend = factory("demo")
    head = writer.register(root_tree(tmp_path / "root", {"rules.md": "old\n"}), metadata={})
    trained = root_tree(tmp_path / "trained", {"rules.md": "new\n"})
    clone = tmp_path / "work" / encoded_scenario("demo") / "repository"
    setting, service = ("uploadpack", "upload-pack") if command == "fetch" else ("receivepack", "receive-pack")
    program = tmp_path / "held-service"
    program.write_text(HELD_SERVICE.format(directory=tmp_path, service=service))
    program.chmod(0o755)
    run_git("config", f"remote.origin.{setting}", str(program), cwd=clone)

    def operation() -> None:
        with contextlib.suppress(ArtifactError):
            if command == "fetch":
                backend.current()
            else:
                backend.publish(trained, expected_parent=head)

    running = threading.Thread(target=operation)
    deleter = threading.Thread(target=lambda: getattr(factory, delete)("demo"), daemon=True)
    running.start()
    try:
        assert became_true(lambda: (tmp_path / "held").exists(), timeout_seconds=60)
        deleter.start()
        deleter.join(60)
        assert not deleter.is_alive() and running.is_alive()
        # The clone left its name, also while Git still runs in it.
        assert not clone.exists()
    finally:
        (tmp_path / "go").touch()
        running.join(60)
    # An operation that comes later fails, and makes no clone again.
    with pytest.raises(ArtifactPublicationError, match="git fetch"):
        backend.snapshot_metadata(head)
    assert not clone.exists()
    # A cleanup opens the scenario, and leaves nothing of it.
    factory.build_backend("demo").contents.discard_all()
    factory.forget_local_state("demo")
    assert not clone.parent.exists()
    if delete == "archive_registration":
        assert factory.list_registrations() == ()


@pytest.mark.integration
def test_a_clone_that_a_build_makes_after_the_delete_goes_with_the_build(tmp_path: Path, fake_git_lfs: None) -> None:
    """A training service opens the scenario while an operation holds its clone, and answers the archive check of the
    delete before the clone is free."""
    control, training = (
        GitLFSRepositoryBackend.factory(
            tmp_path / "artifacts.git", work_dir=tmp_path / name / "work", cache_dir=tmp_path / name / "cache"
        )
        for name in ("control", "training")
    )
    control("demo").register(root_tree(tmp_path / "root"), metadata={})
    work = tmp_path / "training" / "work" / encoded_scenario("demo")
    with ThreadPoolExecutor(1) as pool:
        with WORKSPACE_LOCKS.setdefault(work.resolve(), threading.RLock()):
            build = pool.submit(training, "demo")
            assert became_true(work.exists, timeout_seconds=60)
            control.archive_registration("demo")
            training.forget_scenario("demo")
            assert not build.done()
        build.result(60)
    assert not work.exists() and training.local_scenarios() == ()
    # The cleanup opens the scenario in its own process.
    control.open_deleted("demo").contents.discard_all()
    control.forget_scenario("demo")
    assert control.local_scenarios() == ()


@pytest.mark.integration
def test_an_operation_on_a_half_clone_uses_no_repository_above_it(tmp_path: Path, fake_git_lfs: None) -> None:
    """The Git LFS program of a push makes the directory of its files again after a delete removed the clone. The
    work directory is in a repository of a person here."""
    run_git("init", "--quiet", str(tmp_path / "checkout"))
    work = tmp_path / "checkout" / "work"
    factory = GitLFSRepositoryBackend.factory(tmp_path / "artifacts.git", work_dir=work, cache_dir=tmp_path / "cache")
    backend = factory("demo")
    backend.register(root_tree(tmp_path / "root"), metadata={})
    factory.archive_registration("demo")
    (work / encoded_scenario("demo") / "repository" / ".git" / "lfs" / "tmp").mkdir(parents=True)
    with pytest.raises(ArtifactPublicationError, match="not a git repository"):
        backend._workspace.client.git("rev-parse", "--git-dir")


@pytest.mark.integration
def test_a_directory_that_git_does_not_read_as_a_clone_is_cloned_again(tmp_path: Path, fake_git_lfs: None) -> None:
    """A fetch that ran while a delete removed the clone left only ``FETCH_HEAD``. The work directory is in a
    repository of a person here, which Git would find in place of the clone."""
    outer = tmp_path / "checkout"
    run_git("init", "--quiet", str(outer))
    config = (outer / ".git" / "config").read_text()
    factory = GitLFSRepositoryBackend.factory(
        tmp_path / "artifacts.git", work_dir=outer / "work", cache_dir=outer / "cache"
    )
    factory("demo").register(root_tree(tmp_path / "root"), metadata={})
    factory.archive_registration("demo")
    clone = outer / "work" / encoded_scenario("demo") / "repository"
    (clone / ".git").mkdir(parents=True)
    (clone / ".git" / "FETCH_HEAD").touch()

    factory("demo").contents.discard_all()

    assert run_git("--git-dir", str(clone / ".git"), "remote", "get-url", "origin") == str(tmp_path / "artifacts.git")
    assert [path.name for path in clone.parent.iterdir()] == ["repository"]
    assert (outer / ".git" / "config").read_text() == config


@pytest.mark.integration
def test_a_clone_that_was_interrupted_is_made_again(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = GitLFSRepositoryBackend.factory(
        tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    run = GitClient.run
    with monkeypatch.context() as patched:

        def killed_clone(client: GitClient, command: Sequence[str], **options: Any) -> str:
            if command[1] != "clone":
                return run(client, command, **options)
            # What a killed ``git clone`` can leave.
            (Path(command[-1]) / ".git").mkdir(parents=True)
            (Path(command[-1]) / ".git" / "config.lock").touch()
            # The process ends here, so it removes nothing.
            patched.setattr(shutil, "rmtree", lambda *_, **__: None)
            raise SystemExit("killed")

        patched.setattr(GitClient, "run", killed_clone)
        with pytest.raises(SystemExit):
            factory("demo")
    backend = factory("demo")
    head = backend.register(root_tree(tmp_path / "root"), metadata={})
    assert backend.current() == head
    # What the killed clone left goes with the scenario.
    factory.archive_registration("demo")
    assert not (tmp_path / "work" / encoded_scenario("demo")).exists()


@pytest.mark.integration
def test_a_clone_that_another_process_finished_first_stays(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    clone = tmp_path / "work" / encoded_scenario("demo") / "repository"
    run = GitClient.run

    def second_clone(client: GitClient, command: Sequence[str], **options: Any) -> str:
        if command[1] == "clone":
            run(client, (*command[:-1], str(clone)))
            (clone / "first").touch()
        return run(client, command, **options)

    monkeypatch.setattr(GitClient, "run", second_clone)
    factory = GitLFSRepositoryBackend.factory(
        tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    factory("demo")
    assert (clone / "first").exists()
    assert [path.name for path in clone.parent.iterdir()] == ["repository"]


@pytest.mark.integration
def test_a_clone_stays_when_git_cannot_check_it(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = GitLFSRepositoryBackend.factory(
        tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    factory("demo").register(root_tree(tmp_path / "root"), metadata={})
    clone = tmp_path / "work" / encoded_scenario("demo") / "repository"
    (clone / "here").touch()
    start = subprocess.run

    def no_process(command: Sequence[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if "--git-dir" in command:
            raise OSError("too many open files")
        return start(command, **options)

    monkeypatch.setattr(subprocess, "run", no_process)
    with pytest.raises(ArtifactPublicationError, match="too many open files"):
        factory.build_backend("demo")
    assert (clone / "here").exists()


@pytest.mark.integration
def test_a_clone_stays_when_git_can_make_no_new_one(tmp_path: Path, fake_git_lfs: None) -> None:
    def backend(git_config: dict[str, str]) -> GitLFSRepositoryBackend:
        return GitLFSRepositoryBackend(
            "demo",
            tmp_path / "artifacts.git",
            work_dir=tmp_path / "work",
            cache_dir=tmp_path / "cache",
            git_config=git_config,
        )

    backend({}).register(root_tree(tmp_path / "root"), metadata={})
    (tmp_path / "work" / "repository" / "here").touch()
    # Git reads no repository with a setting that has no section.
    with pytest.raises(ArtifactPublicationError):
        backend({"invalid": "value"})
    assert (tmp_path / "work" / "repository" / "here").exists()


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(st.text("ab12 β/", min_size=1, max_size=12))
@example("existing")
def test_forget_rejects_an_empty_name_and_removes_only_the_selected_workspace(name):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        work = tmp_path / "work"
        clone = work / "existing" / "repository"
        clone.mkdir(parents=True)
        backend = GitLFSArtifactBackend(
            GitLFSRepositoryBackend, tmp_path / "remote", work_dir=work, cache_dir=tmp_path / "cache"
        )

        with pytest.raises(ValueError, match="scenario must be non-empty"):
            backend.forget_local_state("")

        assert clone.is_dir()
        selected = work / encoded_scenario(name)
        (selected / "repository").mkdir(parents=True)
        backend.forget_local_state(name)
        backend.forget_local_state(name)
        assert not selected.exists() and clone.is_dir()


@pytest.mark.integration
def test_cache_checkout_singleflight_and_warm_reads_skip_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.core.components import COMPONENTS_METADATA_KEY

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    writer = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "w-work", cache_dir=tmp_path / "w-cache")
    root_dir = tmp_path / "root"
    (root_dir / "weights").mkdir(parents=True)
    (root_dir / "harness").mkdir()
    (root_dir / "weights" / "model.safetensors").write_bytes(b"w" * 2048)
    (root_dir / "harness" / "prompt.txt").write_text("hi")
    manifest = {
        "weights": {"artifact_id": "w1", "metadata": {}},
        "harness": {"artifact_id": "h1", "metadata": {}},
    }
    root = writer.register(Artifact.local(root_dir), metadata={COMPONENTS_METADATA_KEY: manifest})

    reader = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "r-work", cache_dir=tmp_path / "r-cache")
    clone_calls = 0
    clone_lock = Lock()
    real_clone = reader._workspace.check_out

    def counted_clone(destination: Path, version: str, paths: tuple[str, ...] | None = None) -> None:
        nonlocal clone_calls
        with clone_lock:
            clone_calls += 1
        time.sleep(0.05)
        real_clone(destination, version, paths)

    monkeypatch.setattr(reader._workspace, "check_out", counted_clone)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [pool.submit(reader.materialize_component, root, "weights") for _ in range(8)]
        paths = [future.result(timeout=60).local_path for future in results]
    assert clone_calls == 1
    assert all(path == tmp_path / "r-cache" / f"{root.revision}.weights" for path in paths)

    # Warm reads execute zero git subprocesses.
    git_calls: list[tuple[str, ...]] = []
    real_run = GitClient.raw_output

    def spy_run(self: GitClient, command, **kwargs):
        git_calls.append(tuple(command))
        return real_run(self, command, **kwargs)

    monkeypatch.setattr(GitClient, "raw_output", spy_run)
    assert reader.snapshot_metadata(root)
    assert reader.materialize_component(root, "weights").local_path == paths[0]
    assert git_calls == []


@pytest.mark.integration
def test_artifact_backend_does_not_hold_global_lock_across_workspace_lock(tmp_path: Path, fake_git_lfs: None) -> None:
    remote = tmp_path / "artifacts.git"
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    backend_a = factory("alpha")
    backend_a.register(root_tree(tmp_path / "root-a", {"a.txt": "a"}), metadata={})
    factory("beta").register(root_tree(tmp_path / "root-b", {"b.txt": "b"}), metadata={})
    assert isinstance(backend_a, GitLFSRepositoryBackend)

    # The pool is entered first, so a failed check releases the lock before the pool joins a worker that waits on it.
    with ThreadPoolExecutor(max_workers=3) as pool, backend_a._workspace.lock:
        other = pool.submit(factory, "beta")
        has_reg = pool.submit(factory.has_registration, "alpha")
        listing = pool.submit(factory.list_registrations)
        assert other.result(timeout=60) is not None
        assert has_reg.result(timeout=60) is True
        assert set(listing.result(timeout=60)) == {"alpha", "beta"}


@pytest.mark.integration
def test_open_repository_uses_single_config_read_fast_path_for_configured_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reopening an already-configured clone checks LFS and clone fsync settings with one ``config --local -z --list``
    instead of rerunning ``git lfs install`` or setting ``core.hooksPath``, and routes removed, altered, or cleared
    configuration back through ``git lfs install``."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    backend = factory.build_backend("agent")
    assert backend._workspace.lfs_clean_configured is True

    # Reopen an already-configured clone: one config --list read, no lfs install or filter --get or clone fsync write.
    commands = GitCommands(monkeypatch)
    reopened = factory.build_backend("agent")
    assert reopened._workspace.lfs_clean_configured is True
    assert commands.named("lfs") == []
    assert [cmd for cmd in commands.commands if cmd[:3] == ("config", "--local", "-z")] == [
        ("config", "--local", "-z", "--list")
    ]
    assert not any(cmd[:3] == ("config", "--local", "core.hooksPath") for cmd in commands.commands)
    assert not any(
        cmd[:2] == ("--git-dir", str(reopened._workspace.clone_dir / ".git")) and "config" in cmd
        for cmd in commands.commands
    )

    # Removing a hook file triggers reinstall on the next open.
    hook = reopened._workspace.clone_dir / ".git" / "reef-hooks" / "pre-push"
    hook.unlink()
    commands.clear()
    factory.build_backend("agent")
    assert any(cmd[:2] == ("lfs", "install") for cmd in commands.commands)
    assert hook.is_file()

    # Altering hook content (while keeping it executable) routes through install so Git LFS rejects it loudly.
    hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    hook.chmod(0o755)
    commands.clear()
    with pytest.raises(ArtifactPublicationError):
        factory.build_backend("agent")
    assert any(cmd[:2] == ("lfs", "install") for cmd in commands.commands)
    hook.unlink()
    factory.build_backend("agent")
    assert hook.is_file()

    # Clearing a required LFS filter triggers reinstall on the next open.
    git_dir = str(reopened._workspace.clone_dir / ".git")
    run_git("--git-dir", git_dir, "config", "--local", "--unset", "filter.lfs.clean")
    commands.clear()
    factory.build_backend("agent")
    assert any(cmd[:2] == ("lfs", "install") for cmd in commands.commands)
    assert run_git("--git-dir", git_dir, "config", "--local", "--get", "filter.lfs.clean") == "git-lfs clean -- %f"

    # Case-sensitive subsection names remain distinct: filter.LFS.clean must not mask an empty filter.lfs.clean.
    run_git("--git-dir", git_dir, "config", "--local", "filter.lfs.clean", "")
    run_git("--git-dir", git_dir, "config", "--local", "filter.LFS.clean", "git-lfs clean -- %f")
    commands.clear()
    factory.build_backend("agent")
    assert any(cmd[:2] == ("lfs", "install") for cmd in commands.commands)
    assert run_git("--git-dir", git_dir, "config", "--local", "--get", "filter.lfs.clean") == "git-lfs clean -- %f"
    assert run_git("--git-dir", git_dir, "config", "--local", "--get", "filter.LFS.clean") == "git-lfs clean -- %f"


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="cross-process checkout locks use flock")
def test_git_cache_reclaims_cold_weights_but_retains_live_adapter_paths(tmp_path):
    remote = tmp_path / "artifacts.git"
    cache = tmp_path / "reader-cache"
    writer = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "writer", cache_dir=tmp_path / "published")
    reader = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "reader", cache_dir=cache)
    first = writer.register(root_tree(tmp_path / "first", {"adapter/model.bin": "weights"}), metadata={})
    saved = reader.materialize(first).local_path / "adapter"
    latest = first
    records = []
    for step in range(5):
        latest = writer.publish(root_tree(tmp_path / str(step), {"model.bin": str(step)}), expected_parent=latest)
        records.append(latest)
        assert (reader.materialize(latest).local_path / "model.bin").read_text() == str(step)
    # Serving retains the adapter subdirectory after the temporary Artifact goes out of scope.
    assert (saved / "model.bin").read_text() == "weights"
    assert not (cache / records[0].revision).exists()
    assert not (tmp_path / "published" / records[0].revision).exists()
    del saved
    assert (reader.materialize(records[0]).local_path / "model.bin").read_text() == "0"
    assert not (cache / first.revision).exists()


@pytest.mark.property
@pytest.mark.skipif(os.name == "nt", reason="cross-process checkout locks use flock")
@settings(max_examples=28, deadline=None)
@given(
    st.lists(st.booleans(), min_size=3, max_size=12),
    st.lists(st.booleans(), min_size=1, max_size=10),
    st.integers(0, 10),
)
@example([True, False, True], [False, True], 1)
@example([False] * 12, [True], 10)
def test_trim_and_forget_keep_every_checkout_until_its_last_reader_releases(retain, readers, release_first):
    from reef.artifact.git_lfs_cache import forget_checkout, pin_checkout, trim_checkouts

    with TemporaryDirectory() as root:
        cache = Path(root)
        content = cache / ("b" * 40)
        content.mkdir()
        markers = cache / ".checkouts"
        live = []
        for index, keep in enumerate(retain):
            entry = cache / (f"{index:040x}" + (".component" if index % 2 else ""))
            entry.mkdir()
            view = pin_checkout(entry)
            assert view is not None
            if keep:
                live.append(view / "adapter")
            del view
        trim_checkouts(markers)
        assert content.is_dir() and all(path.parent.is_dir() for path in live)
        assert sum(path.is_dir() for path in cache.iterdir()) <= 2 + len(live) + git_lfs_workspace.KEPT_UPLOADS
        target = cache / ("a" * 40 + ".component")
        target.mkdir()
        (target / "weights").write_text("model")
        paths = [pin_checkout(target) / "weights" if file else pin_checkout(target) for file in readers]
        del paths[:release_first]
        forget_checkout(target)
        while paths:
            trim_checkouts(markers)
            assert (target / "weights").read_text() == "model"
            assert (markers / target.name).stat().st_size
            paths.pop()
        assert not target.exists() and not (markers / target.name).exists()
        assert content.is_dir() and all(path.parent.is_dir() for path in live)


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="cross-process checkout locks use flock")
def test_scenario_cleanup_honors_a_second_services_checkout(tmp_path, fake_git_lfs):
    remote, cache = tmp_path / "artifacts.git", tmp_path / "cache"
    control = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "control", cache_dir=cache)
    reader = GitLFSRepositoryBackend("demo", remote, work_dir=tmp_path / "reader", cache_dir=cache)
    ref = control("demo").register(root_tree(tmp_path / "root", {"adapter/weights": "model"}), metadata={})
    weights = reader.materialize(ref).local_path / "adapter" / "weights"
    control.archive_registration("demo")
    control.forget_local_state("demo")
    assert weights.read_text() == "model"
    del weights
    assert not (cache / ref.revision).exists()
    assert not (cache / ".checkouts" / ref.revision).exists()


@pytest.mark.property
@pytest.mark.skipif(os.name == "nt", reason="cross-process checkout locks use flock")
@settings(max_examples=6, deadline=None)
@given(replacements=st.integers(0, 5))
@example(0)
@example(5)
def test_interrupted_retirement_retries_on_the_current_marker_after_replacement(replacements):
    import fcntl

    from reef.artifact.git_lfs_cache import forget_checkout, pin_checkout, trim_checkouts

    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        entry = Path(root) / ("d" * 40)
        entry.mkdir()
        marker = entry.parent / ".checkouts" / entry.name
        marker.parent.mkdir()
        marker.touch()
        flock = fcntl.flock
        readers = []
        remaining = replacements

        def competing_trim(fd, operation):
            nonlocal remaining
            if operation == fcntl.LOCK_SH and remaining:
                remaining -= 1
                marker.unlink()
                entry.rmdir()
                entry.mkdir()
                marker.touch()
                if not remaining:
                    readers.append(pin_checkout(entry))
            return flock(fd, operation)

        patch.setattr(fcntl, "flock", competing_trim)

        def interrupted(path):
            raise OSError("interrupted")

        with patch.context() as fail:
            fail.setattr(shutil, "rmtree", interrupted)
            if not replacements:
                (entry / "weights").write_text("model")
            forget_checkout(entry)
            if replacements:
                assert len(readers) == 1 and readers[0].is_dir() and marker.stat().st_size
                (entry / "weights").write_text("model")
                readers.clear()
        assert not entry.exists() and list(Path(root).rglob("weights"))
        trim_checkouts(marker.parent)
        assert not list(Path(root).rglob("weights"))
        assert not marker.exists() and not entry.exists()
        entry.mkdir()
        (entry / "weights").write_text("fresh")
        fresh = pin_checkout(entry)
        trim_checkouts(marker.parent)
        assert fresh is not None and (fresh / "weights").read_text() == "fresh"


@pytest.mark.property
@pytest.mark.skipif(os.name == "nt", reason="cross-process checkout locks use flock")
@given(copies=st.integers(1, 4), readers=st.integers(0, 3))
def test_inheriting_the_cleanup_descriptor_does_not_pin_a_deleted_checkout(copies, readers):
    from reef.artifact import git_lfs_cache as cache

    with TemporaryDirectory() as root, contextlib.ExitStack() as children:
        entry = Path(root) / ("e" * 40)
        entry.mkdir()
        marker = entry.parent / ".checkouts" / entry.name
        views = [cache.pin_checkout(entry) for _ in range(readers)]
        lock_marker = cache.lock_marker

        def inherited_lock(path):
            descriptor = lock_marker(path)
            # Like a child between fork and exec, each duplicate shares the cleanup worker's flock.
            for _ in range(copies):
                children.callback(os.close, os.dup(descriptor))
            return descriptor

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cache, "lock_marker", inherited_lock)
            cache.forget_checkout(entry)
        while views:
            assert entry.is_dir() and marker.stat().st_size
            views.pop()
        assert not entry.exists() and not marker.exists()
