"""The Git LFS backend reclaims the content of discarded, failed and rejected writes."""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import (
    Artifact,
    ArtifactNotFoundError,
    ArtifactPublicationError,
)
from reef.artifact.backend import StoredFiles
from reef.artifact.git_client import GitClient, RefUpdate
from reef.artifact.git_lfs import GitLFSArtifactBackend, GitLFSRepositoryBackend
from reef.artifact.git_lfs_objects import LocalLFSObjects
from reef.artifact.git_lfs_refs import encoded_scenario
from reef.artifact.git_lfs_workspace import GitWorkspace
from reef.core.snapshot import SnapshotRef
from tests.support.reef_git_lfs import copies_of, files_of, root_tree, run_git


@pytest.mark.integration
def test_a_discard_whose_answer_is_lost_still_deletes_the_refs_of_the_clone(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    files = root_tree(tmp_path / "files", {"AGENTS.md": "staged"}).local_path
    assert files is not None
    backend.contents.store("staged:1", files)
    commit = backend.contents.commit("staged:1")
    push = GitWorkspace.push

    def _answer_lost(workspace: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        push(workspace, *updates, atomic=atomic)
        raise ArtifactPublicationError("the answer of the push was lost")

    monkeypatch.setattr(GitWorkspace, "push", _answer_lost)
    backend.contents.discard("staged:1")
    clone = backend.contents.workspace.clone_dir
    assert commit not in run_git("for-each-ref", "--format=%(objectname)", "refs/reef-commits/", cwd=clone).split()


@pytest.mark.integration
def test_a_discard_that_cannot_mark_the_cache_entry_still_deletes_the_ref(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    files = root_tree(tmp_path / "files", {"AGENTS.md": "staged"}).local_path
    assert files is not None
    backend.contents.store("staged:1", files)
    # The read makes the cache entry that the discard marks.
    backend.contents.materialize("staged:1")

    files_again = root_tree(tmp_path / "files-again", {"AGENTS.md": "staged again"}).local_path
    assert files_again is not None
    backend.contents.store("staged:2", files_again)
    backend.contents.materialize("staged:2")

    def _refused(path: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    # The marker cannot be written, or the cache directory cannot be read.
    for name, method in (("staged:1", "touch"), ("staged:2", "is_dir")):
        with monkeypatch.context() as patched:
            patched.setattr(Path, method, _refused)
            backend.contents.discard(name)
        with pytest.raises(ArtifactNotFoundError):
            backend.contents.commit(name)
    assert caplog.text.count("cannot mark the discarded content") == 2


@pytest.mark.integration
def test_discard_all_marks_the_cache_entries_before_it_deletes_the_refs(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    files = root_tree(tmp_path / "files", {"AGENTS.md": "staged"}).local_path
    assert files is not None
    backend.contents.store("staged:1", files)
    commit = backend.contents.commit("staged:1")
    backend.contents.materialize("staged:1")

    def refused(self: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        raise ArtifactPublicationError("push refused")

    monkeypatch.setattr(GitWorkspace, "push", refused)
    with pytest.raises(ArtifactPublicationError):
        backend.contents.discard_all()
    # A retry finds the ref again; a marker beside an entry whose ref stays removes nothing.
    assert (backend.contents.workspace.cache_dir / f"{commit}.discarded").exists()
    assert backend.contents.commit("staged:1") == commit


@pytest.mark.integration
def test_a_discard_deletes_the_refs_of_the_clone_that_keep_the_content(tmp_path: Path, fake_git_lfs: None) -> None:
    def clone_commits(backend: GitLFSRepositoryBackend) -> list[str]:
        clone = backend.contents.workspace.clone_dir
        return run_git("for-each-ref", "--format=%(objectname)", "refs/reef-commits/", cwd=clone).split()

    writer, reader = (
        GitLFSRepositoryBackend(
            "agent", tmp_path / "artifacts.git", work_dir=tmp_path / name / "work", cache_dir=tmp_path / name / "cache"
        )
        for name in ("writer", "reader")
    )
    files = root_tree(tmp_path / "files", {"AGENTS.md": "staged"}).local_path
    assert files is not None
    writer.contents.store("staged:1", files)
    commit = writer.contents.commit("staged:1")
    assert files_of(reader.contents.materialize("staged:1")) == {"AGENTS.md": "staged"}
    assert commit in clone_commits(writer) and commit in clone_commits(reader)
    writer.contents.discard("staged:1")
    assert commit not in clone_commits(writer)
    # The objects of the forgotten commit can be reused: a store of the same files and a read of them still work.
    writer.contents.store("staged:2", files)
    assert files_of(writer.contents.materialize("staged:2")) == {"AGENTS.md": "staged"}


@pytest.mark.integration
def test_a_store_whose_push_fails_keeps_no_ref_of_the_clone(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    files = root_tree(tmp_path / "files", {"AGENTS.md": "staged"}).local_path
    assert files is not None
    clone = backend.contents.workspace.clone_dir

    def refused(self: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        raise ArtifactPublicationError("push refused")

    with monkeypatch.context() as patch:
        patch.setattr(GitWorkspace, "push", refused)
        with pytest.raises(ArtifactPublicationError, match="push refused"):
            backend.contents.store("staged:1", files)
    assert run_git("for-each-ref", "refs/reef-commits/", cwd=clone) == ""
    with pytest.raises(ArtifactNotFoundError):
        backend.contents.commit("staged:1")
    backend.contents.store("staged:1", files)
    assert files_of(backend.contents.materialize("staged:1")) == {"AGENTS.md": "staged"}


@pytest.mark.parametrize("by_name", [False, True])
def test_a_publication_whose_push_fails_keeps_no_ref_of_the_clone(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch, by_name: bool
) -> None:
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    root = backend.register(root_tree(tmp_path / "root"), metadata={})
    files = root_tree(tmp_path / "files", {"AGENTS.md": "published"}).local_path
    assert files is not None
    backend.contents.store("staged:1", files)
    clone = backend._workspace.clone_dir
    kept = run_git("for-each-ref", "refs/reef-commits/", cwd=clone)

    def refused(self: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        raise ArtifactPublicationError("push refused")

    with monkeypatch.context() as patch:
        patch.setattr(GitWorkspace, "push", refused)
        with pytest.raises(ArtifactPublicationError, match="push refused"):
            if by_name:
                backend.publish_stored(
                    StoredFiles(content="staged:1"), metadata={"artifact_id": "a1"}, expected_parent=root
                )
            else:
                backend.publish(Artifact.local(files), expected_parent=root)
    assert run_git("for-each-ref", "refs/reef-commits/", cwd=clone) == kept
    assert backend.current() == root


def object_bytes(repository: Path) -> int:
    """The bytes of the LFS objects that the local ``repository`` holds."""
    return sum(path.stat().st_size for path in (repository / "lfs" / "objects").rglob("*") if path.is_file())


@pytest.mark.integration
def test_discard_all_reclaims_only_weights_unused_by_other_scenarios(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    run_git("init", "--bare", "-q", str(remote))
    # A file URL names a local repository too, so its objects are reclaimed.
    backend = GitLFSRepositoryBackend.factory(
        remote.as_uri(), work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    first, second = backend("first").contents, backend("second").contents
    export = tmp_path / "export"
    export.mkdir()
    weights = export / "model.safetensors"
    weights.write_bytes(b"shared")
    first.store("shared", export)
    second.store("shared", export)
    weights.unlink()
    weights.write_bytes(b"private")
    first.store("private", export)
    assert object_bytes(remote) == len(b"shared") + len(b"private")

    first.discard_all()

    assert object_bytes(remote) == len(b"shared")
    assert (second.materialize("shared") / weights.name).read_bytes() == b"shared"


@pytest.mark.integration
def test_discarded_content_leaves_no_lfs_object_and_no_copy_on_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the committed checkpoint survives reclamation.

    The trainer keeps no copy. Discarding a checkpoint leaves its files available until the first sweep.
    The second sweep removes local cache entries that another process could still read during the first.
    """
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    byte_count = 64 * 1024 + 1  # Distinguish the weights from fixed-size Git files.
    jobs = ("job:cached", "job:committed", "job:uncached")
    remote = tmp_path / "artifacts.git"

    def factory(name: str) -> GitLFSArtifactBackend:
        return GitLFSRepositoryBackend.factory(
            remote, work_dir=tmp_path / name / "work", cache_dir=tmp_path / name / "cache"
        )

    training_factory, control_factory = factory("training"), factory("control")
    training, control = training_factory("agent"), control_factory("agent")
    root = control.register(root_tree(tmp_path / "root", {"config.json": "{}"}), metadata={})
    export = tmp_path / "export"
    for job in jobs:
        export.mkdir()
        (export / "model.safetensors").write_bytes(job.encode().ljust(byte_count, b"0"))
        training.contents.store(job, export)
        shutil.rmtree(export)
    assert copies_of(tmp_path / "training", byte_count) == 0
    published = control.publish_stored(
        StoredFiles(content="job:committed"), metadata={"artifact_id": "a1"}, expected_parent=root
    )
    # An admission check made a discarded checkpoint local in control.
    committed = (control.contents.materialize("job:committed") / "model.safetensors").read_bytes()
    control.contents.materialize("job:cached")
    assert object_bytes(remote) == len(jobs) * byte_count
    assert copies_of(tmp_path, byte_count) == len(jobs)

    for job in jobs:
        control.contents.discard(job)
    assert object_bytes(remote) == len(jobs) * byte_count
    control_factory.reclaim_discarded()
    assert object_bytes(remote) == byte_count
    # The cache entry of job:cached keeps its bytes until the next sweep.
    assert copies_of(tmp_path / "control", byte_count) == 2
    control_factory.reclaim_discarded()
    assert copies_of(tmp_path / "control", byte_count) == 0
    assert copies_of(tmp_path, byte_count) == 1
    served = factory("inference")("agent").materialize(published).local_path
    assert served is not None and (served / "model.safetensors").read_bytes() == committed


@pytest.mark.integration
@pytest.mark.parametrize(
    ("writer", "starts"),
    [
        ("store of new bytes", "before the pass"),
        ("store of the discarded bytes", "during the scan"),
        ("publish of stored files", "during the scan"),
        ("publish of new files", "before the pass"),
    ],
)
def test_a_reclamation_removes_no_object_that_a_write_makes_a_ref_reference(
    writer: str, starts: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write makes a ref reference LFS objects: ``GitLFSContents.store`` and ``publish`` store them and then move a
    ref, and ``publish_parts`` reads the trees of stored content and pushes a snapshot of them without an upload. A
    reclamation can see such objects with no ref: the new content's, the object that the store found in the
    repository, or the object of content that is discarded after the publish read its trees. When the write holds the
    lock at the start of the pass, or starts during the scan, the pass removes nothing. The next pass removes only
    what no ref references."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"

    def backend(name: str) -> GitLFSRepositoryBackend:
        return GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / name / "work", cache_dir=tmp_path / name)

    training, publisher, control = backend("training"), backend("publisher"), backend("control")
    root = control.register(root_tree(tmp_path / "root", {"config.json": "{}"}), metadata={})
    old_weights = os.urandom(4096)
    writes_new_bytes = writer in ("store of new bytes", "publish of new files")
    new_weights = os.urandom(4096) if writes_new_bytes else old_weights
    for name, weights in (("old", old_weights), ("new", new_weights)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(weights)
    training.contents.store("job:old", tmp_path / "old")
    stores = writer.startswith("store")
    writer_work_dir = (tmp_path / ("training" if stores else "publisher") / "work").resolve()

    def write() -> None:
        if stores:
            training.contents.store("job:new", tmp_path / "new")
        elif writes_new_bytes:
            publisher.publish(Artifact.local(tmp_path / "new", artifact_id="a1"), expected_parent=root)
        else:
            publisher.publish_stored(
                StoredFiles(content="job:old"), metadata={"artifact_id": "a1"}, expected_parent=root
            )

    pushing, release = Event(), Event()
    push = GitWorkspace.push

    def paused_push(workspace: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        # The repository holds the objects of the write then, and no ref references them yet.
        if workspace.work_dir == writer_work_dir and all(update.commit is not None for update in updates):
            pushing.set()
            assert release.wait(30)
        push(workspace, *updates, atomic=atomic)

    def objects() -> set[str]:
        return {path.name for path in (remote / "lfs" / "objects").rglob("*/*/*")}

    class WriteDuringScan(GitClient):
        """Starts the write after the pass read the write count, and ends it after the scan."""

        def run(
            self,
            command: Sequence[str],
            *,
            cwd: Path | None = None,
            source_error: bool = False,
            input_text: str | None = None,
            environment: Mapping[str, str] | None = None,
        ) -> str:
            started = pool.submit(write)
            assert pushing.wait(30)
            control.contents.discard("job:old")
            listed = super().run(
                command, cwd=cwd, source_error=source_error, input_text=input_text, environment=environment
            )
            # The scan sees no ref that references an object: job:old is discarded, and the write's ref waits.
            assert listed == ""
            release.set()
            started.result(timeout=30)
            return listed

    lfs_objects = LocalLFSObjects(remote)
    monkeypatch.setattr(GitWorkspace, "push", paused_push)
    with ThreadPoolExecutor(1) as pool:
        if starts == "before the pass":
            started = pool.submit(write)
            assert pushing.wait(30)
            control.contents.discard("job:old")
            held = objects()
            assert lfs_objects.reclaim(GitClient(tmp_path)) is None
            assert objects() == held
            release.set()
            started.result(timeout=30)
        else:
            held = objects() | {hashlib.sha256(new_weights).hexdigest()}
            assert lfs_objects.reclaim(WriteDuringScan(tmp_path)) is None
            assert objects() == held

    removed = lfs_objects.reclaim(GitClient(tmp_path))
    assert removed == ((hashlib.sha256(old_weights).hexdigest(),) if writes_new_bytes else ())
    if stores:
        assert (control.contents.materialize("job:new") / "model.safetensors").read_bytes() == new_weights
    else:
        published = backend("reader").materialize(control.current()).local_path
        assert published is not None and (published / "model.safetensors").read_bytes() == new_weights


# Fixes: ae07274bb
@pytest.mark.integration
@settings(max_examples=3, deadline=None)
@given(st.integers(64 * 1024, 192 * 1024))
@example(64 * 1024 + 17)
def test_register_and_publish_keep_no_lfs_objects_in_the_clone_and_allow_reclamation(byte_count: int) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        publish_and_reclaim_lfs_objects(Path(directory), monkeypatch, byte_count)


def publish_and_reclaim_lfs_objects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, byte_count: int) -> None:
    """register() and publish() store LFS objects in the local bare repo itself, so the scenario clone holds none:
    reclamation frees unreferenced weights while the bare repo and checkouts keep the bytes."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    work_dir = tmp_path / "work"
    cache_dir = tmp_path / "cache"
    backend = GitLFSRepositoryBackend.factory(remote, work_dir=work_dir, cache_dir=cache_dir)("agent")
    clone_objects = work_dir / encoded_scenario("agent") / "repository" / ".git" / "lfs" / "objects"
    remote_objects = remote / "lfs" / "objects"

    root_dir = tmp_path / "root"
    root_dir.mkdir()
    root_weights = b"root-weights:".ljust(byte_count, b"r")
    (root_dir / "model.safetensors").write_bytes(root_weights)
    root_oid = hashlib.sha256(root_weights).hexdigest()
    root_artifact = Artifact.local(root_dir)
    root = backend.register(root_artifact, metadata={})
    assert not list(clone_objects.rglob("*/*/*"))
    assert (remote_objects / root_oid[:2] / root_oid[2:4] / root_oid).read_bytes() == root_weights

    direct_dir = tmp_path / "direct"
    direct_dir.mkdir()
    direct_weights = b"direct-weights:".ljust(byte_count + 1, b"d")
    (direct_dir / "model.safetensors").write_bytes(direct_weights)
    direct_oid = hashlib.sha256(direct_weights).hexdigest()
    direct_artifact = Artifact.local(direct_dir)
    direct = backend.publish(direct_artifact, expected_parent=root)
    assert not list(clone_objects.rglob("*/*/*"))
    assert (remote_objects / direct_oid[:2] / direct_oid[2:4] / direct_oid).read_bytes() == direct_weights

    target_file = tmp_path / "targets" / "model.safetensors"
    target_file.parent.mkdir()
    linked_weights = b"linked-weights:".ljust(byte_count + 2, b"l")
    target_file.write_bytes(linked_weights)
    linked_oid = hashlib.sha256(linked_weights).hexdigest()
    linked_dir = tmp_path / "linked"
    linked_dir.mkdir()
    (linked_dir / "model.safetensors").symlink_to(target_file)
    linked_artifact = Artifact.local(linked_dir)
    linked = backend.publish(linked_artifact, expected_parent=direct)

    assert not list(clone_objects.rglob("*/*/*"))
    fresh = GitLFSRepositoryBackend.factory(
        remote, work_dir=tmp_path / "fresh-work", cache_dir=tmp_path / "fresh-cache"
    )("agent")
    for ref, oid, expected in (
        (root, root_oid, root_weights),
        (direct, direct_oid, direct_weights),
        (linked, linked_oid, linked_weights),
    ):
        assert not (clone_objects / oid[:2] / oid[2:4] / oid).exists()
        assert (remote_objects / oid[:2] / oid[2:4] / oid).read_bytes() == expected
        cached = backend.materialize(ref).local_path
        assert cached is not None and (cached / "model.safetensors").read_bytes() == expected
        cloned = fresh.materialize(ref).local_path
        assert cloned is not None and (cloned / "model.safetensors").read_bytes() == expected

    # Remove every ref and copy of the non-linked published snapshot and confirm reclamation frees its bytes.
    run_git("--git-dir", str(remote), "update-ref", "-d", backend.artifact_ref_name(direct_artifact.artifact_id))
    run_git("--git-dir", str(remote), "update-ref", "-d", backend.artifact_ref_name(linked_artifact.artifact_id))
    run_git("--git-dir", str(remote), "update-ref", backend.ref_name, root.revision)
    for directory in (
        direct_dir,
        cache_dir / direct.revision,
        tmp_path / "fresh-cache" / direct.revision,
        cache_dir / linked.revision,
        tmp_path / "fresh-cache" / linked.revision,
    ):
        shutil.rmtree(directory)
    reclaimed = LocalLFSObjects(remote).reclaim(GitClient(tmp_path))
    assert reclaimed == tuple(sorted((direct_oid, linked_oid)))
    assert LocalLFSObjects(remote).reclaim(GitClient(tmp_path)) == ()
    assert (remote_objects / root_oid[:2] / root_oid[2:4] / root_oid).read_bytes() == root_weights
    assert copies_of(tmp_path, len(direct_weights)) == 0
    assert not (remote_objects / direct_oid[:2] / direct_oid[2:4] / direct_oid).exists()
    assert not (remote_objects / linked_oid[:2] / linked_oid[2:4] / linked_oid).exists()


@pytest.mark.integration
def test_the_lfs_objects_of_a_rejected_registration_are_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a concurrent registration wins the scenario head, no ref references the objects of the losing root, and
    the losing clone holds none."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    loser_work = tmp_path / "loser-work"
    loser = GitLFSRepositoryBackend.factory(remote, work_dir=loser_work, cache_dir=tmp_path / "loser-cache")("agent")
    winner = GitLFSRepositoryBackend.factory(
        remote, work_dir=tmp_path / "winner-work", cache_dir=tmp_path / "w-cache"
    )("agent")
    clone_objects = loser_work / encoded_scenario("agent") / "repository" / ".git" / "lfs" / "objects"

    winner_dir = tmp_path / "winner"
    winner_dir.mkdir()
    winner_weights = b"winner-weights" * 512
    (winner_dir / "model.safetensors").write_bytes(winner_weights)

    loser_dir = tmp_path / "loser"
    loser_dir.mkdir()
    loser_weights = b"loser-weights" * 512
    (loser_dir / "model.safetensors").write_bytes(loser_weights)
    loser_oid = hashlib.sha256(loser_weights).hexdigest()

    push = GitWorkspace.push
    winner_ref: list[SnapshotRef] = []

    def win_first(workspace: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        if workspace.work_dir == (loser_work / encoded_scenario("agent")).resolve() and not winner_ref:
            winner_ref.append(winner.register(Artifact.local(winner_dir), metadata={}))
        push(workspace, *updates, atomic=atomic)

    monkeypatch.setattr(GitWorkspace, "push", win_first)
    returned = loser.register(Artifact.local(loser_dir), metadata={})

    assert len(winner_ref) == 1
    assert returned == winner_ref[0]
    assert not list(clone_objects.rglob("*/*/*"))
    # The binding of the losing root went with its head: the remote made both updates or none.
    assert loser_oid in {path.name for path in (remote / "lfs" / "objects").rglob("*/*/*")}
    shutil.rmtree(loser_dir)
    assert LocalLFSObjects(remote).reclaim(GitClient(tmp_path)) == (loser_oid,)
    materialized = loser.materialize(returned).local_path
    assert materialized is not None and (materialized / "model.safetensors").read_bytes() == winner_weights
