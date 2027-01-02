from __future__ import annotations

import base64
import contextlib
import errno
import hashlib
import json
import logging
import os
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact import git_lfs_clone, git_lfs_local, git_lfs_objects, git_lfs_tree, git_lfs_workspace
from reef.artifact.artifact import (
    Artifact,
    ArtifactConflictError,
    ArtifactError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
)
from reef.artifact.backend import DefaultStart, RepositoryBackend, RepositoryBackendContext, StoredFiles
from reef.artifact.composite import compose_snapshot, link_or_copy
from reef.artifact.git_client import GitClient, RefUpdate
from reef.artifact.git_lfs import GitLFSArtifactBackend, GitLFSRepositoryBackend
from reef.artifact.git_lfs_clone import local_directory
from reef.artifact.git_lfs_contents import token_config
from reef.artifact.git_lfs_objects import LocalLFSObjects
from reef.artifact.git_lfs_refs import HUB_REFS, encoded_scenario
from reef.artifact.git_lfs_tree import same_file
from reef.artifact.git_lfs_workspace import WORKSPACE_LOCKS, GitWorkspace
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.core.plugins import PluginConfigError
from reef.core.snapshot import SnapshotRef
from reef.storage import durable_files
from tests.support.git_lfs import GitLFSServer
from tests.support.polling import became_true


def link_model_files(snapshot: Path, directory: Path) -> None:
    """Put the model files of ``snapshot`` into ``directory`` as hard links where the file system allows, as an
    import of a local model directory stores them."""
    shutil.copytree(snapshot, directory, dirs_exist_ok=True, copy_function=link_or_copy)


def root_tree(directory: Path, files: dict[str, str] | None = None) -> Artifact:
    """An unpublished root snapshot in ``directory`` that holds ``files``."""
    directory.mkdir(parents=True)
    for relative, text in (files or {}).items():
        (directory / relative).parent.mkdir(parents=True, exist_ok=True)
        (directory / relative).write_text(text)
    return Artifact.local(directory)


def run_git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.mark.integration
def test_artifact_identity_survives_publication_and_a_fresh_git_cache(tmp_path: Path, fake_git_lfs: None) -> None:
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("math", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    root = root_tree(tmp_path / "root", {"rules.md": "initial"})
    initial = backend.register(root, metadata={})
    recovered = GitLFSRepositoryBackend(
        "math", remote, work_dir=tmp_path / "recovered-work", cache_dir=tmp_path / "recovered-cache"
    )
    assert recovered.current() == initial
    candidate = root_tree(tmp_path / "candidate", {"rules.md": "updated"})
    identity = candidate.artifact_id
    published = backend.publish(candidate, expected_parent=initial)
    assert backend.materialize(initial).artifact_id == root.artifact_id
    assert backend.materialize(published).artifact_id == identity
    assert identity not in (candidate.ref.revision, published.revision)

    # The batch lookup comes first: it fetches the commits that the earlier clone lacks.
    assert recovered.artifact_snapshots({root.artifact_id, identity, "artifact:missing"}) == {
        root.artifact_id: initial,
        identity: published,
    }
    assert recovered.artifact_snapshots(set()) == {}
    assert recovered.materialize(recovered.current()).artifact_id == identity
    assert recovered.resolve_artifact(identity).artifact_id == identity
    assert recovered.resolve_artifact(root.artifact_id).artifact_id == root.artifact_id
    assert recovered.materialize(recovered.resolve_snapshot(initial.revision)).artifact_id == root.artifact_id


COMMIT = "a" * 40


@pytest.mark.parametrize(
    ("name", "commit", "expected"),
    [
        ("refs/bad name", COMMIT, None),
        ("refs/reef/a..b", COMMIT, None),
        ("refs/reef/x.lock", COMMIT, None),
        ("refs/reef/.hidden", COMMIT, None),
        ("refs/reef/", COMMIT, None),
        ("refs/reef/a:b", COMMIT, None),
        ("heads/main", COMMIT, None),
        ("refs/reef/x", "HEAD", None),
        ("refs/reef/x", COMMIT[:12], None),
        ("refs/reef/x", COMMIT, "invalid"),
        ("refs/reef/x", None, "HEAD"),
    ],
)
def test_a_ref_update_refuses_a_name_or_commit_that_is_not_full(
    name: str, commit: str | None, expected: str | None
) -> None:
    with pytest.raises(ValueError, match="a ref update"):
        RefUpdate(name, commit, expected)


@pytest.mark.parametrize("expected", [None, "", COMMIT, "b" * 64])
def test_a_ref_update_takes_a_full_name_and_full_commit_ids(expected: str | None) -> None:
    for name in ("refs/reef/scenarios/bWF0aA", "refs/tags/reef/releases/" + COMMIT, "refs/reef-commits/" + COMMIT):
        assert RefUpdate(name, COMMIT, expected).name == name
        subprocess.run(("git", "check-ref-format", name), check=True)
    assert RefUpdate("refs/reef/x", None, expected).commit is None


@pytest.mark.integration
@pytest.mark.parametrize("revision", ["../outside", "unresolved", "HEAD"])
def test_a_snapshot_that_is_no_commit_id_names_no_cached_checkout(tmp_path: Path, revision: str) -> None:
    cache = tmp_path / "cache"
    backend = GitLFSRepositoryBackend("math", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=cache)
    backend.register(root_tree(tmp_path / "root"), metadata={})
    # A directory that exists is served without Git, so the name alone must be refused.
    (cache / revision).mkdir(exist_ok=True)
    ref = SnapshotRef(revision, None)
    with pytest.raises(ArtifactNotFoundError, match="full commit ID"):
        backend.materialize(ref)
    with pytest.raises(ArtifactNotFoundError, match="full commit ID"):
        backend.materialize_component(ref, "harness")
    with pytest.raises(ArtifactNotFoundError, match="full commit ID"):
        backend.materialize_component_files(ref, None, ("rules.md",))


# Fixes: bee3d3235
@pytest.mark.integration
@pytest.mark.usefixtures("fake_git_lfs")
@settings(max_examples=10, deadline=None)
@given(st.binary(min_size=40, max_size=40), st.integers(0, 39))
@example(bytes.fromhex("0123456789abcdef" * 5), 39)
def test_checkout_names_require_the_entire_commit_id(digits: bytes, offset: int) -> None:
    with TemporaryDirectory() as directory:
        check_checkout_names(Path(directory), digits, offset)


def check_checkout_names(tmp_path: Path, digits: bytes, offset: int) -> None:
    cache = tmp_path / "cache"
    backend = GitLFSRepositoryBackend("math", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=cache)
    for width in range(1, 81):
        revision = digits.hex()[:width]
        if width in {40, 64}:
            assert backend.checkout_path(revision) == cache / revision
        else:
            with pytest.raises(ArtifactNotFoundError, match="full commit ID"):
                backend.checkout_path(revision)
    for width in (40, 64):
        revision = digits.hex()[:width]
        for position in (offset, width - 1 - offset):
            label = revision[:position] + "g" + revision[position + 1 :]
            with pytest.raises(ArtifactNotFoundError, match="full commit ID"):
                backend.checkout_path(label)
    for name in ("main", "release", "a" * 39 + "g", "g" + "b" * 63):
        with pytest.raises(ArtifactNotFoundError, match="full commit ID"):
            backend.checkout_path(name)


@pytest.mark.parametrize("storage", ["memory", "git"])
def test_artifact_id_binding_is_immutable_and_scoped_to_its_scenario(
    tmp_path: Path, fake_git_lfs: None, storage: str
) -> None:
    backend: RepositoryBackend
    other: RepositoryBackend
    if storage == "git":
        remote = tmp_path / "artifacts.git"
        backend = GitLFSRepositoryBackend("one", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
        other = GitLFSRepositoryBackend(
            "two", remote, work_dir=tmp_path / "other-work", cache_dir=tmp_path / "other-cache"
        )
    else:
        backend = InMemoryRepositoryBackend("one", directory=tmp_path / "store")
        other = InMemoryRepositoryBackend("two", directory=tmp_path / "other-store")
    root = root_tree(tmp_path / "root", {"rules.md": "original"})
    head = backend.register(root, metadata={})
    candidate = root_tree(tmp_path / "candidate", {"rules.md": "updated"})
    published = backend.publish(candidate, expected_parent=head)
    repeated = backend.publish(candidate, expected_parent=published)
    assert backend.artifact_snapshots({candidate.artifact_id, "artifact:missing"}) == {
        candidate.artifact_id: published
    }
    resolved = backend.resolve_artifact(candidate.artifact_id)
    assert resolved.artifact_id == candidate.artifact_id
    assert resolved.local_path is not None
    assert (resolved.local_path / "rules.md").read_text() == "updated"
    with pytest.raises(ArtifactNotFoundError):
        other.resolve_artifact(candidate.artifact_id)
    changed = root_tree(tmp_path / "changed", {"rules.md": "different"})
    conflicting = Artifact(
        changed.ref,
        None,
        local_path=changed.local_path,
        metadata=candidate.metadata,
        artifact_id=candidate.artifact_id,
    )
    with pytest.raises(ArtifactConflictError, match="already names different"):
        backend.publish(conflicting, expected_parent=repeated)
    assert backend.current() == repeated
    assert (backend.resolve_artifact(candidate.artifact_id).local_path / "rules.md").read_text() == "updated"


@pytest.mark.integration
def test_each_scenario_registers_its_own_root_snapshot_with_no_parent(tmp_path: Path, fake_git_lfs: None) -> None:
    """A registration pushes a commit with no parent to the scenario's ref; a second registration of the scenario
    stores nothing and gets the winner's head; another scenario gets a distinct root. No shared ref exists."""
    remote = tmp_path / "artifacts.git"
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    first = factory("first")
    assert first.metadata() is None
    files = {"pi-agent/AGENTS.md": "seed rules\n", "pi-agent/skills/a/SKILL.md": "# a\n"}
    root = first.register(root_tree(tmp_path / "first-root", files), metadata={"m": 1})
    assert root.parent_revision is None
    assert run_git("--git-dir", str(remote), "rev-list", "--parents", "-n", "1", root.revision) == root.revision
    assert first.current() == root and first.metadata() == {"m": 1}
    tree = first.materialize(root).local_path
    assert tree is not None
    assert (tree / "pi-agent" / "AGENTS.md").read_text(encoding="utf-8") == "seed rules\n"
    assert (tree / "pi-agent" / "skills" / "a" / "SKILL.md").read_text(encoding="utf-8") == "# a\n"
    assert json.loads((tree / "reef-artifact.json").read_text(encoding="utf-8"))["source"] == {"kind": "root"}

    late = factory("first").register(root_tree(tmp_path / "late-root", {"x": "late"}), metadata={"m": 2})
    assert late == root and first.metadata() == {"m": 1}
    other = factory("second").register(root_tree(tmp_path / "second-root", files), metadata={})
    assert other.revision != root.revision and other.parent_revision is None
    assert "refs/reef/base" not in run_git("--git-dir", str(remote), "for-each-ref", "--format=%(refname)")
    assert first.resolve_snapshot(root.revision) == root


# Fixes: fc796226a
@pytest.mark.integration
@pytest.mark.usefixtures("fake_git_lfs")
@settings(max_examples=3, deadline=None)
@given(
    st.lists(st.sampled_from(["example", "examples", "agent jobs"]), min_size=1, max_size=3),
    st.sampled_from(["work", "var/work", "nested dir/store"]),
)
@example(["example"], "work")
@example(["example", "agent jobs"], "nested dir/store")
def test_configured_factory_uses_relative_directories_below_the_top_of_a_git_work_tree(
    folders: list[str], storage: str
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        publish_below_checkout(Path(directory), monkeypatch, folders, storage)


def publish_below_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folders: list[str], storage: str) -> None:
    example = (tmp_path / "checkout").joinpath(*folders)
    example.mkdir(parents=True)
    run_git("init", str(tmp_path / "checkout"))
    monkeypatch.chdir(example)
    context = RepositoryBackendContext(
        work_dir=Path(storage, "artifact-work"), cache_dir=Path(storage, "artifact-cache")
    )
    config = {"repository": f"{storage}/artifacts.git"}
    factory = GitLFSArtifactBackend.from_config(config, context=context)
    backend = factory("math")
    assert factory.list_registrations() == ()
    root = backend.register(root_tree(tmp_path / "root", {"rules.md": "seed rules\n"}), metadata={})
    published = backend.publish(root_tree(tmp_path / "next", {"rules.md": "new rules\n"}), expected_parent=root)
    materialized = backend.materialize(published).local_path
    assert (example / storage / "artifacts.git").is_dir()
    assert materialized is not None and materialized.resolve().is_relative_to(
        (example / storage / "artifact-cache").resolve()
    )
    assert (materialized / "rules.md").read_text() == "new rules\n"

    def fetch_manifest(self: GitLFSRepositoryBackend) -> None:
        raise AssertionError("the listing reads the manifest of a scenario that the repository lists")

    with monkeypatch.context() as patched:
        patched.setattr(GitLFSRepositoryBackend, "metadata", fetch_manifest)
        assert factory.list_registrations() == ("math",)

    restarted = GitLFSArtifactBackend.from_config(config, context=context)

    assert restarted.list_registrations() == ("math",)
    assert restarted.has_registration("math") and not restarted.has_registration("other")
    resumed = restarted("math")
    assert resumed.current() == published
    next_ref = resumed.publish(root_tree(tmp_path / "more", {"rules.md": "changed"}), expected_parent=published)
    assert backend.current() == next_ref
    assert next_ref.parent_revision == published.revision


@pytest.mark.integration
@pytest.mark.parametrize("repository", ["https://git.example/repository", "git@example:repository"])
def test_configured_factory_keeps_a_remote_location(repository: str, tmp_path: Path, fake_git_lfs: None) -> None:
    context = RepositoryBackendContext(work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")

    factory = GitLFSArtifactBackend.from_config({"repository": repository}, context=context)

    assert factory._repository == repository


@pytest.mark.parametrize(
    ("config", "message"),
    [({}, "repository is required"), ({"repository": " "}, "non-empty"), ({"repository": "a", "url": "b"}, "url")],
)
def test_configured_factory_refuses_an_invalid_config(config: dict[str, str], message: str, tmp_path: Path) -> None:
    context = RepositoryBackendContext(work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")

    with pytest.raises(PluginConfigError, match=message):
        GitLFSArtifactBackend.from_config(config, context=context)
    assert not (tmp_path / "work").exists()


@pytest.mark.integration
def test_local_repository_bootstrap_recovers_after_missing_git_lfs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_git = shutil.which("git")
    assert real_git is not None
    executable_dir = tmp_path / "bin"
    executable_dir.mkdir()
    git = executable_dir / "git"
    git.write_text(f'#!/bin/sh\nexec {real_git} "$@"\n')
    git.chmod(0o755)
    monkeypatch.setenv("PATH", str(executable_dir))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)

    remote = tmp_path / "artifacts.git"
    with pytest.raises(ArtifactSourceError, match="git lfs version"):
        GitLFSRepositoryBackend.factory(
            remote,
            work_dir=tmp_path / "failed-work",
            cache_dir=tmp_path / "failed-cache",
        )
    assert not remote.exists()
    assert not (tmp_path / "failed-work").exists()
    assert not (tmp_path / "failed-cache").exists()

    # Recreate the empty directory left by constructors from before this fix.
    subprocess.run([real_git, "init", "--bare", str(remote)], check=True, capture_output=True)

    git_lfs = executable_dir / "git-lfs"
    git_lfs.write_text("#!/bin/sh\nexit 0\n")
    git_lfs.chmod(0o755)
    backend_factory = GitLFSRepositoryBackend.factory(
        remote,
        work_dir=tmp_path / "retry-work",
        cache_dir=tmp_path / "retry-cache",
    )
    backend = backend_factory("math")

    root = backend.register(root_tree(tmp_path / "root"), metadata={})
    assert run_git("--git-dir", str(remote), "rev-parse", backend.ref_name) == root.revision


# Fixes: f30a5b3d8
@pytest.mark.integration
@pytest.mark.usefixtures("fake_git_lfs")
@settings(max_examples=4, deadline=None)
@given(st.lists(st.integers(0, 9999), min_size=2, max_size=4, unique=True))
@example([0, 1])
@example([12, 17, 9])
def test_concurrent_registrations_of_one_scenario_make_one_root(contenders: list[int]) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        register_competing_roots(Path(directory), monkeypatch, contenders)


def register_competing_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contenders: list[int]) -> None:
    remote = tmp_path / "artifacts.git"
    backends = [
        GitLFSRepositoryBackend("scenario", remote, work_dir=tmp_path / f"work-{n}", cache_dir=tmp_path / f"cache-{n}")
        for n in contenders
    ]
    # Every registration reaches the push before any head exists, so all but one push will be refused.
    all_pushing = threading.Barrier(len(contenders))
    push = GitWorkspace.push

    def push_together(workspace: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        if any(update.name == backends[0].ref_name for update in updates):
            all_pushing.wait(timeout=30)
        push(workspace, *updates, atomic=atomic)

    monkeypatch.setattr(GitWorkspace, "push", push_together)

    def register(index: int) -> SnapshotRef:
        return backends[index].register(
            root_tree(tmp_path / f"root-{index}", {"n": str(contenders[index])}), metadata={"n": contenders[index]}
        )

    with ThreadPoolExecutor(max_workers=len(contenders)) as executor:
        refs = list(executor.map(register, range(len(contenders))))

    first = refs[0]
    assert first.parent_revision is None and all(ref == first for ref in refs)
    # A racing registration must return both the winning head and the matching contents, even to the losers.
    for backend in backends:
        winner = backend.metadata()["n"]
        assert winner in contenders
        assert (backend.materialize(first).local_path / "n").read_text() == str(winner)
    assert len({backend.metadata()["n"] for backend in backends}) == 1
    encoded = base64.urlsafe_b64encode(b"scenario").decode().rstrip("=")
    assert run_git("--git-dir", str(remote), "rev-parse", f"refs/reef/scenarios/{encoded}") == first.revision


@pytest.mark.integration
def test_metadata_and_snapshot_reads_share_one_git_workspace_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_git_lfs: None
) -> None:
    remote, work = tmp_path / "artifacts.git", tmp_path / "work"
    first = GitLFSRepositoryBackend("scenario", remote, work_dir=work, cache_dir=tmp_path / "cache")
    root = first.register(root_tree(tmp_path / "root"), metadata={"generation": "root"})
    candidate = root_tree(tmp_path / "candidate", {"rules.md": "new rules"})
    candidate = Artifact(
        candidate.ref,
        None,
        artifact_id=candidate.artifact_id,
        local_path=candidate.local_path,
        metadata={"generation": "new"},
    )
    first.publish(candidate, expected_parent=root)
    second = GitLFSRepositoryBackend("scenario", remote, work_dir=work / ".", cache_dir=tmp_path / "cache")
    fetching, release = Event(), Event()
    git = GitClient.git

    def hold_metadata_fetch(client: GitClient, *args: str) -> str:
        if client is first._workspace.client and args[0] == "fetch":
            fetching.set()
            assert release.wait(60)
        return git(client, *args)

    monkeypatch.setattr(GitClient, "git", hold_metadata_fetch)
    with ThreadPoolExecutor(max_workers=2) as executor:
        # The second backend opened the clone, so the first one forgot which commits the clone holds.
        metadata = executor.submit(first.metadata)
        try:
            assert fetching.wait(60)
            resolved = executor.submit(second.resolve_snapshot, root.revision)
        finally:
            release.set()
        assert metadata.result(timeout=60) == {"generation": "new"}
        assert resolved.result(timeout=60) == root


@pytest.mark.integration
def test_a_tree_with_symlinks_is_committed_on_its_parent_after_an_older_snapshot_was_read(
    tmp_path: Path, fake_git_lfs: None
) -> None:
    remote = tmp_path / "artifacts.git"
    writer = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    root = writer.register(root_tree(tmp_path / "root"), metadata={})
    head = writer.publish(root_tree(tmp_path / "head", {"rules.md": "newer"}), expected_parent=root)
    other = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work-2", cache_dir=tmp_path / "cache-2")
    for snapshot in (head, root):
        other.snapshot_metadata(snapshot)
    linked = tmp_path / "linked"
    linked.mkdir()
    (tmp_path / "rules.md").write_text("newest")
    (linked / "rules.md").symlink_to(tmp_path / "rules.md")
    published = other.publish(Artifact.local(linked), expected_parent=head)
    assert run_git("--git-dir", str(remote), "rev-parse", f"{published.revision}^") == head.revision


@pytest.mark.integration
def test_a_root_with_a_linked_directory_registers_the_files_of_its_target(tmp_path: Path, fake_git_lfs: None) -> None:
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    target = tmp_path / "docs"
    target.mkdir()
    (target / "rules.md").write_text("linked rules")
    root = tmp_path / "root"
    root.mkdir()
    (root / "docs").symlink_to(target, target_is_directory=True)
    registered = backend.register(Artifact.local(root), metadata={})
    materialized = backend.materialize(registered).local_path
    assert materialized is not None
    assert (materialized / "docs" / "rules.md").read_text() == "linked rules"
    assert not (materialized / "docs").is_symlink()


@pytest.mark.integration
@pytest.mark.parametrize("name", ['"quoted.safetensors', "line\nbreak.safetensors"])
def test_a_weight_file_whose_name_git_would_quote_registers_and_materializes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # The real Git LFS configures the clean filter, so the file is ingested as an LFS object by Reef itself.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    root = tmp_path / "root"
    root.mkdir()
    (root / name).write_bytes(b"weights")
    materialized = backend.materialize(backend.register(Artifact.local(root), metadata={})).local_path
    assert materialized is not None
    assert (materialized / name).read_bytes() == b"weights"


@pytest.mark.integration
def test_a_snapshot_is_fetched_once_for_each_clone(tmp_path: Path, fake_git_lfs: None) -> None:
    remote, work, cache = tmp_path / "artifacts.git", tmp_path / "work", tmp_path / "cache"
    writer = GitLFSRepositoryBackend("scenario", remote, work_dir=tmp_path / "writer", cache_dir=cache)
    root = writer.register(root_tree(tmp_path / "root"), metadata={"generation": "root"})
    # A clone of a path copies every object, and a clone of a URL only those of its branches.
    reader = GitLFSRepositoryBackend("scenario", remote.as_uri(), work_dir=work, cache_dir=cache)
    first = reader.snapshot_metadata(root)
    assert first["generation"] == "root"

    # A commit never changes: the clone answers without the remote.
    remote.rename(tmp_path / "away.git")
    assert reader.snapshot_metadata(root) == first
    (tmp_path / "away.git").rename(remote)

    # A new clone in place of the old one holds no snapshot yet.
    shutil.rmtree(work / "repository")
    GitLFSRepositoryBackend("scenario", remote.as_uri(), work_dir=work, cache_dir=cache)
    assert reader.snapshot_metadata(root) == first


@pytest.mark.integration
def test_a_restarted_backend_reads_the_snapshots_that_it_made_without_the_remote(
    tmp_path: Path, fake_git_lfs: None
) -> None:
    remote = tmp_path / "artifacts.git"

    # The cache of checkouts would answer without the clone, so the restarted backend has an empty one.
    def open_backend(cache: str) -> GitLFSRepositoryBackend:
        return GitLFSRepositoryBackend("scenario", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / cache)

    root = open_backend("cache").register(root_tree(tmp_path / "root"), metadata={"generation": "root"})
    restarted = open_backend("empty-cache")
    remote.rename(tmp_path / "away.git")
    assert restarted.snapshot_metadata(root)["generation"] == "root"


@pytest.mark.integration
def test_git_lfs_repository_registers_publishes_and_materializes(
    tmp_path: Path,
    fake_git_lfs: None,
) -> None:
    remote = tmp_path / "artifacts.git"
    run_git("init", "--bare", str(remote))

    snapshot = tmp_path / "models--org--model" / "snapshots" / "upstream-sha"
    snapshot.mkdir(parents=True)
    blob = tmp_path / "hub-cache" / "blob"
    blob.parent.mkdir()
    blob.write_text("base")
    (snapshot / "model.safetensors").symlink_to(blob)
    (snapshot / "config.json").write_text("{}")

    backend_factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")

    def default_root(name: str) -> Artifact:
        (tmp_path / name).mkdir()
        link_model_files(snapshot, tmp_path / name)
        return Artifact.local(tmp_path / name)

    backend = backend_factory("math")
    code_backend = backend_factory("code")
    math = backend.register(default_root("math-root"), metadata={"scenario_commit_record": {"recipe": "openclawrl"}})
    code = code_backend.register(default_root("code-root"), metadata={})
    manifest = json.loads(run_git("--git-dir", str(remote), "show", f"{math.revision}:reef-artifact.json"))
    assert math.revision != code.revision
    assert backend.materialize(math).artifact_id != code_backend.materialize(code).artifact_id
    assert "content_id" not in manifest
    assert "scenario" not in manifest
    assert backend.metadata() == {"scenario_commit_record": {"recipe": "openclawrl"}}
    assert run_git("--git-dir", str(remote), "rev-parse", backend.ref_name) == math.revision

    fresh_factory = GitLFSRepositoryBackend.factory(
        remote, work_dir=tmp_path / "fresh-work", cache_dir=tmp_path / "fresh-cache"
    )
    assert fresh_factory.has_registration("math")
    assert not fresh_factory.has_registration("unregistered")
    assert not (tmp_path / "fresh-work").exists()
    assert not (tmp_path / "fresh-cache").exists()

    materialized = backend.materialize(math)
    assert materialized.local_path.joinpath("model.safetensors").read_text() == "base"
    assert not materialized.local_path.joinpath("model.safetensors").is_symlink()
    assert "*.safetensors filter=lfs" in materialized.local_path.joinpath(".gitattributes").read_text()

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "adapter.safetensors").write_text("trained")
    published = backend.publish(
        Artifact.local(candidate, metadata={"loss": "sft"}),
        expected_parent=math,
    )

    assert published.parent_revision == math.revision
    assert backend.current() == published
    assert code_backend.current() == code
    assert backend.materialize(published).local_path.joinpath("adapter.safetensors").read_text() == "trained"
    fresh = fresh_factory("math")
    with ThreadPoolExecutor(max_workers=2) as executor:
        copies = tuple(executor.map(fresh.materialize, (published,) * 2))
    assert all(copy.local_path.joinpath("adapter.safetensors").read_text() == "trained" for copy in copies)

    # Re-registering after publication returns the advanced head, including its parent.
    assert fresh.register(materialized, metadata={}) == published
    assert backend.current() == published

    with pytest.raises(ArtifactConflictError):
        backend.publish(Artifact.local(candidate), expected_parent=math)


def trained_weights(directory: Path, contents: bytes) -> Artifact:
    (directory / "weights").mkdir(parents=True)
    (directory / "weights" / "adapter_model.safetensors").write_bytes(contents)
    return Artifact.local(directory)


# Fixes: 45dcae947, 6b4f76d16, c0fc73786
@pytest.mark.integration
@settings(max_examples=3, deadline=None)
@given(st.lists(st.integers(1, 320), min_size=1, max_size=3), st.integers(1, 320), st.integers(1, 320))
@example([100], 100, 100)
def test_a_fresh_workspace_publishes_with_real_lfs_over_objects_it_never_fetched(
    history: list[int], pending_size: int, published_size: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        publish_with_missing_history_objects(
            Path(directory).resolve(), monkeypatch, history, pending_size, published_size
        )


def publish_with_missing_history_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, history: list[int], pending_size: int, published_size: int
) -> None:
    """A restarted service's fresh workspace fetches no LFS objects, so neither a pending snapshot nor a publish from
    it may ask Git LFS to upload the trained version, which the remote already holds.

    A global ``core.hooksPath`` and a Git template both install user hooks that fail; Reef's clones must run their own
    hooks only and leave the user's configuration and hooks unchanged.
    """
    global_config = tmp_path / "gitconfig"
    global_config.touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    hooks = tmp_path / "template" / "hooks"
    hooks.mkdir(parents=True)
    hook_contents = "#!/bin/sh\necho 'unrelated user hook must not run' >&2\nexit 1\n"
    for name in ("pre-push", "post-checkout"):
        (hooks / name).write_text(hook_contents)
        (hooks / name).chmod(0o755)
    run_git("config", "--global", "core.hooksPath", str(hooks))
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(hooks.parent))
    original_config = global_config.read_text()
    remote = tmp_path / "artifacts.git"
    first = GitLFSRepositoryBackend("scenario-a", remote, work_dir=tmp_path / "work-a", cache_dir=tmp_path / "cache-a")
    root = first.register(trained_weights(tmp_path / "root", b"adapter v0" * 100), metadata={"scenario": "a"})
    trained = root
    for index, size in enumerate(history, 1):
        parent = trained
        weights = f"adapter v{index}".encode() * size
        trained = first.publish(trained_weights(tmp_path / f"trained-{index}", weights), expected_parent=parent)
        assert trained.parent_revision == parent.revision
    assert run_git("--git-dir", str(remote), "rev-parse", first.ref_name) == trained.revision

    # A restarted service materializes, saves a pending snapshot and publishes from a fresh workspace.
    fresh = GitLFSRepositoryBackend("scenario-a", remote, work_dir=tmp_path / "fresh-work", cache_dir=tmp_path / "c2")
    materialized = fresh.materialize(trained).local_path
    assert materialized is not None
    assert (materialized / "weights" / "adapter_model.safetensors").read_bytes() == weights
    assert not (materialized / ".git").exists()
    # A pending snapshot pushes to a new ref and leaves the head alone: the LFS check still stops at history the
    # remote already holds.
    pending_weights = f"adapter v{len(history) + 1}".encode() * pending_size
    published_weights = f"adapter v{len(history) + 2}".encode() * published_size
    pending = fresh.publish(
        trained_weights(tmp_path / "pending", pending_weights), expected_parent=trained, advance_head=False
    )
    assert pending.parent_revision == trained.revision and fresh.current() == trained
    # Publish a sibling of the pending commit from a clone with no cached objects or checkout.
    resumed = GitLFSRepositoryBackend("scenario-a", remote, work_dir=tmp_path / "resumed", cache_dir=tmp_path / "c3")
    published = resumed.publish(trained_weights(tmp_path / "published", published_weights), expected_parent=trained)
    assert published.parent_revision == trained.revision and fresh.current() == published

    # Neither sibling lost its bytes when the head moved. Today's per-scenario roots can also start from
    # a materialized sibling while the original history remains with scenario-a.
    reader = GitLFSRepositoryBackend("scenario-a", remote, work_dir=tmp_path / "reader", cache_dir=tmp_path / "c4")
    for ref, expected in ((pending, pending_weights), (published, published_weights)):
        path = reader.materialize(ref).local_path
        assert (path / "weights" / "adapter_model.safetensors").read_bytes() == expected
    other = GitLFSRepositoryBackend("scenario-b", remote, work_dir=tmp_path / "other", cache_dir=tmp_path / "c5")
    new_root = other.register(reader.materialize(pending), metadata={"scenario": "b"})
    assert new_root.parent_revision is None and reader.current() == published
    assert (
        other.materialize(new_root).local_path / "weights" / "adapter_model.safetensors"
    ).read_bytes() == pending_weights

    for directory in ("work-a", "fresh-work", "resumed", "other"):
        clone = tmp_path / directory / "repository"
        assert Path(run_git("config", "--local", "core.hooksPath", cwd=clone)) == clone / ".git" / "reef-hooks"
    assert global_config.read_text() == original_config
    for name in ("pre-push", "post-checkout"):
        assert (hooks / name).read_text() == hook_contents
        assert (tmp_path / "fresh-work" / "repository" / ".git" / "hooks" / name).read_text() == hook_contents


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


@pytest.mark.integration
def test_default_start_can_be_published_from_stored_content_after_rejecting_invalid_names(tmp_path, fake_git_lfs):
    start = DefaultStart(
        files={"harness/AGENTS.md": "seed rules\n", "weights/base.json": "{}\n"},
        inputs={"weights.model": "org/model"},
    )
    tree = tmp_path / "root"
    tree.mkdir()
    start.write(tree)

    assert (tree / "harness" / "AGENTS.md").read_text() == "seed rules\n"
    assert (tree / "weights" / "base.json").read_text() == "{}\n"
    assert sorted(path.name for path in tree.iterdir()) == ["harness", "weights"]
    with pytest.raises(ValueError, match="relative path inside the snapshot"):
        DefaultStart(files={"../x": "text"})
    with pytest.raises(ValueError, match="must hold text"):
        DefaultStart(files={"model.safetensors": b"weights"})
    with pytest.raises(ValueError, match="non-empty string"):
        DefaultStart(inputs={"model": ""})
    assert StoredFiles(content="job:0") != StoredFiles(artifact_id="job:0")
    for values in ({}, {"content": ""}, {"content": "a", "artifact_id": "b"}, {"artifact_id": 3}):
        with pytest.raises(ValueError, match="exactly one of content and artifact_id"):
            StoredFiles(**values)
    with pytest.raises(ValueError, match="no local_path"):
        Artifact(SnapshotRef("local:x", None), None, local_path=Path("."), content="job:0")
    stored = Artifact.stored("job:0")
    assert (stored.content, stored.local_path) == ("job:0", None)
    assert stored.artifact_id != Artifact.stored("job:0").artifact_id
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    head = backend.register(root_tree(tmp_path / "seed", {"readme": "initial"}), metadata={})
    backend.contents.store(stored.content, tree)
    shutil.rmtree(tree)
    published = backend.publish_stored(
        StoredFiles(content=stored.content), metadata={"artifact_id": stored.artifact_id}, expected_parent=head
    )
    backend.contents.discard(stored.content)
    restored = backend.materialize(published).local_path
    assert {path: (restored / path).read_text() for path in start.files} == start.files
    assert backend.current() == published and published.parent_revision == head.revision


@pytest.mark.integration
def test_publish_survives_an_unavailable_cache(tmp_path: Path, fake_git_lfs: None) -> None:
    cache = tmp_path / "cache"
    backend = GitLFSRepositoryBackend("agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=cache)
    head = backend.register(root_tree(tmp_path / "root", {"payload.txt": "old"}), metadata={})
    source = tmp_path / "snapshot"
    source.mkdir()
    (source / "payload.txt").write_text("published")
    # The publication compares each file with the parent's cached one, which is gone: the new file is read.
    cache.rename(tmp_path / "offline")
    published = backend.publish(Artifact.local(source), expected_parent=head)

    cache.mkdir()
    assert (backend.materialize(published).local_path / "payload.txt").read_text() == "published"


@pytest.mark.integration
def test_a_carried_component_is_neither_hashed_nor_copied_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot that carries the parent's files forward as links reuses their blobs; only the changed files are read."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    head = backend.register(root_tree(tmp_path / "root"), metadata={})
    first = tmp_path / "first"
    (first / "weights").mkdir(parents=True)
    (first / "harness").mkdir()
    (first / "weights" / "model.safetensors").write_bytes(b"weights v1")
    (first / "harness" / "AGENTS.md").write_text("rules v1\n")
    (first / "harness" / "old.md").write_text("dropped\n")
    parent = backend.publish(Artifact.local(first), expected_parent=head)
    parent_tree = backend.materialize(parent).local_path
    assert parent_tree == tmp_path / "cache" / parent.revision
    # Stored files are immutable: the cache entry links the published files, and the clone holds none of them.
    assert (parent_tree / "weights" / "model.safetensors").samefile(first / "weights" / "model.safetensors")
    assert not (tmp_path / "work" / "repository" / "weights").exists()

    second = tmp_path / "second"
    shutil.copytree(parent_tree / "weights", second / "weights", copy_function=os.link)
    (second / "harness").mkdir()
    (second / "harness" / "AGENTS.md").write_text("rules v2\n")
    carried = second / "weights" / "model.safetensors"
    # A carried file that were hashed again would fail to read.
    carried.chmod(0)
    try:
        published = backend.publish(Artifact.local(second), expected_parent=parent)
    finally:
        carried.chmod(0o644)

    def blob(revision: str, path: str) -> str:
        return run_git("--git-dir", str(remote), "rev-parse", f"{revision}:{path}")

    assert blob(published.revision, "weights/model.safetensors") == blob(parent.revision, "weights/model.safetensors")
    assert run_git("--git-dir", str(remote), "show", f"{published.revision}:weights/model.safetensors").startswith(
        "version https://git-lfs.github.com/spec/v1"
    )
    cached = backend.materialize(published).local_path
    assert cached is not None
    assert (cached / "weights" / "model.safetensors").samefile(parent_tree / "weights" / "model.safetensors")
    # The linked cache entry holds what a clone of the snapshot holds.
    cloned = GitLFSRepositoryBackend(
        "agent", remote, work_dir=tmp_path / "fresh-work", cache_dir=tmp_path / "fresh-cache"
    ).materialize(published)
    assert cloned.local_path is not None

    def tree(root: Path) -> dict[str, bytes]:
        return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    assert tree(cached) == tree(cloned.local_path)
    assert tree(cached)["harness/AGENTS.md"] == b"rules v2\n"
    assert "harness/old.md" not in tree(cached)


@pytest.mark.integration
def test_the_work_tree_never_writes_through_a_link(tmp_path: Path, fake_git_lfs: None) -> None:
    """A linked file shares its bytes with the source, so the files Reef rewrites are written to a fresh inode."""
    remote = tmp_path / "artifacts.git"
    run_git("init", "--bare", str(remote))
    snapshot = tmp_path / "models--org--model" / "snapshots" / "upstream-sha"
    snapshot.mkdir(parents=True)
    blobs = tmp_path / "hub-cache"
    blobs.mkdir()
    (blobs / "attributes").write_text("*.bin filter=lfs\n")
    (blobs / "weights").write_text("base")
    (snapshot / ".gitattributes").symlink_to(blobs / "attributes")
    (snapshot / "model.safetensors").symlink_to(blobs / "weights")
    backend = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")(
        "agent"
    )
    (tmp_path / "root").mkdir()
    link_model_files(snapshot, tmp_path / "root")
    (tmp_path / "root" / "AGENTS.md").write_text("seed\n")
    head = backend.register(Artifact.local(tmp_path / "root"), metadata={})
    # The registration rewrote .gitattributes in the work tree, not the Hugging Face blob behind the snapshot.
    assert (blobs / "attributes").read_text() == "*.bin filter=lfs\n"
    assert (blobs / "weights").read_text() == "base"
    assert "*.safetensors filter=lfs" in backend.materialize(head).local_path.joinpath(".gitattributes").read_text()

    source = tmp_path / "snapshot"
    source.mkdir()
    (source / "reef-artifact.json").write_text("{}")
    (source / ".gitattributes").write_text("stale\n")
    (source / "weights.bin").write_bytes(b"\x01" * 8)
    backend.publish(Artifact.local(source), expected_parent=head)
    assert (source / "reef-artifact.json").read_text() == "{}"
    assert (source / ".gitattributes").read_text() == "stale\n"


@pytest.mark.integration
def test_a_broken_symlink_below_the_top_level_is_refused_by_name(tmp_path: Path, fake_git_lfs: None) -> None:
    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    head = backend.register(root_tree(tmp_path / "root"), metadata={})
    source = tmp_path / "snapshot"
    (source / "sub").mkdir(parents=True)
    (source / "sub" / "gone").symlink_to(tmp_path / "nowhere")
    with pytest.raises(ArtifactSourceError, match=r"broken symlink: .*sub/gone"):
        backend.publish(Artifact.local(source), expected_parent=head)


def hub_like_remote(tmp_path: Path) -> Path:
    """A bare repository with a ``main`` branch of its own, as a new Hugging Face repo has."""
    remote = tmp_path / "hub.git"
    run_git("init", "--bare", "-q", str(remote))
    seed = tmp_path / "hub-seed"
    run_git("init", "-q", str(seed))
    (seed / ".gitattributes").write_text("*.safetensors filter=lfs diff=lfs merge=lfs -text\n")
    run_git("-C", str(seed), "add", ".gitattributes")
    run_git("-C", str(seed), "-c", "user.name=hub", "-c", "user.email=hub@example", "commit", "-qm", "initial commit")
    run_git("-C", str(seed), "push", "-q", str(remote), "HEAD:refs/heads/main")
    return remote


@pytest.mark.integration
def test_the_hub_layout_keeps_snapshots_on_tags_and_moving_refs_on_branches(
    tmp_path: Path, fake_git_lfs: None
) -> None:
    remote = hub_like_remote(tmp_path)
    factory = GitLFSRepositoryBackend.factory(
        remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache", refs=HUB_REFS
    )
    # The repo's own main branch is no ref of the backend's, so the repository counts as new.
    backend = factory("math")
    root = backend.register(root_tree(tmp_path / "root"), metadata={})
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "AGENTS.md").write_text("be brief\n")
    published = backend.publish(Artifact.local(candidate), expected_parent=root)
    pending = backend.publish(Artifact.local(candidate), expected_parent=published, advance_head=False)

    encoded = base64.urlsafe_b64encode(b"math").decode().rstrip("=")
    refs = dict(line.split()[::-1] for line in run_git("--git-dir", str(remote), "show-ref").splitlines())
    artifact_refs = {name for name in refs if name.startswith(f"refs/tags/reef/artifacts/{encoded}/")}
    assert len(artifact_refs) == 3
    assert refs.keys() - artifact_refs == {
        "refs/heads/main",
        f"refs/heads/reef/scenarios/{encoded}",
        f"refs/tags/reef/releases/{pending.revision}",
    }
    assert refs[f"refs/heads/reef/scenarios/{encoded}"] == published.revision
    # A snapshot's ID is its commit, so a snapshot on the Hub is the revision of that commit.
    assert backend.resolve_snapshot(pending.revision) == pending
    assert factory.has_registration("math") and factory.list_registrations() == ("math",)

    # Stored content is replaced and deleted, so its ref is a branch; a snapshot of it is a tag as any other.
    backend.contents.store("job:1", candidate)
    (content_ref,) = set(run_git("--git-dir", str(remote), "show-ref").split()[1::2]) - refs.keys()
    assert content_ref.startswith(f"refs/heads/reef/contents/{encoded}/")
    by_name = backend.publish_stored(
        StoredFiles(content="job:1"), metadata={"artifact_id": "a1"}, expected_parent=published
    )
    assert by_name.parent_revision == published.revision and backend.current() == by_name
    backend.contents.discard("job:1")
    assert content_ref not in run_git("--git-dir", str(remote), "show-ref")
    assert factory.list_registrations() == ("math",)

    # A repository keeps one layout: the other is refused instead of hiding the snapshots.
    with pytest.raises(ArtifactSourceError, match="keeps its refs under refs/heads/reef/ and refs/tags/reef/"):
        GitLFSRepositoryBackend("math", remote, work_dir=tmp_path / "reef-work", cache_dir=tmp_path / "reef-cache")


def test_a_token_authorizes_its_https_host_only_and_stays_out_of_commands(tmp_path: Path) -> None:
    token = "hf_secret_token"
    config = token_config("https://huggingface.co/org/artifacts", token)
    client = GitClient(tmp_path, config)
    header = run_git_with(
        client, "config", "--get-urlmatch", "http.extraHeader", "https://huggingface.co/org/artifacts"
    )
    assert header == f"Authorization: Basic {base64.b64encode(f'reef:{token}'.encode()).decode()}"
    assert run_git_with(client, "config", "--get-urlmatch", "http.extraHeader", "https://example.com/other") == ""
    with pytest.raises(ArtifactSourceError) as refused:
        client.run(("git", "config", "--get", "no.such.key"), source_error=True)
    assert token not in str(refused.value)
    with pytest.raises(ValueError, match="https:// repository"):
        token_config("git@huggingface.co:org/artifacts", token)


def test_a_git_command_does_not_ask_a_terminal_for_a_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GIT_TERMINAL_PROMPT", raising=False)
    client = GitClient(tmp_path)
    shown = (sys.executable, "-c", "import os; print(os.environ['GIT_TERMINAL_PROMPT'])")
    assert client.run(shown) == "0"
    # The setting of the process, and then the setting of one call, replace the default.
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "1")
    assert client.run(shown) == "1"
    assert client.run(shown, environment={"GIT_TERMINAL_PROMPT": "0"}) == "0"


def test_a_command_that_the_system_cannot_start_is_an_artifact_error(tmp_path: Path) -> None:
    client = GitClient(tmp_path)
    with pytest.raises(ArtifactPublicationError, match="command failed: reef-no-such-command"):
        client.run(("reef-no-such-command",))
    with pytest.raises(ArtifactSourceError, match="command failed: reef-no-such-command"):
        client.run(("reef-no-such-command",), source_error=True)


def test_a_failed_command_without_standard_error_names_the_system_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed_run(*args: object, **kwargs: object) -> object:
        raise subprocess.CalledProcessError(1, ["git", "status"], stderr="")

    monkeypatch.setattr(subprocess, "run", failed_run)
    with pytest.raises(
        ArtifactPublicationError, match=r"Command '\['git', 'status'\]' returned non-zero exit status 1"
    ):
        GitClient(tmp_path).run(("git", "status"))


def run_git_with(client: GitClient, *args: str) -> str:
    """``client``'s output of ``git args``, or empty when git finds nothing."""
    try:
        return client.run(("git", *args), source_error=True)
    except ArtifactSourceError:
        return ""


@pytest.mark.integration
def test_configured_factory_reads_the_ref_layout_and_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_git_lfs: None
) -> None:
    context = RepositoryBackendContext(work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    config = {
        "repository": "https://huggingface.co/org/artifacts",
        "refs": "branches-and-tags",
        "token_env": "HF_TOKEN",
    }
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ArtifactSourceError, match="needs the variable HF_TOKEN"):
        GitLFSArtifactBackend.from_config(config, context=context)
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
    factory = GitLFSArtifactBackend.from_config(config, context=context)
    assert factory._refs == HUB_REFS
    assert factory._git_config == token_config(config["repository"], "hf_secret_token")
    with pytest.raises(PluginConfigError, match="refs must be one of"):
        GitLFSArtifactBackend.from_config({"repository": "a", "refs": "custom"}, context=context)


def files_of(directory: Path) -> dict[str, str]:
    """The text files under ``directory`` by relative path, without the files that a backend adds to a snapshot."""
    return {
        str(path.relative_to(directory)): path.read_text()
        for path in directory.rglob("*")
        if path.is_file() and path.name not in (".gitattributes", "reef-artifact.json")
    }


@pytest.mark.integration
def test_a_snapshot_of_a_linked_file_keeps_the_committed_bytes_when_the_file_changes(
    tmp_path: Path, fake_git_lfs: None
) -> None:
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    external = tmp_path / "external.safetensors"
    external.write_bytes(b"committed")
    root = root_tree(tmp_path / "root", {"config.json": "{}"})
    assert root.local_path is not None
    (root.local_path / "model.safetensors").symlink_to(external)
    snapshot = backend.register(root, metadata={})
    external.write_bytes(b"changed later")
    local = backend.materialize(snapshot).local_path
    assert local is not None and (local / "model.safetensors").read_bytes() == b"committed"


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


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["memory", "git"])
def test_a_backend_publishes_a_snapshot_of_stored_content_and_bound_artifacts_by_name(
    kind: str, tmp_path: Path, fake_git_lfs: None
) -> None:
    def backend(name: str) -> RepositoryBackend:
        if kind == "memory":
            return memory
        return GitLFSRepositoryBackend(
            "agent", tmp_path / "artifacts.git", work_dir=tmp_path / name / "work", cache_dir=tmp_path / name / "cache"
        )

    memory = InMemoryRepositoryBackend("agent", directory=tmp_path / "memory")
    # One process stores, another publishes by name, and a third reads.
    training, control, reader = backend("training"), backend("control"), backend("reader")
    manifest = {
        "weights": {"metadata": {"rank": 8}, "artifact_id": "w0"},
        "harness": {"metadata": {}, "artifact_id": "h0"},
    }
    # The root keeps no file of the weights component.
    root = control.register(
        root_tree(tmp_path / "root", {"harness/AGENTS.md": "seed"}), metadata={"components": manifest}
    )

    checkpoint = root_tree(tmp_path / "one", {"AGENTS.md": "first", "docs/notes.md": "n"}).local_path
    assert checkpoint is not None
    training.contents.store("job:0", checkpoint)
    # Storing a name again replaces its files; a symlink is stored as the file that it names.
    (checkpoint / "docs" / "notes.md").unlink()
    (checkpoint / "AGENTS.md").write_text("evolved")
    (tmp_path / "linked.md").write_text("linked")
    (checkpoint / "link.md").symlink_to(tmp_path / "linked.md")
    training.contents.store("job:0", checkpoint)
    shutil.rmtree(checkpoint)
    evolved = {"AGENTS.md": "evolved", "link.md": "linked"}
    assert files_of(reader.contents.materialize("job:0")) == evolved

    # A snapshot of several components: stored content for one, and the bound artifact of the other.
    files = {"weights": StoredFiles(artifact_id="w0"), "harness": StoredFiles(content="job:0")}
    metadata = {"components": {**manifest, "harness": {"metadata": {"step": 1}, "artifact_id": "h1"}}}
    with pytest.raises(ArtifactConflictError):
        control.publish_stored(files, metadata=metadata, expected_parent=SnapshotRef("other", None))
    pending = control.publish_stored(files, metadata=metadata, expected_parent=root, advance_head=False)
    assert pending.parent_revision == root.revision and control.current() == root
    assert control.snapshot_metadata(pending)["components"] == metadata["components"]
    assert reader.artifact_snapshot("h1") == pending
    assert files_of(reader.materialize(pending).local_path) == {
        f"harness/{path}": text for path, text in evolved.items()
    }
    control.commit_snapshot(pending, expected_parent=root)
    assert reader.current() == pending

    # A flat snapshot of stored content, and of an artifact that a snapshot of several components binds.
    flat = control.publish_stored(
        StoredFiles(content="job:0"), metadata={"artifact_id": "flat-1"}, expected_parent=pending
    )
    assert control.current() == flat and files_of(reader.materialize(flat).local_path) == evolved
    # An artifact ID never names other files or metadata.
    with pytest.raises(ArtifactConflictError):
        control.publish_stored(StoredFiles(artifact_id="h1"), metadata={"artifact_id": "h1"}, expected_parent=flat)
    again = control.publish_stored(
        StoredFiles(artifact_id="h1"), metadata={"artifact_id": "flat-2"}, expected_parent=flat
    )
    assert files_of(reader.materialize(again).local_path) == evolved

    # Discarded content is gone, a second discard changes nothing, and every snapshot keeps its files.
    control.contents.discard("job:0")
    training.contents.discard("job:0")
    for missing in (StoredFiles(content="job:0"), StoredFiles(artifact_id="unknown")):
        with pytest.raises(ArtifactNotFoundError):
            control.publish_stored(missing, metadata={"artifact_id": "x"}, expected_parent=again)
    with pytest.raises(ArtifactNotFoundError):
        reader.contents.materialize("job:0")
    assert control.current() == again
    assert files_of(backend("late").materialize(flat).local_path) == evolved


def copies_of(root: Path, byte_count: int) -> int:
    """How many files of ``byte_count`` bytes under ``root`` hold their own bytes: hard links count once."""
    return len(
        {path.stat().st_ino for path in root.rglob("*") if path.is_file() and path.stat().st_size == byte_count}
    )


@pytest.mark.integration
def test_a_checkpoint_on_one_host_is_stored_and_served_with_one_copy_of_its_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a local repository, the trainer's export becomes the repository's LFS object: no byte is copied. The
    materialized snapshot of every service on the host links that one object, also after the export is removed. The
    object is read-only, so no write through a cache changes it. No reader gets an object of another size than its
    pointer names, and the next store of the same bytes replaces it."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    byte_count = 4 * 1024 * 1024
    weights = os.urandom(byte_count)

    def backend(name: str) -> GitLFSRepositoryBackend:
        return GitLFSRepositoryBackend(
            "agent", tmp_path / "artifacts.git", work_dir=tmp_path / name / "work", cache_dir=tmp_path / name / "cache"
        )

    training, control, inference = backend("training"), backend("control"), backend("inference")
    root = control.register(root_tree(tmp_path / "root", {"config.json": "{}"}), metadata={})
    export = tmp_path / "export"
    export.mkdir()
    (export / "model.safetensors").write_bytes(weights)
    training.contents.store("job:1", export)
    stored = next((tmp_path / "artifacts.git" / "lfs" / "objects").rglob("*/*/*"))
    assert same_file(stored, export / "model.safetensors")
    assert stat.S_IMODE(stored.stat().st_mode) == 0o444
    assert copies_of(tmp_path, byte_count) == 1
    published = control.publish_stored(
        StoredFiles(content="job:1"), metadata={"artifact_id": "a1"}, expected_parent=root
    )
    control.contents.discard("job:1")
    shutil.rmtree(export)
    # Two services read the snapshot: each cache entry is a link to the stored object, not a copy.
    for reader in (inference, training):
        served = reader.materialize(published).local_path
        assert served is not None and (served / "model.safetensors").read_bytes() == weights
    assert copies_of(tmp_path, byte_count) == 1
    assert same_file(stored, served / "model.safetensors")
    # The control process still holds none of the bytes.
    assert copies_of(tmp_path / "control", byte_count) == 0

    assert stat.S_IMODE((served / "model.safetensors").stat().st_mode) == 0o444
    if os.geteuid() != 0:  # root writes to a read-only file
        with pytest.raises(PermissionError):
            (served / "model.safetensors").open("r+b")
    # The pull refuses a damaged object: no reader gets other bytes than the stored ones.
    stored.chmod(0o644)
    stored.write_bytes(b"short")
    with pytest.raises(ArtifactMaterializationError):
        control.materialize(published)
    export.mkdir()
    (export / "model.safetensors").write_bytes(weights)
    training.contents.store("job:2", export)
    repaired = control.materialize(published).local_path
    assert repaired is not None and (repaired / "model.safetensors").read_bytes() == weights


@pytest.mark.integration
def test_a_weight_file_with_another_name_is_copied_and_both_ways_give_the_clean_filters_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer's export and an import of a person's model hold the same files. The export's weight file has no
    other name, so it becomes the LFS object, read-only. The import's weight file is a link to the person's own
    file, so the LFS clean filter copies it, and the person's file stays writable. Both contents have one tree."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    weights = os.urandom(64 * 1024)
    person_model = tmp_path / "person" / "model.safetensors"
    person_model.parent.mkdir()
    person_model.write_bytes(weights)
    trees, weight_files = [], []
    for name in ("export", "import"):
        directory = tmp_path / name
        directory.mkdir()
        if name == "export":
            (directory / "model.safetensors").write_bytes(weights)
        else:
            link_or_copy(str(person_model), str(directory / "model.safetensors"))
        (directory / "empty.bin").write_bytes(b"")
        (directory / "config.json").write_text("{}")
        remote = tmp_path / f"{name}.git"
        backend = GitLFSRepositoryBackend(
            "agent", remote, work_dir=tmp_path / f"{name}-work", cache_dir=tmp_path / f"{name}-cache"
        )
        backend.contents.store("job:1", directory)
        trees.append(run_git("rev-parse", f"{backend.contents.commit('job:1')}^{{tree}}", cwd=remote))
        stored = next(path for path in (remote / "lfs" / "objects").rglob("*/*/*") if path.is_file())
        assert stored.read_bytes() == weights
        weight_files.append((stored, directory / "model.safetensors"))
    assert trees[0] == trees[1]
    (export_object, export_file), (import_object, import_file) = weight_files
    assert same_file(export_object, export_file) and stat.S_IMODE(export_object.stat().st_mode) == 0o444
    assert not same_file(import_object, import_file) and same_file(import_file, person_model)
    person_model.write_bytes(b"changed")
    assert import_object.read_bytes() == weights


@pytest.mark.integration
def test_a_file_that_holds_the_text_of_an_lfs_pointer_keeps_that_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such a file, as a checkout without Git LFS leaves it, names an object that the repository need not have."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 12\n"
    files = {
        "notes/pointer.txt": pointer,
        "notes/min.txt": pointer.replace("size 12", "size 0"),
        "notes/max.txt": pointer.replace("size 12", f"size {2**64 - 1}"),
        "model.safetensors": pointer,
        "plain.txt": "text",
    }
    remote = tmp_path / "artifacts.git"
    snapshot = GitLFSRepositoryBackend(
        "agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    ).register(root_tree(tmp_path / "root", files), metadata={})
    reader = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "other", cache_dir=tmp_path / "other-cache")
    local = reader.materialize(snapshot).local_path
    assert local is not None and {path: (local / path).read_text() for path in files} == files


@pytest.mark.integration
def test_content_whose_upload_failed_is_not_stored_so_no_snapshot_names_its_missing_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``publish_stored`` pushes without the LFS upload, so the objects must be on the remote already. The push of
    ``GitLFSContents.store`` uploads them before it moves the content's ref: when the upload fails, the ref does not exist,
    and a snapshot of that content cannot be published."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    training = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "t-work", cache_dir=tmp_path / "t-cache")
    control = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "c-work", cache_dir=tmp_path / "c-cache")
    root = control.register(root_tree(tmp_path / "root", {"config.json": "{}"}), metadata={})
    export = tmp_path / "export"
    export.mkdir()
    (export / "model.safetensors").write_bytes(os.urandom(4096))
    # The remote cannot take an LFS object.
    shutil.rmtree(remote / "lfs", ignore_errors=True)
    (remote / "lfs").write_text("not a directory")
    with pytest.raises(ArtifactPublicationError):
        training.contents.store("job:1", export)
    assert "contents" not in run_git("--git-dir", str(remote), "show-ref")
    with pytest.raises(ArtifactNotFoundError, match="no content 'job:1'"):
        control.publish_stored(StoredFiles(content="job:1"), metadata={"artifact_id": "a1"}, expected_parent=root)
    assert control.current() == root

    # Once the upload works, the same call stores the content, and the snapshot's object is on the remote.
    (remote / "lfs").unlink()
    training.contents.store("job:1", export)
    published = control.publish_stored(
        StoredFiles(content="job:1"), metadata={"artifact_id": "a1"}, expected_parent=root
    )
    served = control.materialize(published).local_path
    assert served is not None
    assert (served / "model.safetensors").read_bytes() == (export / "model.safetensors").read_bytes()


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["memory", "git"])
def test_stored_content_and_a_carried_component_keep_every_file_also_one_named_as_the_backends_own(
    kind: str, tmp_path: Path, fake_git_lfs: None
) -> None:
    """A checkpoint or a component can hold its own ``.gitattributes`` or ``reef-artifact.json``. Content holds
    exactly the directory's files, and a snapshot carries a component byte for byte, so its artifact ID keeps
    naming the same files and the next commit of the scenario binds it again."""
    memory = InMemoryRepositoryBackend("agent", directory=tmp_path / "memory")

    def backend(name: str) -> RepositoryBackend:
        if kind == "memory":
            return memory
        return GitLFSRepositoryBackend(
            "agent", tmp_path / "artifacts.git", work_dir=tmp_path / name / "work", cache_dir=tmp_path / name / "cache"
        )

    def every_file(directory: Path) -> dict[str, str]:
        return {str(path.relative_to(directory)): path.read_text() for path in directory.rglob("*") if path.is_file()}

    training, control, reader = backend("training"), backend("control"), backend("reader")
    own = {
        ".gitattributes": "*.md text\n",
        "reef-artifact.json": "{}",
        "AGENTS.md": "seed",
        "sub/.gitattributes": "x\n",
    }
    manifest = {"weights": {"metadata": {}, "artifact_id": "w0"}, "harness": {"metadata": {}, "artifact_id": "h0"}}
    root = control.register(
        root_tree(
            tmp_path / "root", {**{f"harness/{path}": text for path, text in own.items()}, "weights/w.txt": "0"}
        ),
        metadata={"components": manifest},
    )
    checkpoint = root_tree(tmp_path / "checkpoint", {**own, "AGENTS.md": "evolved"}).local_path
    assert checkpoint is not None
    training.contents.store("job:1", checkpoint)
    assert every_file(reader.contents.materialize("job:1")) == {**own, "AGENTS.md": "evolved"}
    empty = tmp_path / "empty"
    empty.mkdir()
    training.contents.store("job:2", empty)
    assert every_file(reader.contents.materialize("job:2")) == {}

    # The weights change, and the harness h0 is carried with its own files of those names.
    weights = {**manifest, "weights": {"metadata": {}, "artifact_id": "w1"}}
    first = control.publish_stored(
        {"weights": StoredFiles(content="job:2"), "harness": StoredFiles(artifact_id="h0")},
        metadata={"components": weights},
        expected_parent=root,
    )
    harness = {**weights, "harness": {"metadata": {}, "artifact_id": "h1"}}
    second = control.publish_stored(
        {"weights": StoredFiles(artifact_id="w1"), "harness": StoredFiles(content="job:1")},
        metadata={"components": harness},
        expected_parent=first,
    )
    for snapshot, text in ((first, "seed"), (second, "evolved")):
        local = reader.materialize(snapshot).local_path
        assert local is not None
        assert every_file(local / "harness") == {**own, "AGENTS.md": text}
        assert not (local / "weights").exists() or every_file(local / "weights") == {}


def lfs_files(directory: Path) -> list[str]:
    """The files under ``directory``, as paths under it, without Git's own."""
    return sorted(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and ".git" not in path.parts
    )


@pytest.mark.integration
@pytest.mark.parametrize("composite", [False, True])
def test_a_reader_of_named_files_fetches_those_files_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, composite: bool
) -> None:
    """``materialize_component_files`` of a few named files (Tinker's ``start_files``) checks out only those
    paths of the component: a named file that the component lacks is missing, a file of the same name in a
    subdirectory is not read, and no weight object reaches the reader's directories."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    weights = b"weight-bytes-that-the-reader-must-not-fetch:" + bytes(range(256)) * 32
    files = {"base.json": b'{"inputs": {}}', "model.safetensors": weights, "sub/tinker-checkpoint.json": b"nested"}
    component = tmp_path / "weights"
    for relative, data in files.items():
        (component / relative).parent.mkdir(parents=True, exist_ok=True)
        (component / relative).write_bytes(data)
    writer = GitLFSRepositoryBackend(
        "s", tmp_path / "artifacts.git", work_dir=tmp_path / "writer" / "work", cache_dir=tmp_path / "writer" / "cache"
    )
    if composite:
        harness = root_tree(tmp_path / "harness", {"base.json": "harness file"})
        snapshot = compose_snapshot(
            {"weights": Artifact.local(component), "harness": harness}, directory=tmp_path / "composed"
        )
        root = writer.register(snapshot, metadata=dict(snapshot.storage_metadata))
        name: str | None = "weights"
    else:
        root = writer.register(Artifact.local(component), metadata={})
        name = None
    reader_dir = tmp_path / "reader"
    reader = GitLFSRepositoryBackend(
        "s", tmp_path / "artifacts.git", work_dir=reader_dir / "work", cache_dir=reader_dir / "cache"
    )

    read = reader.materialize_component_files(root, name, ("base.json", "tinker-checkpoint.json"))

    assert read.local_path is not None
    assert lfs_files(read.local_path) == ["base.json"]
    assert (read.local_path / "base.json").read_bytes() == files["base.json"]
    assert reader.materialize_component_files(root, name, ()).local_path is not None
    for path in reader_dir.rglob("*"):
        assert not path.is_file() or weights[:64] not in path.read_bytes(), path


def test_a_named_file_may_have_the_special_characters_of_a_git_pattern(
    tmp_path: Path, git_lfs_server: GitLFSServer
) -> None:
    """A path of ``materialize_component_files`` names that file, and not the files that it matches as a pattern."""
    named = ("x[1].bin", "*z.bin", "c,d.bin", "back\\slash.bin", "q?.txt", "space ", "line\nbreak.bin", "return\r")
    others = ("x1.bin", "z.bin", "qq.txt", "line-break.bin")
    root = root_tree(tmp_path / "root", {name: f"bytes of {name}" for name in (*named, *others)})
    for kind, repository in (("local", tmp_path / "artifacts.git"), ("remote", git_lfs_server.url)):
        writer, reader = (
            GitLFSRepositoryBackend("s", repository, work_dir=base / "work", cache_dir=base / "cache")
            for base in (tmp_path / kind / "writer", tmp_path / kind / "reader")
        )

        read = reader.materialize_component_files(writer.register(root, metadata={}), None, named)

        assert read.local_path is not None and lfs_files(read.local_path) == sorted(named)
        assert all((read.local_path / name).read_bytes() == f"bytes of {name}".encode() for name in named)
    assert len(git_lfs_server.downloaded) == 5


def test_a_named_file_of_a_local_component_is_not_downloaded_again(
    tmp_path: Path, git_lfs_server: GitLFSServer
) -> None:
    """A reader that listed a component, and so holds it, reads one of its files from that checkout. A cold reader
    downloads the one file."""
    weights = root_tree(tmp_path / "weights", {"a.bin": "a", "b.bin": "b"})
    harness = root_tree(tmp_path / "harness", {"rules.md": "rules"})
    snapshot = compose_snapshot({"weights": weights, "harness": harness}, directory=tmp_path / "composed")
    writer, warm, cold = (
        GitLFSRepositoryBackend("s", git_lfs_server.url, work_dir=base / "work", cache_dir=base / "cache")
        for base in (tmp_path / "writer", tmp_path / "warm", tmp_path / "cold")
    )
    root = writer.register(snapshot, metadata=dict(snapshot.storage_metadata))

    read = cold.materialize_component_files(root, "weights", ("a.bin",))
    assert read.local_path is not None and lfs_files(read.local_path) == ["a.bin"]
    assert len(git_lfs_server.downloaded) == 1

    component = warm.materialize_component(root, "weights")
    assert len(git_lfs_server.downloaded) == 3
    again = warm.materialize_component_files(root, "weights", ("a.bin",))
    assert again.local_path == component.local_path
    assert len(git_lfs_server.downloaded) == 3


def test_a_named_directory_is_no_file_and_downloads_nothing(tmp_path: Path, git_lfs_server: GitLFSServer) -> None:
    writer, reader = (
        GitLFSRepositoryBackend("s", git_lfs_server.url, work_dir=base / "work", cache_dir=base / "cache")
        for base in (tmp_path / "writer", tmp_path / "reader")
    )
    root = writer.register(root_tree(tmp_path / "root", {"shards/a.bin": "a", "shards/b.bin": "b"}), metadata={})

    read = reader.materialize_component_files(root, None, ("shards",))

    assert read.local_path is not None and lfs_files(read.local_path) == []
    assert git_lfs_server.downloaded == []


def test_a_named_file_is_downloaded_without_a_nested_file_of_its_name(
    tmp_path: Path, git_lfs_server: GitLFSServer
) -> None:
    writer, reader = (
        GitLFSRepositoryBackend("s", git_lfs_server.url, work_dir=base / "work", cache_dir=base / "cache")
        for base in (tmp_path / "writer", tmp_path / "reader")
    )
    root = writer.register(root_tree(tmp_path / "root", {"a.bin": "root", "sub/a.bin": "nested"}), metadata={})

    read = reader.materialize_component_files(root, None, ("a.bin",))

    assert read.local_path is not None and (read.local_path / "a.bin").read_text() == "root"
    assert len(git_lfs_server.downloaded) == 1


def test_a_named_lfs_file_may_end_in_a_space(tmp_path: Path, git_lfs_server: GitLFSServer) -> None:
    writer, reader = (
        GitLFSRepositoryBackend("s", git_lfs_server.url, work_dir=base / "work", cache_dir=base / "cache")
        for base in (tmp_path / "writer", tmp_path / "reader")
    )
    files = {"sub/.gitattributes": "model* filter=lfs\n", "sub/model ": "weights"}
    root = writer.register(root_tree(tmp_path / "root", files), metadata={})

    read = reader.materialize_component_files(root, None, ("sub/model ",))

    assert read.local_path is not None and (read.local_path / "sub/model ").read_text() == "weights"
    assert len(git_lfs_server.downloaded) == 1


def object_bytes(repository: Path) -> int:
    """The bytes of the LFS objects that the local ``repository`` holds."""
    return sum(path.stat().st_size for path in (repository / "lfs" / "objects").rglob("*") if path.is_file())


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
def test_local_repository_paths_and_file_urls_follow_the_same_directory_lifecycle(tmp_path: Path) -> None:
    for name in ("repo", "nested/artifacts.git"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        for directory in (False, True):
            if directory:
                path.mkdir()
            for reference in (str(path), path.as_uri()):
                assert local_directory(reference) == (path if directory else None)
        path.rmdir()
        path.write_text("ordinary file")
        assert local_directory(str(path)) is None and local_directory(path.as_uri()) is None
    assert local_directory("https://huggingface.co/org/reef-artifacts") is None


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


@pytest.mark.integration
def test_an_archived_scenario_id_stays_known_to_every_later_process(tmp_path: Path, fake_git_lfs: None) -> None:
    """The archived ref records a deleted scenario's ID, so a factory of another process refuses to reuse it."""
    remote = tmp_path / "artifacts.git"

    def factory(name: str) -> GitLFSArtifactBackend:
        return GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / name, cache_dir=tmp_path / f"{name}-cache")

    control = factory("control")
    control("math").register(root_tree(tmp_path / "root", {"rules.md": "x"}), metadata={})
    assert not control.has_archived_registration("math")
    control.archive_registration("math")
    later = factory("later")
    assert later.has_archived_registration("math") and not later.has_registration("math")
    assert not later.has_archived_registration("code")


@pytest.mark.integration
def test_publish_recovers_when_git_loses_the_reply_after_advancing_head(tmp_path, fake_git_lfs, monkeypatch):
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    parent = backend.register(root_tree(tmp_path / "root"), metadata={})
    push = GitWorkspace.push
    lost = []

    def lose_reply(workspace: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        push(workspace, *updates, atomic=atomic)
        lost.append((updates[-1].name, updates[-1].expected))
        raise ArtifactPublicationError("reply lost")

    monkeypatch.setattr(GitWorkspace, "push", lose_reply)
    published = backend.publish(root_tree(tmp_path / "next", {"model.txt": "new"}), expected_parent=parent)
    assert lost == [(backend.ref_name, parent.revision)]
    assert backend.current() == published
    # A staged snapshot whose reply is lost is stored too, and so is the move of the head to it.
    staged = backend.publish(
        root_tree(tmp_path / "staged", {"model.txt": "staged"}), expected_parent=published, advance_head=False
    )
    backend.commit_snapshot(staged, expected_parent=published)
    assert backend.current() == staged and len(lost) == 3


@pytest.mark.integration
def test_repository_stage_preserves_readonly_hardlinks_and_skips_git_lfs_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    real_git_lfs = shutil.which("git-lfs")
    assert real_git_lfs is not None
    clean_log = tmp_path / "git-lfs-clean.log"
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "git-lfs"
    shim.write_text(
        f'#!/bin/sh\nif [ "$1" = "clean" ]; then echo "$@" >> "{clean_log}"; fi\nexec "{real_git_lfs}" "$@"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim_dir}{os.pathsep}{os.environ['PATH']}")

    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    shared_source = tmp_path / "hf-shared.safetensors"
    shared_bytes = b"shared-hf-" * 1024
    shared_source.write_bytes(shared_bytes)
    root_bytes = b"sole-root-" * 1024
    root_dir = tmp_path / "root"
    root_dir.mkdir()
    (root_dir / "sole.safetensors").write_bytes(root_bytes)
    os.link(shared_source, root_dir / "shared.safetensors")
    root = backend.register(Artifact.local(root_dir), metadata={})
    shared_oid = hashlib.sha256(shared_bytes).hexdigest()
    stored_shared = remote / "lfs" / "objects" / shared_oid[:2] / shared_oid[2:4] / shared_oid
    assert stored_shared.read_bytes() == shared_bytes
    assert not same_file(stored_shared, shared_source)
    assert stat.S_IMODE(shared_source.stat().st_mode) & 0o200

    # Materialize parent into a separate reader cache so its LFS files are read-only (0o444).
    reader = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "r-work", cache_dir=tmp_path / "r-cache")
    parent_path = reader.materialize(root).local_path
    assert parent_path is not None
    # Use backend's own cache tree as carried_from; verify Repository.stage preserves read-only hardlinks.
    carried_dir = tmp_path / "carried-candidate"
    carried_dir.mkdir()
    parent_cache_file = tmp_path / "cache" / root.revision / "sole.safetensors"
    parent_cache_file.chmod(0o444)
    os.link(parent_cache_file, carried_dir / "sole.safetensors")
    (carried_dir / "extra.safetensors").write_bytes(b"extra-shard-" * 1024)

    repository = Repository(
        backend,
        root,
        current_artifact=root,
        checkpoint_artifact=root,
        local_dir=tmp_path / "staging",
    )
    staged = repository.stage(1, Artifact.local(carried_dir), parent=root)
    assert staged.local_path is not None
    assert same_file(staged.local_path / "sole.safetensors", parent_cache_file)
    parent_cache_file.chmod(0)
    try:
        published = repository.publish(staged, expected_parent=root)
    finally:
        parent_cache_file.chmod(0o444)
    assert run_git("--git-dir", str(remote), "show", f"{published.revision}:sole.safetensors").startswith(
        "version https://git-lfs.github.com/spec/v1"
    )
    assert not clean_log.exists() or not clean_log.read_text().strip()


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
    real_run = GitClient.run

    def spy_run(self: GitClient, command, **kwargs):
        git_calls.append(tuple(command))
        return real_run(self, command, **kwargs)

    monkeypatch.setattr(GitClient, "run", spy_run)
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


class GitCommands:
    """The Git commands that ``GitClient`` ran since ``clear``, by the name of the command."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.commands: list[tuple[str, ...]] = []
        run = GitClient.run

        def recorded_run(client: GitClient, command: Sequence[str], **options: Any) -> str:
            self.commands.append(tuple(command[1:]))
            return run(client, command, **options)

        monkeypatch.setattr(GitClient, "run", recorded_run)

    def clear(self) -> None:
        self.commands.clear()

    def named(self, name: str) -> list[tuple[str, ...]]:
        return [command for command in self.commands if command[0] == name]

    def ref_reads(self, repository: Path) -> list[tuple[str, ...]]:
        return [
            command
            for command in self.commands
            if len(command) >= 3
            and command[0] == "--git-dir"
            and command[1] == str(repository)
            and command[2] == "for-each-ref"
        ]


def two_components(first: str, second: str) -> dict[str, object]:
    """The storage metadata of a snapshot of the components ``weights`` and ``harness`` with these artifact IDs."""
    return {
        "components": {
            "weights": {"artifact_id": first, "metadata": {}},
            "harness": {"artifact_id": second, "metadata": {}},
        }
    }


@pytest.mark.integration
def test_a_publication_reads_all_refs_once_and_moves_them_in_one_push(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = tmp_path / "artifacts.git"
    training, control, reader = (
        GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / name, cache_dir=tmp_path / f"{name}-cache")
        for name in ("training", "control", "reader")
    )
    commands = GitCommands(monkeypatch)
    root = control.register(
        root_tree(tmp_path / "root", {"weights/w.txt": "0", "harness/h.txt": "0"}), metadata=two_components("w0", "h0")
    )
    assert len(commands.ref_reads(remote)) == len(commands.named("push")) == 1
    assert commands.named("ls-remote") == []

    for name in ("w", "h"):
        training.contents.store(f"job:{name}", root_tree(tmp_path / name, {f"{name}.txt": "1"}).local_path or tmp_path)
    commands.clear()
    staged = control.publish_stored(
        {"weights": StoredFiles(content="job:w"), "harness": StoredFiles(content="job:h")},
        metadata=two_components("w1", "h1"),
        expected_parent=root,
        advance_head=False,
    )
    # The head, two contents and two bindings in one read; two commits in one fetch; three refs in one push.
    assert len(commands.ref_reads(remote)) == len(commands.named("fetch")) == len(commands.named("push")) == 1
    assert commands.named("ls-remote") == []
    (push,) = commands.named("push")
    assert "--atomic" in push and sum(option.startswith("--force-with-lease=") for option in push) == 2

    commands.clear()
    control.commit_snapshot(staged, expected_parent=root)
    control.contents.discard("job:w")
    # The discard also deletes the refs of the clone that keep the content's commit, with two local commands.
    assert [command[0] for command in commands.commands] == ["push", "push", "for-each-ref", "update-ref"]
    # What the process published it does not read again, and another process reads two bindings at once.
    commands.clear()
    assert control.artifact_snapshot("w1") == control.artifact_snapshot("h1") == staged
    assert commands.commands == []
    assert reader.artifact_snapshots({"w1", "h1", "h0"}) == {"w1": staged, "h1": staged, "h0": root}
    assert len(commands.ref_reads(remote)) == len(commands.named("fetch")) == 1
    assert commands.named("ls-remote") == []
    assert reader.current() == staged


@pytest.mark.integration
def test_a_remote_without_atomic_push_gets_the_bindings_first_and_the_head_last(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = tmp_path / "artifacts.git"
    run_git("init", "--bare", "-q", str(remote))
    run_git("--git-dir", str(remote), "config", "receive.advertiseAtomic", "false")
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    commands = GitCommands(monkeypatch)
    root = backend.register(root_tree(tmp_path / "root"), metadata={})
    commands.clear()
    published = backend.publish(root_tree(tmp_path / "next", {"a.txt": "1"}), expected_parent=root)
    # The first push learned that the remote has no atomic push, so this one does not try it.
    pushes = commands.named("push")
    assert not any("--atomic" in push for push in pushes)
    assert [push[-1].split(":")[1].startswith(backend.artifact_ref_prefix) for push in pushes] == [True, False]
    assert backend.current() == published

    # Another process moved the head, so the push of the head is refused, after the binding went.
    other = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work-2", cache_dir=tmp_path / "cache-2")
    late = root_tree(tmp_path / "late", {"a.txt": "2"})
    ls_remote = GitWorkspace.ls_remote
    moved = []

    def move_after_the_read(workspace: GitWorkspace, *names: str) -> dict[str, str]:
        refs = ls_remote(workspace, *names)
        if workspace is backend._workspace and not moved:
            moved.append(other.publish(root_tree(tmp_path / "won", {"a.txt": "3"}), expected_parent=published))
        return refs

    monkeypatch.setattr(GitWorkspace, "ls_remote", move_after_the_read)
    with pytest.raises(ArtifactConflictError, match="repository is at"):
        backend.publish(late, expected_parent=published)
    assert backend.current() == moved[0]


@pytest.mark.integration
@pytest.mark.parametrize("files", ["the same files", "other files"])
def test_an_id_that_another_process_binds_meanwhile_is_compared(
    files: str, tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two processes publish one artifact ID on one parent. The second one read no binding of it."""
    remote = tmp_path / "artifacts.git"
    first, second = (
        GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / name, cache_dir=tmp_path / f"{name}-cache")
        for name in ("first", "second")
    )
    root = first.register(root_tree(tmp_path / "root"), metadata={})
    push = GitWorkspace.push
    bound: list[SnapshotRef] = []

    def tree(name: str, text: str) -> Artifact:
        directory = root_tree(tmp_path / name, {"rules.md": text}).local_path
        assert directory is not None
        return Artifact.local(directory, artifact_id="a1")

    def bind_first(workspace: GitWorkspace, *updates: RefUpdate, atomic: bool = True) -> None:
        if workspace is second._workspace and not bound:
            bound.append(first.publish(tree("bound", "x"), expected_parent=root, advance_head=False))
        push(workspace, *updates, atomic=atomic)

    monkeypatch.setattr(GitWorkspace, "push", bind_first)
    if files == "the same files":
        published = second.publish(tree("same", "x"), expected_parent=root)
        assert second.current() == published
    else:
        with pytest.raises(ArtifactConflictError, match="already names different"):
            second.publish(tree("other", "y"), expected_parent=root)
        assert second.current() == root
    assert second.artifact_snapshot("a1") == bound[0]


@pytest.mark.integration
def test_the_host_that_stored_a_version_in_a_remote_repository_does_not_download_it(
    tmp_path: Path, git_lfs_server: GitLFSServer
) -> None:
    """The clone keeps the LFS objects of its last two uploads. A reader of the host links them, and Git LFS downloads
    the objects of an older version, or of a version that another host stored."""
    storing, importing, other = (
        GitLFSRepositoryBackend(
            "agent", git_lfs_server.url, work_dir=tmp_path / name, cache_dir=tmp_path / f"{name}-cache"
        )
        # The services of one process share the work directory.
        for name in ("storing", "storing", "other")
    )
    byte_count = 64 * 1024 + 3
    versions = [storing.register(root_tree(tmp_path / "root"), metadata={})]
    object_ids = [hashlib.sha256(bytes([step]) * byte_count).hexdigest() for step in range(4)]
    for step in (1, 2, 3):
        export = tmp_path / f"export-{step}"
        export.mkdir()
        (export / "model.safetensors").write_bytes(bytes([step]) * byte_count)
        (export / "config.json").write_text("{}")
        (importing if step == 2 else storing).contents.store(f"job:{step}", export)
        shutil.rmtree(export)
        versions.append(
            storing.publish_stored(
                StoredFiles(content=f"job:{step}"), metadata={"artifact_id": f"a{step}"}, expected_parent=versions[-1]
            )
        )
        storing.contents.discard(f"job:{step}")
    assert git_lfs_server.uploaded == object_ids[1:]
    assert copies_of(tmp_path / "storing", byte_count) == 2

    def weights(backend: GitLFSRepositoryBackend, step: int) -> Path:
        local = backend.materialize(versions[step]).local_path
        assert local is not None and (local / "config.json").read_text() == "{}"
        assert (local / "model.safetensors").read_bytes() == bytes([step]) * byte_count
        return local / "model.safetensors"

    newest = weights(storing, 3)
    weights(storing, 2)
    assert git_lfs_server.downloaded == [] and stat.S_IMODE(newest.stat().st_mode) == 0o444
    # The versions that were read are links to the kept objects: no second copy.
    kept = tmp_path / "storing" / "repository" / ".git" / "lfs" / "objects"
    assert same_file(newest, kept / object_ids[3][:2] / object_ids[3][2:4] / object_ids[3])
    weights(storing, 1)
    weights(other, 3)
    assert git_lfs_server.downloaded == [object_ids[1], object_ids[3]]
    # A reader gets no pointer in place of bytes that the repository lost.
    git_lfs_server.objects.clear()
    with pytest.raises(ArtifactMaterializationError):
        other.materialize(versions[2])


@pytest.mark.integration
def test_an_executable_lfs_file_stays_executable_on_every_host(tmp_path: Path, git_lfs_server: GitLFSServer) -> None:
    for repository in (tmp_path / "artifacts.git", git_lfs_server.url):
        directory = tmp_path / ("local" if isinstance(repository, Path) else "remote")
        storing, other = (
            GitLFSRepositoryBackend(
                "agent", repository, work_dir=directory / name, cache_dir=directory / f"{name}-cache"
            )
            for name in ("storing", "other")
        )
        # "copy.bin" is an LFS object with the bytes of "tool.bin", and has no execute permission.
        files = {"tool.bin": "#!/bin/sh\n", "run.sh": "#!/bin/sh\n", "copy.bin": "#!/bin/sh\n", "model.bin": "w"}
        root = root_tree(directory / "root", files)
        assert root.local_path is not None
        for name in ("tool.bin", "run.sh"):
            (root.local_path / name).chmod(0o755)
        snapshot = storing.register(root, metadata={})
        for backend in (storing, other):
            local = backend.materialize(snapshot).local_path
            assert local is not None
            # A publication of the checkout reads these modes, so it keeps the file modes of the commit.
            assert {name: stat.S_IMODE((local / name).stat().st_mode) & 0o111 != 0 for name in files} == {
                "tool.bin": True,
                "run.sh": True,
                "copy.bin": False,
                "model.bin": False,
            }


@pytest.mark.integration
def test_two_checkouts_that_link_one_lfs_object_at_the_same_time_keep_their_modes(
    tmp_path: Path, git_lfs_server: GitLFSServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The server configures Git LFS; the repository is local.
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    # "copy.bin" is an LFS object with the bytes of "tool.bin", and has no execute permission.
    root = root_tree(tmp_path / "root", {"tool.bin": "#!/bin/sh\n", "copy.bin": "#!/bin/sh\n"})
    assert root.local_path is not None
    (root.local_path / "tool.bin").chmod(0o755)
    commit = backend.register(root, metadata={}).revision
    for directory in (root.local_path, tmp_path / "cache"):
        shutil.rmtree(directory)
    workspace = backend._workspace
    [stored] = [path for path in workspace.lfs_objects.glob("??/??/*") if path.is_file()]
    assert stored.stat().st_nlink == 1
    executable_linking, plain_waiting, plain_linked = Event(), Event(), Event()
    link = os.link

    class ObservedLock:
        """A lock that tells when a thread has to wait for it."""

        def __init__(self) -> None:
            self.lock = Lock()

        def __enter__(self) -> None:
            if not self.lock.acquire(blocking=False):
                plain_waiting.set()
                self.lock.acquire()

        def __exit__(self, *exc_info: object) -> None:
            self.lock.release()

    def paused_link(source: Path, destination: Path) -> None:
        # The executable's checkout waits after its mode change, until the other checkout linked the object or waits
        # for the lock. Without the lock, the other checkout changes the mode and links first.
        if not executable_linking.is_set():
            executable_linking.set()
            assert became_true(lambda: plain_waiting.is_set() or plain_linked.is_set(), timeout_seconds=30)
            link(source, destination)
            return
        link(source, destination)
        plain_linked.set()

    monkeypatch.setattr(
        workspace, "linking", git_lfs_objects.ObjectLinking(ObservedLock(), workspace.linking.lock_file)
    )
    monkeypatch.setattr(git_lfs_objects.os, "link", paused_link)
    with ThreadPoolExecutor(max_workers=2) as pool:
        executable = pool.submit(workspace.check_out, tmp_path / "executable" / "tree", commit, ("tool.bin",))
        assert executable_linking.wait(30)
        plain = pool.submit(workspace.check_out, tmp_path / "plain" / "tree", commit, ("copy.bin",))
        executable.result(timeout=30)
        plain.result(timeout=30)
    assert stat.S_IMODE((tmp_path / "executable" / "tree" / "tool.bin").stat().st_mode) == 0o555
    assert stat.S_IMODE((tmp_path / "plain" / "tree" / "copy.bin").stat().st_mode) == 0o444


@pytest.mark.integration
def test_a_reader_with_a_full_disk_gets_an_artifact_error_and_no_part_of_the_snapshot(
    tmp_path: Path, git_lfs_server: GitLFSServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer, reader = (
        GitLFSRepositoryBackend(
            "agent", git_lfs_server.url, work_dir=tmp_path / name, cache_dir=tmp_path / f"{name}-cache"
        )
        for name in ("writer", "reader")
    )
    snapshot = writer.register(root_tree(tmp_path / "root", {"model.bin": "weights"}), metadata={})

    def _other_device(source: Path, destination: Path) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    def _no_space(source: Path, destination: Path) -> None:
        Path(destination).write_text("we")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as full:
        # The object is on another file system, so the reader copies it.
        full.setattr("reef.artifact.git_lfs_objects.os.link", _other_device)
        full.setattr("reef.artifact.git_lfs_objects.shutil.copyfile", _no_space)
        with pytest.raises(ArtifactMaterializationError, match="No space left"):
            reader.materialize(snapshot)
    assert not any((tmp_path / "reader-cache").iterdir())
    local = reader.materialize(snapshot).local_path
    assert local is not None and (local / "model.bin").read_text() == "weights"


@pytest.mark.integration
def test_a_snapshot_is_missing_only_when_the_repository_answers(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A training job starts from a snapshot of another host. An error of the network must not say that it is gone."""
    remote = tmp_path / "artifacts.git"
    writer, reader = (
        GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / name, cache_dir=tmp_path / f"{name}-cache")
        for name in ("writer", "reader")
    )
    snapshot = writer.register(root_tree(tmp_path / "root", {"a.txt": "1"}), metadata={})
    with pytest.raises(ArtifactNotFoundError):
        reader.resolve_snapshot("1" * 40)
    remote.rename(tmp_path / "away")
    with pytest.raises(ArtifactPublicationError):
        reader.resolve_snapshot(snapshot.revision)
    (tmp_path / "away").rename(remote)
    git = GitClient.git

    def _failing_fetch(client: GitClient, *args: str) -> str:
        if args[0] == "fetch":
            raise ArtifactPublicationError("the connection was reset")
        return git(client, *args)

    with monkeypatch.context() as unstable:
        unstable.setattr(GitClient, "git", _failing_fetch)
        with pytest.raises(ArtifactPublicationError, match="reset"):
            reader.resolve_snapshot(snapshot.revision)
    assert reader.resolve_snapshot(snapshot.revision) == snapshot


@pytest.mark.integration
def test_a_read_and_a_publication_by_name_do_not_wait_for_an_upload(
    tmp_path: Path, fake_git_lfs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One process stores a checkpoint of the next job while it commits and serves the last one."""
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    root = backend.register(root_tree(tmp_path / "root"), metadata={})
    ready = root_tree(tmp_path / "ready", {"a.txt": "1"}).local_path
    slow = root_tree(tmp_path / "slow", {"a.txt": "2"}).local_path
    assert ready is not None and slow is not None
    backend.contents.store("job:1", ready)
    uploading, release = Event(), Event()

    def held_upload(workspace: GitWorkspace, object_ids: frozenset[str]) -> None:
        uploading.set()
        assert release.wait(60)

    monkeypatch.setattr(GitWorkspace, "upload_objects", held_upload)

    def commit_and_serve() -> str:
        published = backend.publish_stored(
            StoredFiles(content="job:1"), metadata={"artifact_id": "a1"}, expected_parent=root
        )
        backend.contents.discard("job:1")
        local = backend.resolve_artifact("a1").local_path
        assert local is not None and backend.current() == published
        return (local / "a.txt").read_text()

    with ThreadPoolExecutor(max_workers=2) as pool:
        upload = pool.submit(backend.contents.store, "job:2", slow)
        try:
            assert uploading.wait(60)
            assert pool.submit(commit_and_serve).result(timeout=30) == "1"
            assert not upload.done()
        finally:
            release.set()
        upload.result(timeout=30)
    assert (backend.contents.materialize("job:2") / "a.txt").read_text() == "2"


@pytest.mark.integration
def test_a_snapshot_of_several_components_uploads_once_and_a_carried_component_is_not_fetched_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each command to the remote costs a round trip, and each push with the LFS hook looks for objects to upload."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    root = backend.register(root_tree(tmp_path / "root", {"rules.md": "seed"}), metadata={})
    commands: list[tuple[str, ...]] = []
    run = GitClient.run

    def recorded_run(client: GitClient, command: Sequence[str], **options: Any) -> str:
        commands.append(tuple(command))
        return run(client, command, **options)

    def recorded(name: str) -> list[tuple[str, ...]]:
        return [command for command in commands if command[1] == name]

    monkeypatch.setattr(GitClient, "run", recorded_run)
    weights = root_tree(tmp_path / "weights", {"model.safetensors": "weights-payload"})
    harness = root_tree(tmp_path / "harness", {"prompt.txt": "hello"})
    snapshot = compose_snapshot({"weights": weights, "harness": harness}, directory=tmp_path / "composed")
    published = backend.publish(snapshot, expected_parent=root, advance_head=False)
    artifact_refs = {backend.artifact_ref_name(part.artifact_id) for part in (weights, harness)}
    # One command looks up both bindings via local for-each-ref, and one push makes both.
    ref_reads = [
        command
        for command in commands
        if len(command) >= 4 and command[1] == "--git-dir" and command[3] == "for-each-ref"
    ]
    assert recorded("ls-remote") == []
    assert [artifact_refs.intersection(command) for command in ref_reads if artifact_refs & {*command}] == [
        artifact_refs
    ]
    pushed_refs = [{part.split(":")[-1] for part in command} for command in recorded("push")]
    assert [artifact_refs.intersection(refs) for refs in pushed_refs if artifact_refs & refs] == [artifact_refs]

    commands.clear()
    carried = {"components": {"weights": {"artifact_id": weights.artifact_id, "metadata": {}}}}
    backend.publish_stored(
        StoredFiles(artifact_id=weights.artifact_id), metadata=carried, expected_parent=root, advance_head=False
    )
    assert recorded("push") and not [command for command in recorded("fetch") if published.revision in command]


def test_a_git_command_over_its_time_ends_with_the_processes_that_it_started(tmp_path: Path) -> None:
    client = GitClient(tmp_path)
    held = tmp_path / "held"
    os.mkfifo(held)
    reader = os.open(held, os.O_RDONLY | os.O_NONBLOCK)

    def child_ended() -> bool:
        try:
            return os.read(reader, 1) == b""
        except BlockingIOError:
            return False

    started = time.monotonic()
    try:
        # The child holds the output pipe open, as the transport process of a stalled remote does.
        with pytest.raises(ArtifactSourceError, match="no answer in 0"):
            client.run(("sh", "-c", f"sleep 60 3> '{held}' & wait"), source_error=True, timeout_s=0.3)
        assert became_true(child_ended, timeout_seconds=30)
        assert time.monotonic() - started < 50
    finally:
        os.close(reader)
    assert client.run(("echo", "ref"), timeout_s=30) == "ref"
    assert client.run(("cat",), input_text="ref\n", timeout_s=30) == "ref"
    with pytest.raises(ArtifactSourceError, match="broken"):
        client.run(("sh", "-c", "echo broken >&2; exit 3"), source_error=True, timeout_s=30)


@pytest.mark.parametrize("timeout_s", [None, 30.0])
def test_a_git_command_reads_and_writes_exact_bytes(tmp_path: Path, timeout_s: float | None) -> None:
    client = GitClient(tmp_path)
    text = "first\r\nnaïve \udcff\nlast"
    assert client.run(("cat",), input_text=text, timeout_s=timeout_s) == text
    with pytest.raises(ArtifactPublicationError, match="broken"):
        client.run(("sh", "-c", "echo broken >&2; exit 3"), timeout_s=timeout_s)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("attributes", "writer_autocrlf", "reader_autocrlf"),
    [
        (None, None, None),
        ("* text=auto\n", None, None),
        ("* text=auto\n*.md text eol=crlf\n*.sh text eol=crlf\n*.id ident\n", None, None),
        (None, "input", "input"),
        (None, "true", "true"),
        (None, None, "true"),
        ("* text=auto\n", "input", "true"),
    ],
)
def test_text_files_preserve_exact_bytes_across_autocrlf_and_gitattributes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attributes: str | None,
    writer_autocrlf: str | None,
    reader_autocrlf: str | None,
) -> None:
    """Plain text files keep exact CRLF/LF bytes, executable bits, and LFS binary objects regardless of
    ``core.autocrlf`` or ``.gitattributes`` entries inside the stored or published directory."""

    def configure_account(name: str, autocrlf: str | None) -> None:
        config = tmp_path / f"gitconfig-{name}"
        config.write_text(f"[core]\n\tautocrlf = {autocrlf}\n" if autocrlf else "", encoding="utf-8")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
        monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)

    payloads = {
        "prompt.md": b"line one\r\nline two\r\n",
        "run.sh": b"#!/bin/sh\necho ok\n",
        "notes.id": b"$Id$\n",
        "sub/nested.txt": b"a\r\nb\nc\r\n",
        "model.safetensors": b"W\r\n" * 400,
    }
    remote = tmp_path / "artifacts.git"
    configure_account("writer", writer_autocrlf)
    writer = GitLFSRepositoryBackend(
        "agent", remote, work_dir=tmp_path / "writer" / "work", cache_dir=tmp_path / "writer" / "cache"
    )
    root_dir = tmp_path / "root"
    root_dir.mkdir()
    (root_dir / "base.json").write_bytes(b"{\r\n}\r\n")
    root = writer.register(Artifact.local(root_dir), metadata={})

    source = tmp_path / "source"
    source.mkdir()
    for relative, data in payloads.items():
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (source / "run.sh").chmod(0o755)
    if attributes is not None:
        (source / ".gitattributes").write_bytes(attributes.encode("utf-8"))

    writer.contents.store("content-1", source)
    snapshot = writer.publish(Artifact.local(source), expected_parent=root)
    writer_checkout = writer.materialize(snapshot).local_path
    assert writer_checkout is not None

    # The LFS-tracked file must still be stored as an LFS object, not raw Git text.
    weight_oid = hashlib.sha256(payloads["model.safetensors"]).hexdigest()
    assert (remote / "lfs" / "objects" / weight_oid[:2] / weight_oid[2:4] / weight_oid).is_file()

    configure_account("reader", reader_autocrlf)
    reader = GitLFSRepositoryBackend(
        "agent", remote, work_dir=tmp_path / "reader" / "work", cache_dir=tmp_path / "reader" / "cache"
    )
    reader_content = reader.contents.materialize("content-1")
    reader_checkout = reader.materialize(snapshot).local_path
    assert reader_checkout is not None

    for checkout in (reader_content, writer_checkout, reader_checkout):
        for relative, expected in payloads.items():
            assert (checkout / relative).read_bytes() == expected, relative
        assert stat.S_IMODE((checkout / "run.sh").stat().st_mode) & stat.S_IXUSR != 0
    if attributes is not None:
        assert (reader_content / ".gitattributes").read_bytes() == attributes.encode("utf-8")


@pytest.mark.integration
def test_file_changes_preserves_symlink_mode_and_git_client_keeps_env_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct ``file_changes`` preserves symlink mode ``120000`` and executable mode ``100755`` with
    ``* text=auto``, while ``GitClient`` keeps existing ``GIT_CONFIG_*`` entries from the environment."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")
    monkeypatch.setenv("GIT_CONFIG_KEY_1", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", "Reef Test")

    client = GitClient(tmp_path)
    assert client.run(("git", "config", "--get", "core.autocrlf")) == "false"
    assert client.run(("git", "config", "--get", "user.name")) == "Reef Test"

    remote = tmp_path / "artifacts.git"
    backend = GitLFSRepositoryBackend("agent", remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    source = tmp_path / "source"
    source.mkdir()
    (source / ".gitattributes").write_bytes(b"* text=auto\n")
    (source / "prompt.txt").write_bytes(b"hello\r\nworld\r\n")
    (source / "run.sh").write_bytes(b"#!/bin/sh\necho hi\n")
    (source / "run.sh").chmod(0o755)
    (source / "link.txt").symlink_to("prompt.txt")
    (source / "model.safetensors").symlink_to("prompt.txt")

    paths = (".gitattributes", "prompt.txt", "run.sh", "link.txt", "model.safetensors")
    changes, object_ids = backend._workspace.file_changes(source, paths)
    assert object_ids == set()
    commit = backend._workspace.commit(changes, parent=None, message="direct")
    entries = {
        line.split("\t", 1)[1]: line.split("\t", 1)[0].split()[0]
        for line in backend._workspace.client.git("ls-tree", "-z", commit).split("\0")
        if line
    }
    assert entries == {
        ".gitattributes": "100644",
        "prompt.txt": "100644",
        "run.sh": "100755",
        "link.txt": "120000",
        "model.safetensors": "120000",
    }
    raw_prompt = subprocess.run(
        ["git", "--git-dir", str(backend._workspace.clone_dir / ".git"), "cat-file", "blob", f"{commit}:prompt.txt"],
        check=True,
        capture_output=True,
    ).stdout
    assert raw_prompt == b"hello\r\nworld\r\n"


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
    real_fsync_file = git_lfs_local.fsync_file

    def spy_fsync_dir(directory: Path) -> None:
        fsynced_dirs.append(directory.resolve())
        real_fsync_dir(directory)

    def spy_fsync_file(file_path: Path) -> None:
        fsynced_files.append(file_path.resolve())
        real_fsync_file(file_path)

    monkeypatch.setattr(durable_files, "fsync_dir", spy_fsync_dir)
    monkeypatch.setattr(git_lfs_local, "fsync_file", spy_fsync_file)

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
    real_fsync_file = git_lfs_local.fsync_file
    real_fsync_dir = durable_files.fsync_dir

    def record_file(path: Path) -> None:
        events.append(("file", path.resolve()))
        real_fsync_file(path)

    def record_dir(path: Path) -> None:
        events.append(("dir", path.resolve()))
        real_fsync_dir(path)

    monkeypatch.setattr(git_lfs_local, "fsync_file", record_file)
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
    real_fsync_file = git_lfs_local.fsync_file
    real_fsync_dir = durable_files.fsync_dir

    def spy_file(path: Path) -> None:
        fsynced_files.append(path.resolve())
        real_fsync_file(path)

    def spy_dir(path: Path) -> None:
        fsynced_dirs.append(path.resolve())
        real_fsync_dir(path)

    monkeypatch.setattr(git_lfs_local, "fsync_file", spy_file)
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

    monkeypatch.setattr(git_lfs_local, "fsync_file", record_file)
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
def test_custom_gitattributes_lfs_selection_and_non_lfs_filter_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom ``filter=lfs`` rules in a source tree's ``.gitattributes`` (root and nested) still classify files
    for LFS storage, built-in LFS patterns win even if unset by the tree, non-LFS files keep exact bytes under
    ``* text=auto``, and arbitrary non-LFS clean/smudge filters never execute during publish or checkout."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    sentinel = tmp_path / "filter-ran"
    filter_cmd = f"{shlex.quote(sys.executable)} -c " + shlex.quote(
        f"import pathlib, sys; pathlib.Path({str(sentinel)!r}).write_text('ran'); "
        "sys.stdout.buffer.write(b'FILTERED:' + sys.stdin.buffer.read())"
    )
    git_config = {
        "filter.evil.clean": filter_cmd,
        "filter.evil.smudge": filter_cmd,
        "filter.evil.required": "true",
    }
    remote = tmp_path / "artifacts.git"
    writer = GitLFSRepositoryBackend(
        "agent",
        remote,
        work_dir=tmp_path / "writer" / "work",
        cache_dir=tmp_path / "writer" / "cache",
        git_config=git_config,
    )
    root = writer.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})

    payloads = {
        "model.gguf": b"custom-gguf-weights\r\n" * 64,
        "sub/layer.weights": b"nested-custom-weights\r\n" * 64,
        "base.safetensors": b"builtin-lfs-weights\r\n" * 64,
        "notes.txt": b"line one\r\nline two\r\n",
        "script.evil": b"untouched\r\n",
    }
    source = tmp_path / "source"
    (source / "sub").mkdir(parents=True)
    (source / ".gitattributes").write_bytes(
        b"* text=auto\n*.gguf filter=lfs diff=lfs merge=lfs -text\n*.evil filter=evil\n*.safetensors -filter\n"
    )
    (source / "sub" / ".gitattributes").write_bytes(b"*.weights filter=lfs\n")
    for relative, data in payloads.items():
        (source / relative).write_bytes(data)

    writer.contents.store("custom-lfs", source)
    snapshot = writer.publish(Artifact.local(source), expected_parent=root)
    writer_checkout = writer.materialize(snapshot).local_path
    assert writer_checkout is not None

    for lfs_name in ("model.gguf", "sub/layer.weights", "base.safetensors"):
        oid = hashlib.sha256(payloads[lfs_name]).hexdigest()
        assert (remote / "lfs" / "objects" / oid[:2] / oid[2:4] / oid).is_file(), lfs_name
        blob = subprocess.run(
            ["git", "--git-dir", str(remote), "cat-file", "blob", f"{snapshot.revision}:{lfs_name}"],
            check=True,
            capture_output=True,
        ).stdout
        assert blob.startswith(b"version https://git-lfs.github.com/spec/v1\n"), lfs_name

    for plain_name in ("notes.txt", "script.evil"):
        blob = subprocess.run(
            ["git", "--git-dir", str(remote), "cat-file", "blob", f"{snapshot.revision}:{plain_name}"],
            check=True,
            capture_output=True,
        ).stdout
        assert blob == payloads[plain_name], plain_name

    reader = GitLFSRepositoryBackend(
        "agent",
        remote,
        work_dir=tmp_path / "reader" / "work",
        cache_dir=tmp_path / "reader" / "cache",
        git_config=git_config,
    )
    reader_content = reader.contents.materialize("custom-lfs")
    reader_checkout = reader.materialize(snapshot).local_path
    assert reader_checkout is not None
    for checkout in (writer_checkout, reader_checkout, reader_content):
        for relative, expected in payloads.items():
            assert (checkout / relative).read_bytes() == expected, (checkout, relative)
    assert not sentinel.exists()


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
@pytest.mark.integration
def test_git_blob_bytes_ignore_checkout_line_ending_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    backend = GitLFSRepositoryBackend(
        "agent", tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    workspace = backend._workspace
    source = tmp_path / "source"
    source.mkdir()

    @settings(max_examples=6, deadline=None)
    @given(
        st.lists(st.sampled_from(["\n", "\r", "\r\n"]), min_size=1, max_size=10),
        st.sampled_from(["lf", "crlf"]),
        st.booleans(),
    )
    @example(["\r\n", "\n", "\r"], "lf", True)
    @example(["\n"], "crlf", False)
    def check(endings, rule, executable):
        payload = "".join(f"β-{i}{end}" for i, end in enumerate(endings)).encode()
        (source / ".gitattributes").write_text(f"*.txt text eol={rule}\n")
        file = source / "message.txt"
        file.write_bytes(payload)
        file.chmod(0o755 if executable else 0o644)
        changes, objects = workspace.file_changes(source, (".gitattributes", file.name))
        assert not objects
        commit = workspace.commit(changes, parent=None, message="exact text")
        raw = subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{file.name}"], cwd=workspace.clone_dir)
        assert raw == payload
        mode = workspace.client.git("ls-tree", commit, "--", file.name).split()[0]
        assert mode == ("100755" if executable else "100644")

    check()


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
        patch.setattr(git_lfs_local, "fsync_file", events.append)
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


@pytest.mark.integration
def test_local_ref_reads_use_for_each_ref_with_ls_remote_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local bare repositories answer exact and ``refs/.../*`` reads via ``for-each-ref``, matching ``ls-remote``
    semantics, falling back to ``ls-remote`` for arbitrary globs and remote repositories, and raising
    ``ArtifactSourceError`` when a local repository is unreadable."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    remote = tmp_path / "artifacts.git"
    factory = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    backend = factory.build_backend("agent")
    root = backend.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})
    run_git("--git-dir", str(remote), "update-ref", "refs/reef/nested/foo/bar", root.revision)
    run_git("--git-dir", str(remote), "update-ref", "refs/reef/contents/demo/item", root.revision)
    run_git("--git-dir", str(remote), "update-ref", "refs/heads/reef/scenarios/other", root.revision)
    run_git("--git-dir", str(remote), "update-ref", f"refs/tags/reef/releases/{root.revision}", root.revision)

    commands = GitCommands(monkeypatch)
    # Exact name does not match child refs under the same path prefix.
    assert backend._workspace.ls_remote("refs/reef/nested/foo") == {}
    # Trailing /* descends recursively across slashes, matching ls-remote.
    assert backend._workspace.ls_remote("refs/reef/contents/*") == {"refs/reef/contents/demo/item": root.revision}
    expected_reef_refs = {
        backend.ref_name: root.revision,
        **dict.fromkeys(backend.binding_refs(backend.stored_snapshot(root.revision).storage_metadata), root.revision),
        "refs/reef/nested/foo/bar": root.revision,
        "refs/reef/contents/demo/item": root.revision,
    }
    assert backend._workspace.ls_remote("refs/reef/*") == expected_reef_refs
    assert backend._workspace.ls_remote("refs/heads/reef/*", "refs/tags/reef/*") == {
        "refs/heads/reef/scenarios/other": root.revision,
        f"refs/tags/reef/releases/{root.revision}": root.revision,
    }
    assert commands.named("ls-remote") == []
    assert len(commands.ref_reads(remote)) == 4

    # Factory registration/archive/content reads also use for-each-ref locally.
    commands.clear()
    assert factory.has_persisted_registration("agent") is True
    assert factory.persisted_registrations() == ("agent",)
    assert factory.has_archived_registration("agent") is False
    assert commands.named("ls-remote") == []
    assert len(commands.ref_reads(remote)) == 3

    # Non-prefix glob falls back to ls-remote for exact Git wildmatch semantics.
    commands.clear()
    assert backend._workspace.ls_remote("refs/reef/nested/f*") == {"refs/reef/nested/foo/bar": root.revision}
    assert len(commands.named("ls-remote")) == 1
    assert commands.ref_reads(remote) == []

    # Repository init layout check rejects foreign refs via for-each-ref.
    commands.clear()
    with pytest.raises(ArtifactSourceError, match="keeps its refs under"):
        factory.build_backend("second")
    assert commands.named("ls-remote") == []
    assert commands.ref_reads(remote)

    # Corrupt/missing local repo still surfaces ArtifactSourceError on factory ref reads.
    broken = tmp_path / "broken"
    broken.mkdir()
    broken_factory = GitLFSRepositoryBackend.factory(
        broken, work_dir=tmp_path / "broken-work", cache_dir=tmp_path / "broken-cache"
    )
    with pytest.raises(ArtifactSourceError):
        broken_factory.has_persisted_registration("agent")


@pytest.mark.integration
def test_remote_ref_reads_still_use_ls_remote(
    tmp_path: Path, git_lfs_server: GitLFSServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote HTTP repositories continue to read refs with ``git ls-remote``."""
    backend = GitLFSRepositoryBackend(
        "agent", git_lfs_server.url, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    root = backend.register(root_tree(tmp_path / "root", {"notes.txt": "hi"}), metadata={})
    commands = GitCommands(monkeypatch)
    assert backend._workspace.ls_remote(backend.ref_name) == {backend.ref_name: root.revision}
    assert len(commands.named("ls-remote")) == 1
    assert not any("for-each-ref" in command for command in commands.commands)


def test_check_tools_caches_success_per_path_and_skips_caching_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``check_tools`` runs version checks once per ``(PATH, PATHEXT)`` and retries after failures."""
    from reef.artifact import git_lfs_contents

    monkeypatch.setattr(git_lfs_contents, "VERIFIED_TOOL_PATHS", set())
    first_bin = tmp_path / "bin-a"
    second_bin = tmp_path / "bin-b"
    first_bin.mkdir()
    second_bin.mkdir()
    monkeypatch.setenv("PATH", str(first_bin))
    calls: list[tuple[str, ...]] = []
    fail_lfs = True

    def fake_run(client: GitClient, command: Sequence[str], **options: Any) -> str:
        cmd = tuple(command)
        calls.append(cmd)
        if cmd == ("git", "lfs", "version") and fail_lfs:
            raise ArtifactSourceError("missing git-lfs")
        return "ok"

    monkeypatch.setattr(GitClient, "run", fake_run)
    with pytest.raises(ArtifactSourceError, match="install the Git LFS"):
        git_lfs_contents.check_tools()
    assert calls == [("git", "--version"), ("git", "lfs", "version")]

    # Failure is not cached: retrying on the same PATH succeeds and caches it.
    calls.clear()
    fail_lfs = False
    git_lfs_contents.check_tools()
    assert calls == [("git", "--version"), ("git", "lfs", "version")]

    # Second call on the same PATH skips both subprocesses.
    calls.clear()
    git_lfs_contents.check_tools()
    assert calls == []

    # Switching PATH checks again.
    monkeypatch.setenv("PATH", str(second_bin))
    git_lfs_contents.check_tools()
    assert calls == [("git", "--version"), ("git", "lfs", "version")]


@pytest.mark.integration
def test_direct_backend_accepts_relative_local_repository_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct ``GitLFSRepositoryBackend`` callers may pass a relative ``Path``; ``for-each-ref`` resolves it to an
    absolute ``--git-dir`` before running with ``cwd=clone_dir``."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.chdir(tmp_path)
    relative_repo = Path("artifacts.git")
    expected_repo = (tmp_path / relative_repo).absolute()

    commands = GitCommands(monkeypatch)
    backend = GitLFSRepositoryBackend("agent", relative_repo, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    assert backend._workspace.local_repository == expected_repo
    assert commands.named("ls-remote") == []
    assert commands.ref_reads(expected_repo)

    root = backend.register(root_tree(tmp_path / "root", {"seed.txt": "seed\n"}), metadata={})
    commands.clear()
    reopened = GitLFSRepositoryBackend(
        "agent", relative_repo, work_dir=tmp_path / "work-reopen", cache_dir=tmp_path / "cache"
    )
    assert reopened._workspace.local_repository == expected_repo
    assert reopened.current() == root
    assert commands.named("ls-remote") == []
    assert commands.ref_reads(expected_repo)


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
def test_remote_registration_reads_bound_waits_and_recover_from_an_unavailable_repository(tmp_path, monkeypatch):
    from reef.artifact import git_lfs

    limits = []

    def refs(client, repository, names, **kwargs):
        limits.append(kwargs["timeout_s"])
        if len(limits) == 4:
            raise ArtifactSourceError("unavailable")
        if len(limits) <= 3:
            return {}
        return {factory._refs.scenario(encoded_scenario("demo")): "a" * 40}

    monkeypatch.setattr(git_lfs, "read_remote_refs", refs)
    factory = GitLFSRepositoryBackend.factory(
        "https://example.invalid/artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    assert not factory.has_persisted_registration("demo")
    assert not factory.has_archived_registration("demo")
    assert factory.persisted_registrations() == ()
    with pytest.raises(ArtifactSourceError, match="unavailable"):
        factory.list_registrations()
    assert factory.list_registrations() == ("demo",)
    assert factory.has_persisted_registration("demo")
    assert limits == [git_lfs.REGISTRATION_CHECK_TIMEOUT_SECONDS] * 6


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
