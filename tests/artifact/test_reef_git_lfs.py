"""The Git LFS backend: publication, snapshots, credentials, bindings and remote registration."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import (
    Artifact,
    ArtifactConflictError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
)
from reef.artifact.backend import DefaultStart, RepositoryBackend, RepositoryBackendContext, StoredFiles
from reef.artifact.git_client import GitClient, RefUpdate
from reef.artifact.git_lfs import GitLFSArtifactBackend, GitLFSRepositoryBackend
from reef.artifact.git_lfs_clone import local_directory
from reef.artifact.git_lfs_contents import token_config
from reef.artifact.git_lfs_refs import HUB_REFS, encoded_scenario
from reef.artifact.git_lfs_tree import same_file
from reef.artifact.git_lfs_workspace import GitWorkspace
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.core.plugins import PluginConfigError
from reef.core.snapshot import SnapshotRef
from tests.support.git_lfs import GitLFSServer
from tests.support.polling import became_true
from tests.support.reef_git_lfs import GitCommands, files_of, link_model_files, root_tree, run_git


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
