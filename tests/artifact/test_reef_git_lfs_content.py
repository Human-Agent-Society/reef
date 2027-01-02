"""Files that the Git LFS backend stores, uploads and reads: names, modes, links and carried components."""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import stat
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from typing import Any

import pytest

from reef.artifact import git_lfs_objects
from reef.artifact.artifact import (
    Artifact,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactSourceError,
)
from reef.artifact.backend import RepositoryBackend, StoredFiles
from reef.artifact.composite import compose_snapshot, link_or_copy
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.git_lfs_tree import same_file
from reef.artifact.git_lfs_workspace import GitWorkspace
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.storage.staging import STAGING_DIRECTORY
from tests.support.git_lfs import GitLFSServer
from tests.support.polling import became_true
from tests.support.reef_git_lfs import copies_of, link_model_files, root_tree, run_git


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


@pytest.mark.parametrize("space", [" ", "\u0085", "\u00a0", "\u3000", " \u3000"])
def test_a_named_lfs_file_may_end_in_a_space(tmp_path: Path, git_lfs_server: GitLFSServer, space: str) -> None:
    writer, reader = (
        GitLFSRepositoryBackend("s", git_lfs_server.url, work_dir=base / "work", cache_dir=base / "cache")
        for base in (tmp_path / "writer", tmp_path / "reader")
    )
    name = f"sub/model{space}"
    files = {"sub/.gitattributes": "model* filter=lfs\n", name: "weights"}
    root = writer.register(root_tree(tmp_path / "root", files), metadata={})

    read = reader.materialize_component_files(root, None, (name,))

    assert read.local_path is not None and (read.local_path / name).read_text() == "weights"
    assert len(git_lfs_server.downloaded) == 1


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
    assert [path.name for path in (tmp_path / "reader-cache").rglob("*")] == [STAGING_DIRECTORY]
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
    run = GitClient.raw_output

    def recorded_run(client: GitClient, command: Sequence[str], **options: Any) -> str:
        commands.append(tuple(command))
        return run(client, command, **options)

    def recorded(name: str) -> list[tuple[str, ...]]:
        return [command for command in commands if command[1] == name]

    monkeypatch.setattr(GitClient, "raw_output", recorded_run)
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
