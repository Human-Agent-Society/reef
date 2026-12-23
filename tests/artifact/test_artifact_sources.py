"""The source readers of artifact imports and the files they open (RFC #980, RFC #995)."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import sys
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from tests.support.hugging_face_hub import COMMIT, MemoryHub

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.files import DirectoryFiles, directory_checksum
from reef.artifact.sources import (
    REFERENCE_FILE,
    ArtifactSourceReader,
    ArtifactSources,
    DownloadedSnapshot,
    FileReader,
    HuggingFaceReader,
    HuggingFaceRevision,
    HuggingFaceRevisionFiles,
    S3Reader,
    SourceFiles,
    model_directory,
    read_reference,
)


class MemoryFiles(SourceFiles):
    """One file, ``uri.txt``, that holds the URI it was opened for."""

    def __init__(self, uri: str) -> None:
        self.files = {"uri.txt": uri.encode()}

    @property
    def version(self) -> str:
        return "v1"

    def paths(self) -> tuple[str, ...]:
        return tuple(self.files)

    def sha256(self, path: str) -> str:
        return hashlib.sha256(self.read_bytes(path)).hexdigest()

    def read_bytes(self, path: str) -> bytes:
        return self.files[path]

    def copy_into(self, directory: Path) -> None:
        for path, data in self.files.items():
            (directory / path).write_bytes(data)


class MemoryReader(ArtifactSourceReader):
    """Opens ``mem://`` and ``s3://`` URIs as ``MemoryFiles``."""

    @property
    def schemes(self) -> tuple[str, ...]:
        return ("mem", "s3")

    def open(self, uri: str) -> SourceFiles:
        return MemoryFiles(uri)


def write_tree(directory: Path, files: Mapping[str, bytes]) -> Path:
    for relative, content in files.items():
        (directory / relative).parent.mkdir(parents=True, exist_ok=True)
        (directory / relative).write_bytes(content)
    return directory


def copied(files: SourceFiles, directory: Path) -> Path:
    directory.mkdir()
    files.copy_into(directory)
    return directory


def tree(directory: Path) -> list[str]:
    return sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())


@pytest.mark.unit
def test_the_checksum_covers_the_files_and_their_paths_only(tmp_path: Path) -> None:
    files = {"config.json": b"{}", "adapter/weights.bin": b"w"}
    first = directory_checksum(write_tree(tmp_path / "a", files))
    assert first.startswith("sha256:")
    assert directory_checksum(write_tree(tmp_path / "b", files)) == first
    assert directory_checksum(write_tree(tmp_path / "c", {**files, "config.json": b"{ }"})) != first
    assert directory_checksum(write_tree(tmp_path / "d", {"config.json": b"{}", "weights.bin": b"w"})) != first
    # Paths sort by their components, as pathlib sorts them, so an existing artifact keeps its content ID.
    root = write_tree(tmp_path / "e", {"a-b": b"1", "a/b": b"2"})
    listed = [
        (path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    assert directory_checksum(root) == f"sha256:{hashlib.sha256(json.dumps(listed).encode()).hexdigest()}"


@pytest.mark.unit
def test_a_file_uri_opens_an_absolute_directory_without_a_version(tmp_path: Path) -> None:
    source = write_tree(tmp_path / "source", {"config.json": b"{}", "sub/weights.bin": b"w"})
    files = ArtifactSources.from_setting(()).open(source.as_uri())
    assert (files.version, files.reference, files.paths()) == ("", None, ("config.json", "sub/weights.bin"))
    assert directory_checksum(copied(files, tmp_path / "target")) == files.checksum()
    for uri in ("file://relative/path", (tmp_path / "missing").as_uri()):
        with pytest.raises(ValueError, match="absolute directory"):
            FileReader().open(uri)


@pytest.mark.unit
def test_a_file_uri_copies_so_a_later_edit_of_the_source_changes_nothing(tmp_path: Path) -> None:
    source = write_tree(tmp_path / "my source", {"harness.txt": b"harness v1\n"})
    assert "%20" in source.as_uri()
    target = copied(FileReader().open(source.as_uri()), tmp_path / "target")
    with (source / "harness.txt").open("r+b") as file:
        file.write(b"changed v2\n")
    assert (target / "harness.txt").read_bytes() == b"harness v1\n"


@pytest.mark.unit
def test_a_file_uri_copy_keeps_the_mode_but_drops_setuid_and_setgid(tmp_path: Path) -> None:
    source = write_tree(tmp_path / "source", {"run.sh": b"#!/bin/sh\n"})
    (source / "run.sh").chmod(0o755 | stat.S_ISUID | stat.S_ISGID)
    target = copied(FileReader().open(source.as_uri()), tmp_path / "target")
    assert stat.S_IMODE((target / "run.sh").stat().st_mode) == 0o755


@pytest.mark.unit
def test_a_uri_goes_to_the_reader_of_its_scheme() -> None:
    sources = ArtifactSources.from_setting([f"{__name__}:MemoryReader"])
    # A configured reader replaces the built-in reader of a scheme it reads.
    assert sorted(type(reader).__name__ for reader in sources.readers) == [
        "FileReader",
        "HuggingFaceReader",
        "MemoryReader",
    ]
    files = sources.open("s3://bucket/model")
    assert (files.version, files.read_bytes("uri.txt")) == ("v1", b"s3://bucket/model")
    for uri in ("/no/scheme", "ftp://host/model"):
        with pytest.raises(ValueError, match="no URI of a known scheme"):
            sources.open(uri)
    with pytest.raises(ValueError, match="two artifact source readers read one scheme"):
        ArtifactSources((MemoryReader(), S3Reader()))


class FakeS3Client:
    """An S3 client over ``objects``, keys to bytes; ``fail`` makes every call raise ``ClientError``."""

    def __init__(self, objects: dict[str, bytes], error: type[Exception]) -> None:
        self.objects = objects
        self.error = error
        self.fail = False
        self.downloads: list[str] = []

    def get_paginator(self, name: str) -> Any:
        client = self

        class Paginator:
            def paginate(self, **query: str) -> list[dict[str, Any]]:
                if client.fail:
                    raise client.error("access denied")
                keys = sorted(key for key in client.objects if key.startswith(query["Prefix"]))
                contents = [{"Key": key, "ETag": f'"{key}-etag"', "Size": len(client.objects[key])} for key in keys]
                return [{"Contents": contents}]

        return Paginator()

    def get_object(self, **request: str) -> dict[str, Any]:
        # boto3 names the request's fields Bucket and Key.
        if self.fail:
            raise self.error("access denied")
        self.downloads.append(request["Key"])
        return {"Body": io.BytesIO(self.objects[request["Key"]])}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        if self.fail:
            raise self.error("access denied")
        self.downloads.append(key)
        Path(filename).write_bytes(self.objects[key])


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeS3Client, list[str | None]]:
    class ClientError(Exception):
        pass

    client = FakeS3Client({}, ClientError)
    endpoints: list[str | None] = []
    boto3 = types.SimpleNamespace(client=lambda service, endpoint_url: endpoints.append(endpoint_url) or client)
    exceptions = types.SimpleNamespace(BotoCoreError=OSError, ClientError=ClientError)
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", types.SimpleNamespace(exceptions=exceptions))
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions)
    return client, endpoints


@pytest.mark.unit
def test_an_s3_uri_opens_every_object_under_its_prefix(tmp_path: Path, s3) -> None:
    client, endpoints = s3
    client.objects = {"models/a/config.json": b"{}", "models/a/sub/w.bin": b"w", "models/ab/other": b"x"}
    reader = S3Reader.from_config({"endpoint_url": "https://s3.example"})

    files = reader.open("s3://bucket/models/a")
    # Opening lists the prefix and downloads nothing; a check reads only the objects it needs.
    assert files.paths() == ("config.json", "sub/w.bin") and client.downloads == []
    assert files.read_bytes("config.json") == b"{}" and client.downloads == ["models/a/config.json"]
    assert tree(copied(files, tmp_path / "copy")) == ["config.json", "sub/w.bin"]
    assert endpoints == ["https://s3.example"]
    # The same objects give the same version.
    assert reader.open("s3://bucket/models/a/").version == files.version

    with pytest.raises(ValueError, match="holds no object"):
        reader.open("s3://bucket/empty")
    with pytest.raises(ValueError, match="names no bucket"):
        reader.open("s3:///models")
    client.fail = True
    with pytest.raises(ArtifactSourceError, match="access denied"):
        reader.open("s3://bucket/models/a")
    with pytest.raises(ArtifactSourceError, match="access denied"):
        copied(files, tmp_path / "failed")


@pytest.mark.unit
def test_an_s3_uri_skips_folder_markers(tmp_path: Path, s3) -> None:
    client, _ = s3
    # The S3 console's "Create folder" writes an empty object whose key ends in "/".
    client.objects = {
        "models/a/": b"",
        "models/a/config.json": b"{}",
        "models/a/sub/": b"",
        "models/a/sub/w.bin": b"w",
    }
    reader = S3Reader.from_config({})
    assert tree(copied(reader.open("s3://bucket/models/a"), tmp_path / "target")) == ["config.json", "sub/w.bin"]
    # A key that ends in "/" and holds data, or a key that is a file and a folder, names no tree of files.
    for extra, message in (
        ({"models/b/": b"data"}, "a key that names a folder"),
        ({"models/b/w": b"w", "models/b/w/z": b"z"}, "both a file and a folder"),
    ):
        client.objects = {"models/b/config.json": b"{}", **extra}
        with pytest.raises(ValueError, match=message):
            reader.open("s3://bucket/models/b")


@pytest.mark.unit
def test_an_s3_uri_refuses_two_keys_for_the_same_file(tmp_path: Path, s3) -> None:
    client, _ = s3
    client.objects = {
        "models/a/./weights": b"weights",
        "models/a/config.json": b"{}",
        "models/a/sub/w.bin": b"shard",
    }
    reader = S3Reader.from_config({})
    files = reader.open("s3://bucket/models/a")
    target = copied(files, tmp_path / "copy")
    assert tree(target) == ["config.json", "sub/w.bin", "weights"]
    assert files.read_bytes("weights") == (target / "weights").read_bytes() == b"weights"
    assert files.version == reader.open("s3://bucket/models/a/").version

    client.objects["models/a/weights"] = b"other"
    client.downloads.clear()
    with pytest.raises(ValueError, match="multiple objects for file weights"):
        reader.open("s3://bucket/models/a")
    assert client.downloads == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Weights", "weights"),
        ("sub/W.bin", "SUB/w.bin"),
        ("café.json", "café.json"),
        ("CAFÉ.json", "café.json"),
    ],
    ids=["case", "folder-case", "nfc-nfd", "case-and-normalization"],
)
def test_an_s3_uri_refuses_keys_that_one_filesystem_stores_as_one_file(s3, first: str, second: str) -> None:
    # A case-insensitive or normalizing filesystem, such as macOS's, would copy both objects to one file.
    client, _ = s3
    client.objects = {"models/a/config.json": b"{}", f"models/a/{first}": b"one", f"models/a/{second}": b"two"}
    with pytest.raises(ValueError, match="multiple objects for file") as refused:
        S3Reader.from_config({}).open("s3://bucket/models/a")
    assert f"models/a/{first}" in str(refused.value) and f"models/a/{second}" in str(refused.value)
    assert client.downloads == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first", "second", "names"),
    [
        ("A/x", "a/y", "models/a/A and models/a/a"),
        ("Sub", "sub/w.bin", "models/a/Sub and models/a/sub"),
        ("caf\u00e9/x", "cafe\u0301/y", "models/a/cafe\u0301 and models/a/caf\u00e9"),
    ],
    ids=["folders", "file-and-folder", "nfc-nfd-folders"],
)
def test_an_s3_uri_refuses_folder_names_that_one_filesystem_stores_as_one(
    s3, first: str, second: str, names: str
) -> None:
    # On a case-insensitive filesystem, A/x and a/y would both land in A/, and Sub would block the folder sub/.
    client, _ = s3
    client.objects = {f"models/a/{first}": b"one", f"models/a/{second}": b"two"}
    with pytest.raises(ValueError, match="differ only by letter case or Unicode normalization") as refused:
        S3Reader.from_config({}).open("s3://bucket/models/a")
    assert names in str(refused.value)
    assert client.downloads == []


@pytest.mark.unit
def test_an_s3_uri_streams_sha256_without_unbounded_read(tmp_path: Path, s3) -> None:
    client, _ = s3
    payload = b"a" * 512 + b"b" * 700 + b"c" * 333
    client.objects = {"models/a/weights.safetensors": payload}

    class ChunkedBody:
        def __init__(self, chunks: list[bytes]) -> None:
            self.chunks = chunks
            self.chunk_sizes: list[int] = []
            self.closed = False

        def iter_chunks(self, chunk_size: int = 1024):
            self.chunk_sizes.append(chunk_size)
            yield from self.chunks

        def read(self, amt: int | None = None) -> bytes:
            raise AssertionError(f"unbounded read({amt!r}) must not be called when iter_chunks is available")

        def close(self) -> None:
            self.closed = True

    class BoundedReadBody:
        def __init__(self, chunks: list[bytes], *, fail_exc: Exception | None = None) -> None:
            self.chunks = list(chunks)
            self.read_sizes: list[int] = []
            self.fail_exc = fail_exc
            self.closed = False

        def read(self, amt: int | None = None) -> bytes:
            if amt is None:
                raise AssertionError("unbounded read() must not be called")
            self.read_sizes.append(amt)
            if self.fail_exc is not None and len(self.chunks) == 1:
                raise self.fail_exc
            return self.chunks.pop(0) if self.chunks else b""

        def close(self) -> None:
            self.closed = True

    files = S3Reader.from_config({}).open("s3://bucket/models/a")
    expected = hashlib.sha256(payload).hexdigest()

    # 1. Primary StreamingBody path via iter_chunks(1 MiB)
    chunked = ChunkedBody([payload[:512], payload[512:1212], payload[1212:]])
    client.get_object = lambda **request: {"Body": chunked}  # type: ignore[method-assign]
    assert files.sha256("weights.safetensors") == expected
    assert chunked.chunk_sizes == [1 << 20]
    assert chunked.closed

    # End-to-end ArtifactFiles.checksum() matches local DirectoryFiles via streaming sha256
    chunked_for_checksum = ChunkedBody([payload[:512], payload[512:1212], payload[1212:]])
    client.get_object = lambda **request: {"Body": chunked_for_checksum}  # type: ignore[method-assign]
    expected_dir = write_tree(tmp_path / "expected", {"weights.safetensors": payload})
    assert files.checksum() == directory_checksum(expected_dir)
    assert chunked_for_checksum.closed

    # 2. Fallback path via bounded read(1 MiB) when iter_chunks is absent
    bounded = BoundedReadBody([payload[:512], payload[512:1212], payload[1212:]])
    client.get_object = lambda **request: {"Body": bounded}  # type: ignore[method-assign]
    assert files.sha256("weights.safetensors") == expected
    assert bounded.read_sizes and all(size == (1 << 20) for size in bounded.read_sizes)
    assert bounded.closed

    # 3. Mid-stream client error wraps into ArtifactSourceError and still closes the body
    failing = BoundedReadBody([payload[:512], payload[512:]], fail_exc=client.error("stream reset"))
    client.get_object = lambda **request: {"Body": failing}  # type: ignore[method-assign]
    with pytest.raises(ArtifactSourceError, match="stream reset"):
        files.sha256("weights.safetensors")
    assert failing.closed

    # 4. Missing path still raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        files.sha256("missing.safetensors")


@pytest.mark.unit
def test_a_hugging_face_revision_is_a_repo_and_a_full_commit() -> None:
    revision = HuggingFaceRevision("org/model", COMMIT)
    assert revision.uri == f"hf://org/model@{COMMIT}"
    assert HuggingFaceRevision.from_dict(revision.to_dict()) == revision
    for repo, commit in (
        ("model", COMMIT),
        ("org/model/x", COMMIT),
        ("org/model", "main"),
        ("org/model", COMMIT.upper()),
    ):
        with pytest.raises(ValueError):
            HuggingFaceRevision(repo, commit)
    for value in ({"uri": "s3://org/model", "version": COMMIT}, {"uri": "hf://org/model"}, []):
        with pytest.raises(ValueError, match=REFERENCE_FILE):
            HuggingFaceRevision.from_dict(value)


@pytest.mark.unit
def test_revision_files_are_the_hub_listing_and_download_only_what_is_read(tmp_path: Path) -> None:
    files = {"config.json": b"{}", "model.safetensors": b"weights-bytes", "sub/tokenizer.json": b"tokenizer-bytes"}
    hub = MemoryHub(tmp_path / "cache", "org/model", files)
    remote = HuggingFaceRevisionFiles("org/model", COMMIT, hub)
    local = write_tree(tmp_path / "local", files)
    assert remote.paths() == DirectoryFiles(local).paths()
    # The same bytes get the content ID of a copy; only the file below the LFS size is downloaded, to hash it.
    assert remote.checksum() == directory_checksum(local)
    assert hub.downloads == ["config.json"]
    assert remote.read_bytes("sub/tokenizer.json") == b"tokenizer-bytes"
    with pytest.raises(FileNotFoundError):
        remote.read_bytes("missing.json")
    with pytest.raises(ValueError, match="names no revision"):
        HuggingFaceRevisionFiles("org/other", COMMIT, hub)


@pytest.mark.unit
def test_a_commit_is_kept_by_reference_and_a_branch_is_copied_at_its_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = MemoryHub(tmp_path / "cache", "org/model", {"config.json": b"{}", "model.safetensors": b"weights-bytes"})
    monkeypatch.setattr("reef.artifact.sources.HfApi", lambda: hub)
    snapshot = write_tree(tmp_path / "snapshots" / COMMIT, hub.files)
    monkeypatch.setattr(
        "reef.artifact.sources.download_huggingface_snapshot", lambda source: DownloadedSnapshot(snapshot, COMMIT)
    )
    reader = HuggingFaceReader()

    pinned = reader.open(f"hf://org/model@{COMMIT}")
    assert pinned.version == COMMIT and pinned.reference is not None
    stored = tmp_path / "stored"
    stored.mkdir()
    for path, data in pinned.reference.items():
        (stored / path).write_bytes(data)
    assert read_reference(stored) == HuggingFaceRevision("org/model", COMMIT)

    # A branch can move, so it is copied, at the commit it named when it was opened.
    branch = reader.open("hf://org/model@main")
    assert branch.version == COMMIT and branch.reference is None
    assert directory_checksum(copied(branch, tmp_path / "copy")) == pinned.checksum()


@pytest.mark.unit
def test_an_artifact_refers_to_a_revision_when_it_holds_the_reference(tmp_path: Path) -> None:
    stored = tmp_path / "stored"
    stored.mkdir()
    assert read_reference(stored) is None
    (stored / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision("org/model", COMMIT).to_dict()))
    # Files beside it, such as a checkpoint manifest or the repository's own files, describe the artifact.
    (stored / "tinker-checkpoint.json").write_text("{}")
    assert read_reference(stored) == HuggingFaceRevision("org/model", COMMIT)
    (stored / REFERENCE_FILE).write_text("not json")
    with pytest.raises(ValueError, match="no JSON object"):
        read_reference(stored)


def test_a_model_is_a_directory_of_this_host_or_a_hugging_face_repository(tmp_path, monkeypatch):
    local = tmp_path / "models" / "coder"
    local.mkdir(parents=True)
    assert model_directory(str(local)) == local.resolve()
    # A repository downloads into this host's cache, at the version that the model names.
    snapshot = tmp_path / "hub" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    calls: list[dict[str, str]] = []

    def snapshot_download(**request: str) -> str:
        calls.append(request)
        return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    assert model_directory("org/coder") == snapshot.resolve()
    assert model_directory("hf://org/coder@main") == snapshot.resolve()
    assert calls == [{"repo_id": "org/coder"}, {"repo_id": "org/coder", "revision": "main"}]
    # A path names no repository, even when it does not exist; neither does a name of another form.
    for model in (str(tmp_path / "missing"), "./coder", "~/coder", "coder", "org/team/coder"):
        with pytest.raises(ArtifactSourceError, match="is no directory on this host and no Hugging Face repository"):
            model_directory(model)
    assert len(calls) == 2
