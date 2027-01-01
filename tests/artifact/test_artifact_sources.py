"""The source readers of artifact imports and the files they open (RFC #980, RFC #995)."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import sys
import threading
import time
import types
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import parse_qs, urlsplit

import boto3
import pytest
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.files import DirectoryFiles, directory_checksum
from reef.artifact.sources import (
    REFERENCE_FILE,
    ArtifactSourceReader,
    ArtifactSources,
    DownloadedSnapshot,
    HuggingFaceReader,
    HuggingFaceRevision,
    HuggingFaceRevisionFiles,
    S3Reader,
    SourceFiles,
    model_directory,
    read_reference,
)
from tests.support.hugging_face_hub import COMMIT, MemoryHub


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
@settings(max_examples=16, deadline=None)
@given(st.lists(st.text("xyz123", min_size=1, max_size=6), min_size=1, max_size=4), st.binary(max_size=4096))
@example(["adapter"], b"w")
def test_the_checksum_covers_the_files_and_their_paths_only(parents, weights) -> None:
    with TemporaryDirectory() as root:
        path = "/".join([*parents, "weights.bin"])
        # a/b precedes a-b under component ordering but follows it under string ordering.
        files = {path: weights, "config.json": b"{}", "a-b": b"1", "a/b": b"2"}
        source = write_tree(Path(root) / "source", files)
        listed = [(key, hashlib.sha256(files[key]).hexdigest()) for key in sorted(files, key=Path)]
        expected = f"sha256:{hashlib.sha256(json.dumps(listed).encode()).hexdigest()}"
        assert directory_checksum(source) == expected
        duplicate = write_tree(Path(root) / "copy", dict(reversed(files.items())))
        assert directory_checksum(duplicate) == expected
        (duplicate / "config.json").write_bytes(b"{ }")
        assert directory_checksum(duplicate) != expected
        (duplicate / "config.json").write_bytes(b"{}")
        (duplicate / path).rename(duplicate / "weights.bin")
        assert directory_checksum(duplicate) != expected


@pytest.mark.integration
def test_a_file_uri_import_survives_source_edits_and_keeps_ordinary_permissions(tmp_path: Path) -> None:
    modes = {"config.json": 0o4600, "sub/weights.bin": 0o2640, "run.sh": 0o6755}
    originals = {"config.json": b"{}", "sub/weights.bin": b"w", "run.sh": b"#!/bin/sh\n"}
    source = write_tree(tmp_path / "my source #1", originals)
    for name, mode in modes.items():
        (source / name).chmod(mode)
    assert "%20" in source.as_uri()
    sources = ArtifactSources.from_setting(())
    files = sources.open(source.as_uri())
    assert (files.version, files.reference, files.paths()) == ("", None, tuple(sorted(originals)))
    checksum = files.checksum()
    target = copied(files, tmp_path / "target")
    for name in originals:
        (source / name).write_bytes(b"changed")
    # A second import must keep the ordinary bits even after the original files have changed.
    second = copied(sources.open(target.as_uri()), tmp_path / "second")
    for directory in (target, second):
        assert directory_checksum(directory) == checksum
        assert {key: (directory / key).read_bytes() for key in tree(directory)} == originals
        for key, mode in modes.items():
            assert stat.S_IMODE((directory / key).stat().st_mode) == mode & 0o777


@pytest.mark.integration
@settings(max_examples=16, deadline=None)
@given(st.text("abc123 %?#β", min_size=1, max_size=20))
@example("weights")
@example("missing")
@example("model %20?#β")
def test_a_file_uri_requires_an_absolute_directory(name) -> None:
    with TemporaryDirectory() as root:
        sources = ArtifactSources.from_setting(())
        path = Path(root) / name
        uri = path.as_uri()
        with pytest.raises(ValueError, match="absolute directory"):
            sources.open("file://relative/path")
        with pytest.raises(ValueError, match="absolute directory"):
            sources.open(uri)
        path.write_bytes(b"weights")
        with pytest.raises(ValueError, match="absolute directory"):
            sources.open(uri)
        path.unlink()
        write_tree(path, {"weights": name.encode()})
        assert sources.open(uri).read_bytes("weights") == name.encode()


@pytest.mark.integration
def test_a_uri_goes_to_the_reader_of_its_scheme(tmp_path: Path) -> None:
    sources = ArtifactSources.from_setting([f"{__name__}:MemoryReader"])
    # A configured reader replaces the built-in reader of a scheme it reads.
    assert sorted(type(reader).__name__ for reader in sources.readers) == [
        "FileReader",
        "HuggingFaceReader",
        "MemoryReader",
    ]
    for name in ("model", "model 2", "weights-β"):
        folder = write_tree(tmp_path / name, {"uri.txt": name.encode()})
        for uri, expected, version in (
            (folder.as_uri(), name.encode(), ""),
            (f"s3://bucket/{name}", f"s3://bucket/{name}".encode(), "v1"),
        ):
            files = sources.open(uri)
            assert (files.version, files.read_bytes("uri.txt")) == (version, expected)
    for uri in ("/no/scheme", "ftp://host/model"):
        with pytest.raises(ValueError, match="no URI of a known scheme"):
            sources.open(uri)
    with pytest.raises(ValueError, match="two artifact source readers read one scheme"):
        ArtifactSources((MemoryReader(), S3Reader()))


class FakeS3Client:
    """An S3 client over ``objects``, keys to bytes; ``fail`` makes every call raise ``ClientError``."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.fail = False
        self.downloads: list[str] = []

    def refuse(self, operation: str) -> None:
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "access denied"}}, operation)

    def get_paginator(self, name: str) -> Any:
        client = self

        class Paginator:
            def paginate(self, **query: str) -> list[dict[str, Any]]:
                if client.fail:
                    client.refuse("ListObjectsV2")
                keys = sorted(key for key in client.objects if key.startswith(query["Prefix"]))
                contents = [{"Key": key, "ETag": f'"{key}-etag"', "Size": len(client.objects[key])} for key in keys]
                return [{"Contents": contents}]

        return Paginator()

    def get_object(self, **request: str) -> dict[str, Any]:
        # boto3 names the request's fields Bucket and Key.
        self.downloads.append(request["Key"])
        return {"Body": io.BytesIO(self.objects[request["Key"]])}

    def download_file(self, bucket: str, key: str, filename: str, **options: TransferConfig) -> None:
        if self.fail:
            self.refuse("GetObject")
        self.downloads.append(key)
        Path(filename).write_bytes(self.objects[key])


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeS3Client, list[str | None]]:
    client = FakeS3Client({})
    endpoints: list[str | None] = []

    class FakeSession:
        def client(self, service: str, endpoint_url: str | None, config: Config) -> FakeS3Client:
            endpoints.append(endpoint_url)
            return client

    monkeypatch.setattr(boto3, "Session", FakeSession)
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
def test_a_failed_s3_download_stops_the_others_before_it_raises(tmp_path: Path, s3, monkeypatch) -> None:
    client, _ = s3
    client.objects = {f"set/{number:03d}": b"x" for number in range(1000)}
    download_file = client.download_file
    running: set[str] = set()
    another_runs, failed = threading.Event(), threading.Event()

    def download(bucket: str, key: str, filename: str, **options: TransferConfig) -> None:
        if key == "set/000":
            assert another_runs.wait(10), "one download runs at a time"
            failed.set()
            client.refuse("GetObject")
        running.add(key)
        another_runs.set()
        assert failed.wait(10)
        # The import sees the failure during this time, and must still wait for this file.
        time.sleep(0.05)
        download_file(bucket, key, filename, **options)
        running.remove(key)

    monkeypatch.setattr(client, "download_file", download)
    files = S3Reader.from_config({}).open("s3://bucket/set")
    with pytest.raises(ArtifactSourceError, match=r"failed to read set/000 of s3://bucket/set: .*access denied"):
        copied(files, tmp_path / "copy")
    assert running == set()
    assert 1 <= len(client.downloads) < 999


@pytest.mark.unit
def test_no_s3_download_starts_after_one_failed(tmp_path: Path, s3, monkeypatch) -> None:
    client, _ = s3
    client.objects = {f"set/{number:03d}": b"x" for number in range(100)}
    download_file = client.download_file
    started: list[str] = []

    def download(bucket: str, key: str, filename: str, **options: TransferConfig) -> None:
        started.append(key)
        if key == "set/000":
            client.refuse("GetObject")
        download_file(bucket, key, filename, **options)

    def slow_wait(downloads: list[Future[None]], return_when: str) -> None:
        wait(downloads, return_when=return_when)
        # The free thread can take queued downloads until the pool cancels them.
        time.sleep(0.2)

    monkeypatch.setattr(client, "download_file", download)
    monkeypatch.setattr("reef.artifact.sources.S3_DOWNLOAD_THREADS", 1)
    monkeypatch.setattr("reef.artifact.sources.wait", slow_wait)
    with pytest.raises(ArtifactSourceError, match="failed to read set/000"):
        copied(S3Reader.from_config({}).open("s3://bucket/set"), tmp_path / "copy")
    assert started == ["set/000"]


@pytest.mark.unit
def test_an_interrupt_stops_the_s3_downloads(tmp_path: Path, s3, monkeypatch) -> None:
    client, _ = s3
    client.objects = {f"set/{number:03d}": b"x" for number in range(1000)}
    download_file = client.download_file

    def download(bucket: str, key: str, filename: str, **options: TransferConfig) -> None:
        time.sleep(0.01)
        download_file(bucket, key, filename, **options)

    def interrupted_wait(downloads: object, return_when: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(client, "download_file", download)
    monkeypatch.setattr("reef.artifact.sources.wait", interrupted_wait)
    with pytest.raises(KeyboardInterrupt):
        copied(S3Reader.from_config({}).open("s3://bucket/set"), tmp_path / "copy")
    assert len(client.downloads) < 1000


class S3Server(ThreadingHTTPServer):
    """An HTTP server that answers boto3 as S3 does for ``objects``, keys to bytes, in every bucket. It ends the
    data of a key in ``cut`` early, each time, and answers with another part of a key in ``shifted`` than asked."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), S3Handler)
        self.objects: dict[str, bytes] = {}
        self.cut: set[str] = set()
        self.shifted: set[str] = set()


class S3Handler(BaseHTTPRequestHandler):
    server: S3Server
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        request = urlsplit(self.path)
        query = parse_qs(request.query)
        if "list-type" in query:
            contents = "".join(
                f"<Contents><Key>{key}</Key><Size>{len(data)}</Size><ETag>&quot;{len(data)}&quot;</ETag></Contents>"
                for key, data in sorted(self.server.objects.items())
                if key.startswith(query["prefix"][0])
            )
            self.answer(200, f"<ListBucketResult>{contents}</ListBucketResult>".encode())
            return
        key = request.path.split("/", 2)[2]
        data = self.server.objects[key]
        if "Range" in self.headers:
            start, last = self.headers["Range"].removeprefix("bytes=").split("-")
            first = int(start) + (key in self.server.shifted)
            part = data[first : int(last or len(data)) + 1]
            self.answer(206, part, {"Content-Range": f"bytes {first}-{first + len(part) - 1}/{len(data)}"})
        else:
            self.answer(200, data, cut=key in self.server.cut)

    def answer(self, status: int, data: bytes, headers: Mapping[str, str] | None = None, cut: bool = False) -> None:
        self.send_response(status)
        for name, value in {"Content-Length": str(len(data)), "ETag": f'"{len(data)}"', **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data[:-1] if cut else data)
            self.close_connection = cut


@pytest.fixture
def s3_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[S3Server]:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION"):
        monkeypatch.setenv(name, "test")
    with S3Server() as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        yield server
        server.shutdown()
        thread.join()


@pytest.mark.unit
def test_boto3_copies_small_and_large_objects(tmp_path: Path, s3_server: S3Server) -> None:
    # boto3 downloads an object from 8 MiB on in parts.
    small = {f"task-{number}/task.toml": str(number).encode() for number in range(40)}
    contents = {**small, "empty": b"", "weights.bin": bytes(range(256)) * (36 << 10)}
    s3_server.objects = {f"set/{path}": data for path, data in contents.items()}
    reader = S3Reader(f"http://127.0.0.1:{s3_server.server_port}")
    copy = copied(reader.open("s3://bucket/set"), tmp_path / "copy")
    assert {path: (copy / path).read_bytes() for path in tree(copy)} == contents

    # The errors of boto3 for another part and for data that ends early are no BotoCoreError and no ClientError.
    s3_server.shifted = {"set/weights.bin"}
    with pytest.raises(ArtifactSourceError, match=r"failed to read set/weights\.bin of s3://bucket/set"):
        copied(reader.open("s3://bucket/set"), tmp_path / "shifted")
    s3_server.cut = {"set/task-7/task.toml"}
    s3_server.objects["set/task-7/task.toml"] = b"cut"
    with pytest.raises(ArtifactSourceError, match=r"failed to read set/task-7/task\.toml of s3://bucket/set"):
        copied(reader.open("s3://bucket/set"), tmp_path / "failed")


@pytest.mark.unit
def test_s3_prefix_files_sha256_streams_in_chunks_without_unbounded_read(s3, monkeypatch) -> None:
    """Release a partially read body on failure and hash the whole object afresh on retry."""
    client, _ = s3
    payload = b"0123456789abcdef" * 100
    client.objects = {"models/a/weights.safetensors": payload}
    bodies = []

    class ChunkedBody(io.BytesIO):
        def read(self, size=-1):
            assert size == 1 << 20
            if len(bodies) == 1 and self.tell() > 0:
                client.refuse("GetObject")
            return super().read(min(size, 128))

    def streaming_get_object(**request):
        assert request == {"Bucket": "bucket", "Key": "models/a/weights.safetensors"}
        bodies.append(ChunkedBody(payload))
        return {"Body": bodies[-1]}

    monkeypatch.setattr(client, "get_object", streaming_get_object)
    files = S3Reader.from_config({}).open("s3://bucket/models/a")
    with pytest.raises(ArtifactSourceError, match="access denied"):
        files.sha256("weights.safetensors")
    assert len(bodies) == 1 and bodies[0].closed
    assert files.sha256("weights.safetensors") == hashlib.sha256(payload).hexdigest()
    assert len(bodies) == 2 and bodies[1].closed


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


@st.composite
def equivalent_paths(draw):
    """Two distinct spellings of a filename or directory at an arbitrary depth."""
    part = st.text("abcxyz123", min_size=1, max_size=8)
    parents = draw(st.lists(part, max_size=4))
    stem = draw(part)
    # Include folds spanning multiple code points and accents that also change case.
    left, right = draw(st.sampled_from([("A", "a"), ("ß", "ss"), ("é", "e\u0301"), ("É", "e\u0301")]))
    base = "/".join([*parents, stem])
    return base + left, base + right


@pytest.mark.unit
def test_an_s3_uri_refuses_keys_that_one_filesystem_stores_as_one_file(s3) -> None:
    client, _ = s3
    reader = S3Reader.from_config({})

    @settings(max_examples=24, deadline=None)
    @given(equivalent_paths())
    @example(("Weights", "weights"))
    @example(("sub/W.bin", "SUB/w.bin"))
    @example(("café.json", "cafe\u0301.json"))
    @example(("CAFÉ.json", "cafe\u0301.json"))
    def check(pair):
        first, second = pair
        left, right = f"models/a/{first}", f"models/a/{second}"
        # Each raw key is usable alone. The ambiguous listing must fail before a download.
        for key, path in ((left, first), (right, second)):
            client.objects = {key: b"weights"}
            assert reader.open("s3://bucket/models/a").paths() == (path,)
        client.objects = {"models/a/config.json": b"{}", left: b"one", right: b"two"}
        with pytest.raises(ValueError, match="multiple objects for file") as refused:
            reader.open("s3://bucket/models/a")
        assert left in str(refused.value) and right in str(refused.value)
        assert client.downloads == []

    check()


@pytest.mark.unit
def test_an_s3_uri_refuses_folder_names_that_one_filesystem_stores_as_one(s3) -> None:
    client, _ = s3
    reader = S3Reader.from_config({})

    @settings(max_examples=24, deadline=None)
    @given(equivalent_paths(), st.booleans())
    @example(("A", "a"), False)
    @example(("Sub", "sub"), True)
    @example(("café", "cafe\u0301"), False)
    def check(pair, file_first):
        client.downloads.clear()
        first, second = pair
        left = f"models/a/{first}" + ("" if file_first else "/x")
        suffix = "/w.bin" if file_first else "/y"
        right = f"models/a/{second}{suffix}"
        client.objects = {left: b"one", right: b"two"}
        with pytest.raises(ValueError, match="differ only by letter case or Unicode normalization") as refused:
            reader.open("s3://bucket/models/a")
        assert " and ".join(f"models/a/{name}" for name in sorted(pair)) in str(refused.value)
        assert client.downloads == []
        # Changing just the conflicting component restores two distinct, readable files.
        fixed = f"models/a/{second}-other{suffix}"
        client.objects = {left: b"one", fixed: b"two"}
        files = reader.open("s3://bucket/models/a")
        assert {f"models/a/{key}": files.read_bytes(key) for key in files.paths()} == client.objects

    check()


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(st.text("abcde123", min_size=1, max_size=12), st.binary(min_size=20, max_size=20).map(bytes.hex))
@example("org", COMMIT)
@example("model-owner", "0" * 40)
@example("model-owner", "f" * 40)
def test_a_hugging_face_revision_is_a_repo_and_a_full_commit(owner, commit) -> None:
    repo = f"{owner}/model"
    reference = HuggingFaceRevision(repo, commit)
    assert reference.uri == f"hf://{repo}@{commit}"
    assert HuggingFaceRevision.parse(reference.uri) == HuggingFaceRevision.from_dict(reference.to_dict()) == reference
    for invalid in ("model", f"{repo}/x", "/model", f"{owner}/"):
        with pytest.raises(ValueError):
            HuggingFaceRevision(invalid, commit)
    for bad in ("main", COMMIT.upper(), commit[:-1], commit + "0", "G" + commit[1:]):
        with pytest.raises(ValueError):
            HuggingFaceRevision(repo, bad)
        with pytest.raises(ValueError):
            HuggingFaceRevision.parse(f"hf://{repo}@{bad}")
    for value in ({"uri": f"s3://{repo}", "version": commit}, {"uri": f"hf://{repo}"}, []):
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


# Fixes: a4518b4ce
@pytest.mark.unit
def test_streamed_s3_digest_is_independent_of_read_boundaries(s3):
    """A short chunk is data and the empty chunk ends the object. Always release its stream."""
    client, _ = s3

    @settings(max_examples=30, deadline=None)
    @given(st.binary(max_size=4096), st.integers(1, 257))
    @example(b"", 1)
    @example(b"abcdef" * 80, 7)
    def check(payload, chunk):
        client.objects = {"models/a/file": payload}
        sizes = []

        class ShortReads(io.BytesIO):
            def read(self, size=-1):
                assert 0 < size <= 1 << 20
                sizes.append(size)
                return super().read(min(size, chunk))

        body = ShortReads(payload)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(client, "get_object", lambda **kwargs: {"Body": body})
            files = S3Reader.from_config({}).open("s3://bucket/models/a")
            assert files.sha256("file") == hashlib.sha256(payload).hexdigest()
        assert len(sizes) == (len(payload) + chunk - 1) // chunk + 1
        assert body.closed

    check()


# Fixes: d671b6218, a7f08cbb4
@pytest.mark.unit
def test_distinct_s3_keys_need_distinct_files_and_folders(s3):
    client, _ = s3

    @given(st.text("abcdefghijk", min_size=1, max_size=12), st.booleans(), st.booleans())
    @example("file", False, False)
    @example("folder", True, True)
    def check(name, folder, normalize):
        left, right = (name + "é", name + "e\u0301") if normalize else (name, name.upper())
        first, second = (left + "/one", right + "/two") if folder else (left, right)
        client.objects = {f"models/a/{first}": b"first", f"models/a/{second}": b"second"}
        expected = "differ only by letter case or Unicode normalization" if folder else "multiple objects for file"
        with pytest.raises(ValueError, match=expected):
            S3Reader.from_config({}).open("s3://bucket/models/a")
        assert client.downloads == []

    check()


@pytest.mark.unit
@pytest.mark.parametrize("method", ["model_info", "hf_hub_download"])
def test_transport_errors_without_a_hub_response_are_retryable(tmp_path, monkeypatch, method):
    from huggingface_hub.errors import HTTPError

    def fail(*args, **kwargs):
        raise HTTPError("lost connection")

    hub = MemoryHub(tmp_path / "cache", "org/model", {"config.json": b"{}"})
    monkeypatch.setattr(hub, method, fail)
    with pytest.raises(ArtifactSourceError) as failure:
        HuggingFaceRevisionFiles("org/model", COMMIT, hub).read_bytes("config.json")
    assert failure.value.retryable
