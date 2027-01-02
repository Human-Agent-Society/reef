"""The source readers of artifact imports and the files they open (RFC #980, RFC #995)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import stat
import sys
import threading
import time
import types
import zlib
from collections.abc import Iterator, Mapping
from concurrent.futures import wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import boto3
import pytest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, FlexibleChecksumError
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.files import DirectoryFiles, directory_checksum
from reef.artifact.sources import (
    REFERENCE_FILE,
    ArtifactSourceReader,
    ArtifactSources,
    Checkpoint,
    DirectorySource,
    DownloadedSnapshot,
    FileReader,
    HuggingFaceRevision,
    HuggingFaceRevisionFiles,
    S3PrefixFiles,
    S3Reader,
    SourceChangedError,
    SourceFiles,
    model_directory,
    read_reference,
)
from reef.execution.workers import WorkerStoppedError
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


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    st.lists(st.text("xyz123", min_size=1, max_size=6), min_size=1, max_size=4),
    st.lists(st.binary(max_size=4096), min_size=1, max_size=8),
)
@example(["adapter"], [b"w"])
def test_imported_tree_checksum_tracks_names_and_content_but_survives_source_edits(parents, blobs):
    with TemporaryDirectory() as root:
        path = "/".join([*parents, "weights.bin"])
        files = {
            path: blobs[0],
            "config.json": b"{}",
            "a-b": b"1",
            "a/b": b"2",
            **{f"sub folder/{i}.bin": data for i, data in enumerate(blobs)},
        }
        source = write_tree(Path(root) / "source dir", dict(reversed(files.items())))
        listed = [(key, hashlib.sha256(files[key]).hexdigest()) for key in sorted(files, key=Path)]
        expected = f"sha256:{hashlib.sha256(json.dumps(listed).encode()).hexdigest()}"
        reader = FileReader().open(source.as_uri())
        assert reader.checksum() == directory_checksum(source) == expected
        target = copied(reader, Path(root) / "copy")
        for key, content in files.items():
            (source / key).write_bytes(content + b"!")
        assert {k: (target / k).read_bytes() for k in tree(target)} == files
        assert directory_checksum(target) == expected != directory_checksum(source)
        (target / "config.json").write_bytes(b"{ }")
        assert directory_checksum(target) != expected
        (target / "config.json").write_bytes(b"{}")
        (target / path).rename(target / "weights.bin")
        assert directory_checksum(target) != expected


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
    with pytest.raises(ValueError, match="absolute directory"):
        sources.open("file://relative/path")
    for name in ("model", "model 2", "weights-β"):
        folder = write_tree(tmp_path / name, {"uri.txt": name.encode()})
        for uri, expected, version in (
            (folder.as_uri(), name.encode(), ""),
            (f"mem://{name}", f"mem://{name}".encode(), "v1"),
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

    def generate_presigned_url(self, *args: str, **options: Any) -> str:
        # No HTTP server has the objects, so an import reads them through this client.
        return "s3:object"

    def get_object(self, **request: str) -> dict[str, Any]:
        # boto3 names the request's fields Bucket and Key.
        if self.fail:
            self.refuse("GetObject")
        self.downloads.append(request["Key"])
        return {"Body": io.BytesIO(self.objects[request["Key"]])}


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


@pytest.mark.integration
def test_s3_prefix_copy_retries_after_remote_and_path_errors_without_touching_neighbors(tmp_path, s3):
    client, endpoints = s3
    client.objects = {"models/a/config.json": b"{}", "models/a/sub/w.bin": b"w", "models/ab/other": b"x"}
    reader = S3Reader.from_config({"endpoint_url": "https://s3.example"})
    uri = "s3://bucket/models/a"
    files = reader.open(uri)
    assert files.paths() == ("config.json", "sub/w.bin") and not client.downloads
    assert files.read_bytes("config.json") == b"{}" and client.downloads == ["models/a/config.json"]
    assert tree(copied(files, tmp_path / "copy")) == ["config.json", "sub/w.bin"]
    assert endpoints == ["https://s3.example"]
    client.objects.update({"models/a/": b"", "models/a/sub/": b""})
    assert reader.open(uri + "/").version == files.version
    for bad_uri, message in (("s3://bucket/empty", "holds no object"), ("s3:///models", "names no bucket")):
        with pytest.raises(ValueError, match=message):
            reader.open(bad_uri)
    client.fail = True
    with pytest.raises(ArtifactSourceError, match="access denied"):
        reader.open(uri)
    with pytest.raises(ArtifactSourceError, match="access denied"):
        copied(files, tmp_path / "failed")
    client.fail = False
    client.objects["models/a/./weights"] = b"weights"
    client.downloads.clear()
    for key, message in (
        ("models/a/bad/", "a key that names a folder"),
        ("models/a/config.json/x", "both a file and a folder"),
        ("models/a/weights", "multiple objects for file weights"),
    ):
        client.objects[key] = b"other"
        with pytest.raises(ValueError, match=message):
            reader.open(uri)
        del client.objects[key]
    assert not client.downloads
    repaired = reader.open(uri)
    assert repaired.version == reader.open(uri + "/").version != files.version
    target = copied(repaired, tmp_path / "recovered")
    assert tree(target) == ["config.json", "sub/w.bin", "weights"]
    assert repaired.read_bytes("weights") == (target / "weights").read_bytes() == b"weights"
    assert directory_checksum(target) == repaired.checksum()
    assert "models/ab/other" not in client.downloads


@pytest.mark.integration
@pytest.mark.parametrize("interrupt", [False, True])
def test_aborted_parallel_download_drains_active_writers_and_allows_a_complete_retry(
    tmp_path, s3, monkeypatch, interrupt
):
    client, _ = s3
    client.objects = {f"set/{i:03d}": b"x" for i in range(1000)}
    original = client.get_object
    running = set()
    entered, release = threading.Event(), threading.Event()

    def download(**request):
        key = request["Key"]
        if key == "set/000" and not interrupt:
            assert entered.wait(10)
            release.set()
            client.refuse("GetObject")
        running.add(key)
        entered.set()
        assert release.wait(10)
        time.sleep(0.01)
        running.remove(key)
        return original(**request)

    def interrupt_wait(*args, **kwargs):
        assert entered.wait(10)
        release.set()
        raise KeyboardInterrupt

    files = S3Reader.from_config({}).open("s3://bucket/set")
    with monkeypatch.context() as patch:
        patch.setattr(client, "get_object", download)
        if interrupt:
            patch.setattr("reef.artifact.sources.wait", interrupt_wait)
            with pytest.raises(KeyboardInterrupt):
                copied(files, tmp_path / "copy")
        else:
            with pytest.raises(
                ArtifactSourceError, match=r"failed to read set/000 of s3://bucket/set: .*access denied"
            ):
                copied(files, tmp_path / "copy")
    assert not running and 1 <= len(client.downloads) < 999
    client.downloads.clear()
    target = copied(files, tmp_path / "retry")
    assert sorted(client.downloads) == sorted(client.objects)
    assert tuple(tree(target)) == files.paths()


# Fixes: 53b336925
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(0, 12), st.integers(1, 12))
@example(0, 99)
def test_first_failure_stops_the_queue_even_when_the_consumer_waits_for_every_future(before, after):
    keys = [f"set/{i:03}" for i in range(before + after + 1)]
    client = FakeS3Client(dict.fromkeys(keys, b"x"))
    original = client.get_object
    started = []

    def download(**request):
        key = request["Key"]
        started.append(key)
        if key == keys[before]:
            client.refuse("GetObject")
        return original(**request)

    files = S3PrefixFiles("s3://bucket/set", client, (ClientError,))
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setattr(client, "get_object", download)
        patch.setattr("reef.artifact.sources.S3_DOWNLOAD_THREADS", 1)
        # Drain the executor before shutdown can cancel a queued transfer.
        patch.setattr("reef.artifact.sources.wait", lambda jobs, **kwargs: wait(jobs, timeout=10))
        with pytest.raises(ArtifactSourceError, match=f"failed to read {keys[before]}"):
            files.copy_into(Path(folder))
        assert started == keys[: before + 1]
        assert [f"set/{name}" for name in tree(Path(folder))] == keys[:before]


class S3Server(ThreadingHTTPServer):
    """An HTTP server that answers boto3 as S3 does for ``objects``, keys to bytes, in every bucket. It ends the
    data of a key in ``cut`` early, each time, and answers with another part of a key in ``shifted`` than asked. The
    bytes of a key in ``damaged`` differ from their checksum, which comes with each whole object that asks for it. While
    ``stall`` is set, an answer stops after its first half."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), S3Handler)
        self.objects: dict[str, bytes] = {}
        self.cut: set[str] = set()
        self.shifted: set[str] = set()
        self.damaged: set[str] = set()
        self.stall = threading.Event()
        self.resumed = threading.Event()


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
        data = self.server.objects.get(key)
        if data is None:
            self.answer(404, b"")
        elif self.headers.get("If-Match", f'"{len(data)}"') != f'"{len(data)}"':
            self.answer(412, b"")
        elif "Range" in self.headers:
            start, last = self.headers["Range"].removeprefix("bytes=").split("-")
            first = int(start) + (key in self.server.shifted)
            part = data[first : int(last or len(data)) + 1]
            named = {"Content-Range": f"bytes {first}-{first + len(part) - 1}/{len(data)}"}
            self.answer(206, part, named, cut=key in self.server.cut)
        else:
            asked = "x-amz-checksum-mode" in self.headers
            named = {"x-amz-checksum-crc32": base64.b64encode(zlib.crc32(data).to_bytes(4, "big")).decode()}
            sent = bytes(len(data)) if key in self.server.damaged else data
            self.answer(200, sent, named if asked else None, cut=key in self.server.cut)

    def answer(self, status: int, data: bytes, headers: Mapping[str, str] | None = None, cut: bool = False) -> None:
        self.send_response(status)
        for name, value in {"Content-Length": str(len(data)), "ETag": f'"{len(data)}"', **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            if self.server.stall.is_set():
                self.wfile.write(data[: len(data) // 2])
                self.server.resumed.wait(30)
                data = data[len(data) // 2 :]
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


@pytest.mark.integration
def test_multipart_and_single_part_retries_restore_the_original_tree(tmp_path: Path, s3_server: S3Server) -> None:
    # An object from 8 MiB on arrives in parts.
    small = {f"task-{number}/task.toml": str(number).encode() for number in range(40)}
    contents = {**small, "empty": b"", "weights.bin": bytes(range(256)) * (36 << 10)}
    s3_server.objects = {f"set/{path}": data for path, data in contents.items()}
    reader = S3Reader(f"http://127.0.0.1:{s3_server.server_port}")
    copy = copied(reader.open("s3://bucket/set"), tmp_path / "copy")
    assert {path: (copy / path).read_bytes() for path in tree(copy)} == contents

    s3_server.shifted = {"set/weights.bin"}
    with pytest.raises(ArtifactSourceError, match=r"failed to read set/weights\.bin of s3://bucket/set"):
        copied(reader.open("s3://bucket/set"), tmp_path / "shifted")
    s3_server.shifted.clear()
    s3_server.cut = {"set/task-7/task.toml"}
    s3_server.objects["set/task-7/task.toml"] = b"cut"
    with pytest.raises(ArtifactSourceError, match=r"failed to read set/task-7/task\.toml of s3://bucket/set"):
        copied(reader.open("s3://bucket/set"), tmp_path / "failed")

    s3_server.cut.clear()
    s3_server.objects["set/task-7/task.toml"] = contents["task-7/task.toml"]
    recovered = copied(reader.open("s3://bucket/set"), tmp_path / "recovered")
    assert directory_checksum(recovered) == directory_checksum(copy)


@pytest.mark.integration
@pytest.mark.parametrize("operation", ["copy_into", "stage_files"])
def test_an_import_that_has_to_stop_ends_within_a_large_s3_object(
    tmp_path: Path, s3_server: S3Server, operation: str
) -> None:
    # copy_into downloads an object of this size in ranges, and stage_files reads it in one stream.
    s3_server.objects = {"set/weights.bin": bytes(64 << 20)}
    files = S3Reader(f"http://127.0.0.1:{s3_server.server_port}").open("s3://bucket/set")
    files.checkpoint = Mock(check=Mock(side_effect=[None] * 3 + [WorkerStoppedError("the worker stops")] * 100))
    if operation == "copy_into":
        s3_server.stall.set()
    try:
        with pytest.raises(WorkerStoppedError):
            files.copy_into(tmp_path) if operation == "copy_into" else files.stage_files(tmp_path, ["weights.bin"])
    finally:
        s3_server.resumed.set()
    # A download in ranges makes the file with its full size, so count the blocks that were written.
    written = sum(path.stat().st_blocks * 512 for path in tmp_path.iterdir())
    assert written < 64 << 20


@pytest.mark.integration
def test_processes_download_many_small_s3_objects(
    tmp_path: Path, s3_server: S3Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = {f"task-{number}/task.toml": str(number).encode() * (number % 3) for number in range(64)}
    s3_server.objects = {f"set/{path}": data for path, data in contents.items()}
    monkeypatch.setattr(S3PrefixFiles, "read", Mock(side_effect=AssertionError("a thread reads an object")))
    copy = copied(S3Reader(f"http://127.0.0.1:{s3_server.server_port}").open("s3://bucket/set"), tmp_path / "copy")
    assert {path: (copy / path).read_bytes() for path in tree(copy)} == contents


@pytest.mark.integration
@pytest.mark.parametrize("count", [1, 64])
def test_a_damaged_small_s3_object_is_not_imported(tmp_path: Path, s3_server: S3Server, count: int) -> None:
    s3_server.objects = {f"set/{number}": b"bytes" for number in range(count)}
    s3_server.damaged = {"set/0"}
    files = S3Reader(f"http://127.0.0.1:{s3_server.server_port}").open("s3://bucket/set")
    with pytest.raises(ArtifactSourceError, match="checksum"):
        copied(files, tmp_path / "copy")


@pytest.mark.integration
@pytest.mark.parametrize("replacement", [None, bytes(9 << 20)])
def test_a_large_s3_object_that_changed_after_the_listing_is_not_imported(
    tmp_path: Path, s3_server: S3Server, replacement: bytes | None
) -> None:
    s3_server.objects = {"set/weights.bin": bytes(10 << 20)}
    files = S3Reader(f"http://127.0.0.1:{s3_server.server_port}").open("s3://bucket/set")
    files.paths()
    s3_server.objects = {} if replacement is None else {"set/weights.bin": replacement}
    with pytest.raises(SourceChangedError):
        files.copy_into(tmp_path)


# Fixes: a4518b4ce
@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(st.binary(max_size=4096), st.integers(1, 257))
@example(b"", 1)
@example(b"abcdef" * 80, 7)
@example(b"0123456789abcdef" * 100, 128)
def test_streaming_digest_restarts_from_zero_after_a_short_read_failure(payload, chunk):
    key = "models/a/weights.safetensors"
    bodies = []

    class ChunkedBody(io.BytesIO):
        def read(self, size=-1):
            assert size == 1 << 20
            # The first request and each request that it causes lose the data after one chunk.
            if refusing and (not payload or self.tell() > 0):
                client.refuse("GetObject")
            return super().read(min(size, chunk))

    class StreamingClient(FakeS3Client):
        def get_object(self, **request):
            # Each request names the listed version, and the bytes that are still missing.
            assert request.pop("IfMatch") == f'"{key}-etag"'
            start, last = request.pop("Range", f"bytes=0-{len(payload) - 1}").removeprefix("bytes=").split("-", 1)
            assert request == {"Bucket": "bucket", "Key": key} and last == str(len(payload) - 1)
            bodies.append(ChunkedBody(payload[int(start) :]))
            return {"Body": bodies[-1], "ContentRange": f"bytes {start}-{last}/{len(payload)}"}

    client = StreamingClient({key: payload})
    files = S3PrefixFiles("s3://bucket/models/a", client, (ClientError,))
    refusing = True
    assert files.sha256("weights.safetensors") == hashlib.sha256(payload).hexdigest()
    assert len(bodies) == max(1, (len(payload) + chunk - 1) // chunk)
    assert all(body.closed for body in bodies)
    refusing = False
    assert files.sha256("weights.safetensors") == hashlib.sha256(payload).hexdigest()
    assert bodies[-1].closed


@pytest.mark.parametrize("method", ["sha256", "read_bytes", "stage_files", "copy_into"])
def test_an_s3_object_with_damaged_bytes_is_refused(tmp_path: Path, method: str) -> None:
    class DamagedBody(io.BytesIO):
        """Ends as botocore's ``StreamingChecksumBody`` does when the checksum of S3 is another."""

        def read(self, size: int | None = -1) -> bytes:
            if not (data := super().read(size)):
                raise FlexibleChecksumError(error_msg="Expected checksum A did not match calculated checksum B")
            return data

    class DamagingClient(FakeS3Client):
        def get_object(self, **request: str) -> dict[str, Any]:
            return {"Body": DamagedBody(b"bytes")}

    files = S3PrefixFiles("s3://bucket/models", DamagingClient({"models/w": b"bytes"}), (BotoCoreError, ClientError))
    arguments = {"stage_files": (tmp_path, ["w"]), "copy_into": (tmp_path,)}.get(method, ("w",))
    with pytest.raises(ArtifactSourceError, match="checksum"):
        getattr(files, method)(*arguments)


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    versions=st.lists(st.binary(max_size=40), min_size=1, max_size=3),
    replaced=st.lists(st.booleans(), max_size=12),
    lengths=st.lists(st.integers(0, 9), max_size=12),
    part=st.integers(1, 20),
    method=st.sampled_from(["copy_into", "stage_files", "sha256", "read_bytes"]),
)
def test_an_import_reads_the_listed_version_of_an_s3_object_or_fails(versions, replaced, lengths, part, method):
    """Writers replace the object before any request, and each answer can lose its data after any byte."""
    replacements, kept = iter(replaced), iter(lengths)

    class Body(io.BytesIO):
        def read(self, size=-1):
            if self.tell() == 0 and (length := next(kept, None)) is not None:
                self.cut = True
                return super().read(length) or client.refuse("GetObject")
            if getattr(self, "cut", False):
                client.refuse("GetObject")
            return super().read(size)

    class ReplacedClient(FakeS3Client):
        version = 0

        def get_object(self, **request):
            if next(replacements, False) and self.version + 1 < len(versions):
                self.version += 1
            if request.get("IfMatch", f'"{self.version}"') != f'"{self.version}"':
                raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "GetObject")
            data = versions[self.version]
            start, _, last = request.get("Range", f"bytes=0-{len(data) - 1}").removeprefix("bytes=").partition("-")
            held = data[int(start) : int(last) + 1]
            return {"Body": Body(held), "ContentRange": f"bytes {start}-{last}/{len(data)}"}

    client = ReplacedClient({"set/file": versions[0]})
    files = S3PrefixFiles("s3://bucket/set", client, (ClientError,))
    files.etags["file"] = '"0"'
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setattr("reef.artifact.sources.S3_PART_BYTES", part)
        target = Path(folder)
        digest = hashlib.sha256(versions[0]).hexdigest()
        try:
            if method == "copy_into":
                files.copy_into(target)
                read = (target / "file").read_bytes()
            elif method == "stage_files":
                assert files.stage_files(target, ["file"]) == {"file": digest}
                read = (target / "file").read_bytes()
            elif method == "sha256":
                read = versions[0] if files.sha256("file") == digest else b"another version"
            else:
                read = files.read_bytes("file")
        except SourceChangedError:
            assert client.version > 0
        except ArtifactSourceError:
            # The data stopped before the first byte in each attempt.
            assert lengths.count(0) >= 5
        else:
            assert read == versions[0]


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


# Fixes: d671b6218, a7f08cbb4
@pytest.mark.property
@settings(max_examples=48, deadline=None)
@given(equivalent_paths(), st.sampled_from(["files", "directories", "mixed"]))
@example(("Weights", "weights"), "files")
@example(("sub/W.bin", "SUB/w.bin"), "files")
@example(("café.json", "cafe\u0301.json"), "files")
@example(("CAFÉ.json", "cafe\u0301.json"), "files")
@example(("A", "a"), "directories")
@example(("Sub", "sub"), "mixed")
@example(("café", "cafe\u0301"), "directories")
@example(("file", "FILE"), "files")
@example(("folderé", "foldere\u0301"), "directories")
def test_ambiguous_s3_paths_fail_before_io_and_repaired_names_materialize_independently(pair, kind):
    first, second = pair
    a = first + ("/x" if kind == "directories" else "")
    suffix = "" if kind == "files" else "/y"
    prefix = "models/a/"
    left, right = prefix + a, prefix + second + suffix
    client = FakeS3Client({})

    def listing():
        return S3PrefixFiles("s3://bucket/models/a", client, (ClientError,))

    for key in (left, right):
        client.objects = {key: b"data"}
        assert listing().paths() == (key.removeprefix(prefix),)
    client.objects = {left: b"one", right: b"two"}
    message = "multiple objects for file" if kind == "files" else "differ only by letter case or Unicode normalization"
    with pytest.raises(ValueError, match=message) as refused:
        listing()
    if kind == "files":
        assert left in str(refused.value) and right in str(refused.value)
    else:
        assert " and ".join(prefix + name for name in sorted(pair)) in str(refused.value)
    assert not client.downloads
    client.objects[prefix + "other/" + second + suffix] = client.objects.pop(right)
    files = listing()
    with TemporaryDirectory() as folder:
        target = copied(files, Path(folder) / "tree")
        assert {prefix + key: (target / key).read_bytes() for key in tree(target)} == client.objects
        assert {prefix + key: files.read_bytes(key) for key in files.paths()} == client.objects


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
    value: object
    for value in ({"uri": f"s3://{repo}", "version": commit}, {"uri": f"hf://{repo}"}, []):
        with pytest.raises(ValueError, match=REFERENCE_FILE):
            HuggingFaceRevision.from_dict(value)


@pytest.mark.integration
@pytest.mark.parametrize("method", ["model_info", "hf_hub_download"])
def test_recovered_hub_references_and_branch_copies_match_the_same_revision(tmp_path, monkeypatch, method):
    from huggingface_hub.errors import HTTPError

    files = {"config.json": b"{}", "model.safetensors": b"weights-bytes", "sub/tokenizer.json": b"tokenizer-bytes"}
    hub = MemoryHub(tmp_path / "cache", "org/model", files)
    monkeypatch.setattr("reef.artifact.sources.HfApi", lambda: hub)
    snapshot = write_tree(tmp_path / "snapshots" / COMMIT, files)
    monkeypatch.setattr(
        "reef.artifact.sources.download_huggingface_snapshot", lambda source: DownloadedSnapshot(snapshot, COMMIT)
    )
    # Replacing the S3 reader must leave Hub revisions accessible.
    reader = ArtifactSources.from_setting([f"{__name__}:MemoryReader"])
    uri = f"hf://org/model@{COMMIT}"

    def fail(*args, **kwargs):
        raise HTTPError("lost connection")

    with monkeypatch.context() as patch:
        patch.setattr(hub, method, fail)
        with pytest.raises(ArtifactSourceError) as failure:
            reader.open(uri).read_bytes("config.json")
        assert failure.value.retryable
    pinned = reader.open(uri)
    assert pinned.paths() == DirectoryFiles(snapshot).paths()
    assert pinned.checksum() == directory_checksum(snapshot)
    assert hub.downloads == ["config.json"]
    assert pinned.read_bytes("sub/tokenizer.json") == b"tokenizer-bytes"
    with pytest.raises(FileNotFoundError):
        pinned.read_bytes("missing.json")
    with pytest.raises(ValueError, match="names no revision"):
        HuggingFaceRevisionFiles("org/other", COMMIT, hub)
    assert pinned.version == COMMIT and pinned.reference is not None
    stored = tmp_path / "stored"
    stored.mkdir()
    assert read_reference(stored) is None
    (stored / REFERENCE_FILE).write_text("not json")
    with pytest.raises(ValueError, match="no JSON object"):
        read_reference(stored)
    write_tree(stored, pinned.reference)
    (stored / "tinker-checkpoint.json").write_text("{}")
    assert read_reference(stored) == HuggingFaceRevision("org/model", COMMIT)
    branch = reader.open("hf://org/model@main")
    assert branch.version == COMMIT and branch.reference is None
    target = copied(branch, tmp_path / "copy")
    assert directory_checksum(target) == pinned.checksum()
    assert read_reference(target) is None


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


@pytest.mark.parametrize("reads", range(1, 5))
def test_a_directory_import_stops_while_it_copies_and_while_it_checks_its_copy(tmp_path: Path, reads: int) -> None:
    """Two files of one chunk: two reads copy them, and two read them again."""

    class Stop(Checkpoint):
        left = 2 * reads

        def check(self) -> None:
            self.left -= 1
            if not self.left:
                raise InterruptedError

    source = tmp_path / "source"
    source.mkdir()
    for name in ("a", "b"):
        (source / name).write_bytes(b"data")
    (tmp_path / "copy").mkdir()
    files = DirectorySource(source, source_version="v", link=False)
    # One check comes before each read, also the read that finds the end of the file.
    files.checkpoint = Stop()
    with pytest.raises(InterruptedError):
        files.stage_files(tmp_path / "copy", ["a", "b"])


def test_a_stopped_hub_import_starts_no_download(tmp_path: Path) -> None:
    hub = MemoryHub(tmp_path / "cache", "org/model", {"weights.bin": b"data"})
    files = HuggingFaceRevisionFiles("org/model", COMMIT, hub)
    files.checkpoint = Mock(check=Mock(side_effect=WorkerStoppedError("the worker stops")))
    with pytest.raises(WorkerStoppedError):
        files.stage_files(tmp_path, ["weights.bin"])
    assert hub.downloads == []
