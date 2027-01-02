import base64
import contextlib
import hashlib
import itertools
import json
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from botocore.httpchecksum import _CHECKSUM_CLS
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact import git_lfs_workspace, range_worker, ranged_downloads
from reef.artifact.artifact import Artifact
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.ranged_downloads import (
    FileStart,
    RangedDownloadError,
    RemoteFile,
    download_files,
    file_parts,
    reached_directly,
)
from tests.support.git_lfs import GitLFSServer


class RangeServer(ThreadingHTTPServer):
    """Serves ``files`` in ranges. The next answers take one fault each from ``faults``; None is a right answer.

    "cut" loses the connection after half of the bytes, "drop" before any, "503" and "403" refuse, "whole" answers
    with the whole file, "shifted" names another range, "longer" sends more than it, and "stall" sends nothing until ``resumed``."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), RangeHandler)
        self.files: dict[str, bytes] = {}
        self.faults: Iterator[str | None] = iter(())
        #: The checksum headers of an answer with a whole file.
        self.checksums: dict[str, str] = {}
        self.resumed = threading.Event()
        self.lock = threading.Lock()

    def remote(self, name: str, directory: Path, digest: str | None = "right") -> RemoteFile:
        data = self.files[name]
        sha256 = hashlib.sha256(data).hexdigest() if digest == "right" else digest
        return RemoteFile(
            f"http://127.0.0.1:{self.server_port}/{name}?k=secret", directory / name, len(data), {}, sha256
        )


class RangeHandler(BaseHTTPRequestHandler):
    server: RangeServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        with self.server.lock:
            fault = next(self.server.faults, None)
        data = self.server.files[self.path.partition("?")[0][1:]]
        if ranged := self.headers["Range"]:
            first, last = map(int, ranged.removeprefix("bytes=").split("-"))
        else:
            first, last = 0, len(data) - 1
        if fault == "drop":
            self.close_connection = True
            return
        if fault == "stall":
            self.server.resumed.wait(30)
        status = {"503": 503, "403": 403, "whole": 200}.get(fault or "", 206 if ranged else 200)
        body = {"503": b"busy", "403": b"no", "whole": data}.get(fault or "", data[first : last + 1])
        body += b"more" * (fault == "longer")
        self.send_response(status)
        named = first + (fault == "shifted")
        if status == 206:
            self.send_header("Content-Range", f"bytes {named}-{last}/{len(data)}")
        elif status == 200:
            for name, value in self.server.checksums.items():
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: len(body) // 2] if fault == "cut" else body)
        self.close_connection = fault == "cut"


@pytest.fixture(scope="module")
def server() -> Iterator[RangeServer]:
    with RangeServer() as running:
        thread = threading.Thread(target=running.serve_forever)
        thread.start()
        yield running
        running.resumed.set()
        running.shutdown()
        thread.join()


@given(st.data())
def test_the_finished_start_of_a_file_grows_with_its_parts_in_any_order(data: st.DataObject) -> None:
    sizes = data.draw(st.lists(st.integers(1, 9), min_size=1, max_size=8))
    ends = list(itertools.accumulate(sizes))
    parts = list(zip([0, *ends], ends, strict=False))
    start, finished = FileStart(), set()
    for part in data.draw(st.permutations(parts)):
        start.add(*part)
        finished.update(range(*part))
        assert start.length == next(byte for byte in itertools.count() if byte not in finished)
    assert start.wait_beyond(ends[-1] - 1) == ends[-1]


@given(st.lists(st.integers(0, 3 << 28), max_size=5), st.integers(1, 32))
def test_the_parts_cover_each_byte_of_each_file_once(sizes: list[int], connections: int) -> None:
    files = [RemoteFile("", Path(), size) for size in sizes]
    parts = list(file_parts(files, connections))
    for position, size in enumerate(sizes):
        bounds = [(part.start, part.end) for part in parts if part.file == position]
        assert [0, *(end for _, end in bounds)] == [*(start for start, _ in bounds), size]
        assert all(0 < end - start <= ranged_downloads.MAX_PART_BYTES for start, end in bounds)


LOST = ("cut", "drop", "503")
REFUSED = {"403": 403, "whole": 200, "shifted": 206, "longer": None}


@settings(max_examples=60, deadline=None)
@given(
    data=st.binary(min_size=1, max_size=5000),
    bounds=st.tuples(st.integers(0, 4999), st.integers(0, 4999)),
    faults=st.lists(st.sampled_from([*LOST, *REFUSED]), max_size=8),
)
def test_a_part_is_written_whole_or_fails(
    server: RangeServer, data: bytes, bounds: tuple[int, int], faults: list[str]
) -> None:
    start = min(bounds) % len(data)
    end = min(max(*bounds, start) + 1, len(data))
    server.files["part"], server.faults = data, iter(faults)
    connections = range_worker.Connections(ssl.create_default_context())
    with tempfile.TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr(range_worker, "RETRY_SECONDS", 0)
        target = Path(directory) / "file"
        target.write_bytes(bytes(len(data)))
        url = f"http://127.0.0.1:{server.server_port}/part?k=secret"
        part = {"url": url, "headers": {}, "path": str(target), "start": start, "end": end, "size": len(data)}
        part["s3_checksum"] = False
        failure = range_worker.transfer(part, connections, memoryview(bytearray(700)))
        written = target.read_bytes()
    connections.drop("http", f"127.0.0.1:{server.server_port}")
    used = len(faults) - len(list(server.faults))
    if failure is None:
        assert written[start:end] == data[start:end]
        assert not set(faults[:used]) & set(REFUSED)
    else:
        last = faults[used - 1]
        assert failure.status == REFUSED.get(last) and "secret" not in str(failure)
        assert last in REFUSED or used >= range_worker.MAX_ATTEMPTS
    # The bytes outside the part belong to other parts.
    assert written[:start] + written[end:] == bytes(len(data) - (end - start))


def s3_checksum(algorithm: str, data: bytes) -> str:
    """The checksum that botocore computes for an upload."""
    checksum = _CHECKSUM_CLS[algorithm]()
    checksum.update(data)
    return base64.b64encode(checksum.digest()).decode()


@settings(max_examples=60, deadline=None)
@given(
    data=st.binary(min_size=1, max_size=5000),
    stored=st.binary(min_size=1, max_size=5000),
    damaged=st.booleans(),
    algorithm=st.sampled_from([name for name in range_worker.CHECKSUMS if name in _CHECKSUM_CLS]),
    faults=st.lists(st.sampled_from(LOST), max_size=4),
)
def test_a_whole_s3_object_has_the_checksum_of_s3_or_fails(
    server: RangeServer, data: bytes, stored: bytes, damaged: bool, algorithm: str, faults: list[str]
) -> None:
    stored = stored if damaged else data
    server.files["object"], server.faults = data, iter(faults)
    connections = range_worker.Connections(ssl.create_default_context())
    with tempfile.TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr(range_worker, "RETRY_SECONDS", 0)
        patch.setattr(server, "checksums", {f"x-amz-checksum-{algorithm}": s3_checksum(algorithm, stored)})
        target = Path(directory) / "file"
        target.write_bytes(bytes(len(data)))
        part = {
            "url": f"http://127.0.0.1:{server.server_port}/object",
            "headers": {},
            "path": str(target),
            "start": 0,
            "end": len(data),
            "size": len(data),
            "s3_checksum": True,
        }
        failure = range_worker.transfer(part, connections, memoryview(bytearray(700)))
        assert target.read_bytes() == data
    connections.drop("http", f"127.0.0.1:{server.server_port}")
    assert (failure is None) == (stored == data)


@pytest.mark.parametrize(
    ("name", "value", "accepted"),
    [("x-amz-checksum-crc32", "AAAAAA==-3", True), ("x-amz-checksum-xxhash3", "AAAAAAAAAAA=", False)],
    ids=["parts of an upload", "only boto3"],
)
def test_a_checksum_that_a_process_cannot_compute(
    tmp_path: Path, server: RangeServer, monkeypatch: pytest.MonkeyPatch, name: str, value: str, accepted: bool
) -> None:
    server.files, server.faults = {"object": b"o" * 100}, iter(())
    monkeypatch.setattr(server, "checksums", {name: value})
    file = replace(server.remote("object", tmp_path, None), s3_checksum=True)
    with contextlib.nullcontext() if accepted else pytest.raises(RangedDownloadError, match="boto3"):
        download_files([file])
        assert file.target.read_bytes() == b"o" * 100


@settings(max_examples=12, deadline=None)
@given(
    contents=st.lists(st.binary(max_size=3000), min_size=1, max_size=10),
    faults=st.lists(st.sampled_from([None, *LOST]), max_size=4),
)
def test_downloaded_files_equal_the_served_files(
    server: RangeServer, contents: list[bytes], faults: list[str | None]
) -> None:
    # More files than hashing threads also wait for no thread that another file holds.
    server.files = {str(number): data for number, data in enumerate(contents)}
    server.faults = iter(faults)
    with tempfile.TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranged_downloads, "MIN_PART_BYTES", 500)
        patch.setattr(ranged_downloads, "HASH_THREAD_COUNT", 2)
        download_files([server.remote(name, Path(directory)) for name in server.files])
        assert {path.name: path.read_bytes() for path in Path(directory).iterdir()} == server.files


@pytest.mark.parametrize("fault", ["403", "whole", "shifted", "longer", "digest"])
def test_a_wrong_answer_fails_the_download_without_its_url(tmp_path: Path, server: RangeServer, fault: str) -> None:
    server.files, server.faults = {"good": b"g" * 100, "bad": b"b" * 100}, iter(())
    bad = server.remote("bad", tmp_path, "0" * 64 if fault == "digest" else "right")
    if fault != "digest":
        server.faults = itertools.repeat(fault)
    with pytest.raises(RangedDownloadError) as failed:
        download_files([bad, server.remote("good", tmp_path)])
    assert failed.value.status == REFUSED.get(fault) and failed.value.file is not None
    assert "secret" not in str(failed.value) and "secret" not in repr(bad)


def test_a_download_whose_processes_cannot_start_leaves_the_choice_to_its_caller(
    tmp_path: Path, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.files = {"file": b"f"}
    monkeypatch.setattr(ranged_downloads.subprocess, "Popen", Mock(side_effect=OSError("too many open files")))
    with pytest.raises(RangedDownloadError):
        download_files([server.remote("file", tmp_path)])
    with pytest.raises(InterruptedError):
        download_files([server.remote("file", tmp_path)], check=Mock(side_effect=InterruptedError("stopped before")))


def test_a_download_without_a_thread_for_a_file_leaves_the_choice_to_its_caller(
    tmp_path: Path, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.files = {"file": b"f"}
    submitted = ranged_downloads.ThreadPoolExecutor.submit
    first = iter([True])

    def submit(pool: ranged_downloads.ThreadPoolExecutor, *call: Any) -> Any:
        if not next(first, False):
            raise RuntimeError("can't start new thread")
        return submitted(pool, *call)

    monkeypatch.setattr(ranged_downloads.ThreadPoolExecutor, "submit", submit)
    with pytest.raises(RangedDownloadError):
        download_files([server.remote("file", tmp_path)])


@pytest.mark.parametrize("end", ["killed", "stopped"])
def test_a_download_that_waits_for_a_silent_server_ends_at_once(
    tmp_path: Path, server: RangeServer, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    made = []
    popen = ranged_downloads.subprocess.Popen
    monkeypatch.setattr(
        ranged_downloads.subprocess, "Popen", lambda *args, **options: made.append(popen(*args, **options)) or made[-1]
    )
    server.files, server.faults = {"file": b"f" * 100}, itertools.repeat("stall")
    calls = itertools.count()

    def check() -> None:
        if next(calls) == 2:
            if end == "stopped":
                raise InterruptedError("stop")
            made[0].kill()

    started = time.monotonic()
    with pytest.raises(InterruptedError if end == "stopped" else RangedDownloadError):
        download_files([server.remote("file", tmp_path)], check=check)
    assert time.monotonic() - started < 15
    assert made and all(worker.returncode is not None for worker in made)


@pytest.mark.parametrize(
    ("url", "proxies", "direct"),
    [
        ("https://store.test/object", {}, True),
        ("https://store.test/object", {"HTTPS_PROXY": "http://proxy.test:1"}, False),
        ("https://store.test/object", {"ALL_PROXY": "http://proxy.test:1"}, False),
        ("https://store.test/object", {"HTTPS_PROXY": "http://proxy.test:1", "NO_PROXY": "store.test"}, True),
        ("https://user:word@store.test/object", {}, False),
        ("file:///object", {}, False),
        ("", {}, False),
    ],
)
def test_a_url_behind_a_proxy_or_without_http_is_not_reached_directly(
    monkeypatch: pytest.MonkeyPatch, url: str, proxies: dict[str, str], direct: bool
) -> None:
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    for name, value in proxies.items():
        monkeypatch.setenv(name, value)
    assert reached_directly(url) is direct


@pytest.mark.integration
@pytest.mark.parametrize("ranges", ["right", "ignored", "spoiled"])
def test_a_new_host_gets_the_weights_of_a_remote_in_ranges_or_from_git_lfs(
    tmp_path: Path, git_lfs_server: GitLFSServer, monkeypatch: pytest.MonkeyPatch, ranges: str
) -> None:
    monkeypatch.setattr(git_lfs_workspace, "MIN_RANGED_BYTES", 1)
    source = tmp_path / "source"
    source.mkdir()
    contents = {f"weights-{number}.safetensors": bytes([number]) * (9 << 20) for number in range(1, 3)}
    for name, data in contents.items():
        (source / name).write_bytes(data)
    writer, reader = (
        GitLFSRepositoryBackend(
            "agent", git_lfs_server.url, work_dir=tmp_path / name, cache_dir=tmp_path / f"{name}-c"
        )
        for name in ("writer", "reader")
    )
    version = writer.register(Artifact.local(source), metadata={})
    git_lfs_server.ranges = ranges
    copy = Path(reader.materialize(version).local_path)
    assert {name: (copy / name).read_bytes() for name in contents} == contents
    # Git LFS before 3.7 does not list the addresses, and downloads the objects whole.
    probe = ["git", "lfs", "fetch", "--dry-run", "--json"]
    listed = "unknown flag" not in subprocess.run(probe, cwd=tmp_path, capture_output=True, text=True).stderr
    assert (git_lfs_server.range_requests > 0) is (listed and ranges != "ignored")
    assert bool(git_lfs_server.downloaded) is not (listed and ranges == "right")
    assert not list(tmp_path.rglob("ranges-*"))


@pytest.mark.parametrize("listing", ["", "no JSON", "{", "{}", "[1]", json.dumps({"transfers": [1]})])
def test_a_listing_in_another_form_is_a_value_error(listing: str) -> None:
    with pytest.raises(ValueError):
        git_lfs_workspace.listed_downloads(listing)


def test_a_worker_ends_when_its_parent_does(server: RangeServer, tmp_path: Path) -> None:
    server.files, server.faults = {"file": b"f" * 100}, itertools.repeat("stall")
    (tmp_path / "file").write_bytes(bytes(100))
    part = {"part": 0, "url": server.remote("file", tmp_path).url, "headers": {}, "path": str(tmp_path / "file")}
    lines = [{"threads": 1, "ca_file": None}, {**part, "start": 0, "end": 100, "size": 100, "s3_checksum": False}]
    # The input ends while the worker waits for the server, as it does when the parent is killed.
    ended = subprocess.run(
        [sys.executable, "-I", str(range_worker.__file__)],
        input="".join(f"{json.dumps(line)}\n" for line in lines),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert (ended.returncode, ended.stdout) == (0, "")
