"""Download files over HTTP in byte ranges, in several processes.

One connection to an object store is far slower than the network of a host, so each file comes in parts over many
connections. Python holds its interpreter lock for each 16 KiB record that it decrypts: threads of one process are
then slower together than one alone. So a few processes (``range_worker``) transfer the parts, and write them in
place. Meanwhile this process reads the finished start of each file and computes its SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, cast
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

from reef.artifact import range_worker
from reef.protocol.base import ReefError

#: Most processes of one download, and the connections that each keeps busy.
WORKER_COUNT = 4
WORKER_CONNECTIONS = 8
#: The bounds of one part. A small one waits for the first byte too often, and a large one leaves connections idle at
#: the end.
MIN_PART_BYTES = 8 << 20
MAX_PART_BYTES = 64 << 20
#: Most files whose SHA-256 one download computes at the same time.
HASH_THREAD_COUNT = 8
#: The seconds between two calls of ``check``, which also bound how late a download notices that it has to stop.
CHECK_SECONDS = 0.1


class RangedDownloadError(ReefError):
    """A download that did not give all its files. The message names no URL, which can hold a secret.

    ``status`` is the HTTP status of the server's refusal, and ``file`` the position of the refused file; None
    otherwise."""

    def __init__(self, message: str, *, status: int | None = None, file: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.file = file


@dataclass(frozen=True)
class RemoteFile:
    """A file to download: the ``size`` bytes at ``url``, which the server gives with ``headers``.

    ``target`` is a path that does not exist, in an existing directory. ``sha256`` is the lowercase hex digest that
    the bytes must have, or None for a file whose server alone answers for its bytes. With ``s3_checksum``, S3 is the
    server and ``headers`` ask for its checksum: a file of one part must have it, if S3 keeps one.
    """

    url: str = field(repr=False)
    target: Path
    size: int
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    sha256: str | None = None
    s3_checksum: bool = False


@dataclass(frozen=True)
class Part:
    """The bytes ``start`` to ``end`` (exclusive) of the file at position ``file``."""

    file: int
    start: int
    end: int


class FileStart:
    """How many bytes from its start one file holds. The parts can finish in any order."""

    def __init__(self) -> None:
        self.length = 0
        self.failed = False
        self.later: dict[int, int] = {}
        self.changed = threading.Condition()

    def add(self, start: int, end: int) -> None:
        with self.changed:
            self.later[start] = end
            while self.length in self.later:
                self.length = self.later.pop(self.length)
            self.changed.notify_all()

    def fail(self) -> None:
        with self.changed:
            self.failed = True
            self.changed.notify_all()

    def wait_beyond(self, length: int) -> int:
        """Wait until the start is longer than ``length``, and return its length; 0 after a failure."""
        with self.changed:
            self.changed.wait_for(lambda: self.failed or self.length > length)
            return 0 if self.failed else self.length


def reached_directly(url: str) -> bool:
    """Whether ``url`` is an HTTP URL that the environment names no proxy for."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname is None or parts.username is not None:
        return False
    proxies = getproxies()
    return not (proxies.get(parts.scheme) or proxies.get("all")) or bool(proxy_bypass(parts.hostname))


def file_parts(files: Sequence[RemoteFile], connections: int) -> Iterator[Part]:
    """The parts of ``files``, in the order of the files and of their bytes."""
    even = sum(file.size for file in files) // (2 * connections)
    part_bytes = min(MAX_PART_BYTES, max(MIN_PART_BYTES, even))
    for position, file in enumerate(files):
        for start in range(0, file.size, part_bytes):
            yield Part(position, start, min(start + part_bytes, file.size))


class Worker:
    """A process that runs ``range_worker``."""

    def __init__(self, ca_file: str | None) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-I", str(range_worker.__file__)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.requests = cast(IO[str], self.process.stdin)
        self.answers = cast(IO[str], self.process.stdout)
        self.requests.write(f"{json.dumps({'threads': WORKER_CONNECTIONS, 'ca_file': ca_file})}\n")

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        self.answers.close()
        # Closing flushes what a killed process did not read.
        with suppress(OSError):
            self.requests.close()


class RangedDownload:
    """One run of ``download_files``: the parts that no worker has yet, and the start of each file."""

    def __init__(self, files: Sequence[RemoteFile], parts: Sequence[Part]) -> None:
        self.files = files
        self.starts = [FileStart() for _ in files]
        self.parts = enumerate(parts)
        self.sent: dict[int, Part] = {}
        self.lock = threading.Lock()
        self.error: BaseException | None = None
        self.workers: list[Worker] = []

    def fail(self, error: BaseException) -> None:
        """Keep the first error, and end every worker and every wait."""
        with self.lock:
            self.error = self.error or error
        for worker in self.workers:
            worker.process.kill()
        for start in self.starts:
            start.fail()

    def next_request(self) -> str | None:
        with self.lock:
            number, part = next(self.parts, (0, None))
            if part is None or self.error is not None:
                return None
            self.sent[number] = part
        file = self.files[part.file]
        return json.dumps(
            {
                "part": number,
                "url": file.url,
                "headers": dict(file.headers),
                "path": str(file.target),
                "start": part.start,
                "end": part.end,
                "size": file.size,
                "s3_checksum": file.s3_checksum,
            }
        )

    def drive(self, worker: Worker) -> None:
        """Keep ``worker`` busy until no part is left."""
        try:
            waiting = 0
            for _ in range(WORKER_CONNECTIONS):
                if (request := self.next_request()) is None:
                    break
                worker.requests.write(f"{request}\n")
                waiting += 1
            worker.requests.flush()
            while waiting:
                line = worker.answers.readline()
                if not line.endswith("\n"):
                    raise RangedDownloadError("a process of the download ended")
                answer = json.loads(line)
                part = self.sent.pop(answer["part"])
                if "error" in answer:
                    raise RangedDownloadError(answer["error"], status=answer["status"], file=part.file)
                self.starts[part.file].add(part.start, part.end)
                waiting -= 1
                if (request := self.next_request()) is not None:
                    worker.requests.write(f"{request}\n")
                    worker.requests.flush()
                    waiting += 1
        except BrokenPipeError:
            self.fail(RangedDownloadError("a process of the download ended"))
            raise
        except BaseException as exc:
            self.fail(exc)
            raise

    def verify(self, position: int) -> None:
        """Compute the SHA-256 of a file while its parts arrive, and compare it."""
        file, start = self.files[position], self.starts[position]
        try:
            digest = hashlib.sha256()
            buffer = memoryview(bytearray(range_worker.BUFFER_BYTES))
            with file.target.open("rb", buffering=0) as written:
                length = 0
                while length < file.size:
                    if not (ready := start.wait_beyond(length)):
                        return
                    while length < ready:
                        count = written.readinto(buffer[: ready - length])
                        if not count:
                            raise RangedDownloadError("a downloaded file became shorter")
                        digest.update(buffer[:count])
                        length += count
            if digest.hexdigest() != file.sha256:
                raise RangedDownloadError("a downloaded file has another SHA-256 than expected", file=position)
        except BaseException as exc:
            self.fail(exc)
            raise


def nothing_to_check() -> None:
    return


def download_files(
    files: Sequence[RemoteFile], *, check: Callable[[], None] = nothing_to_check, ca_file: str | None = None
) -> None:
    """Write each of ``files`` to its target, flushed to the disk, or raise and leave files that the caller removes.

    The servers must answer requests for byte ranges, and ``reached_directly`` must hold for each URL. ``check`` runs
    first and every ``CHECK_SECONDS`` on the calling thread, and what it raises ends the download. ``ca_file`` holds the
    trusted certificates when they are not the system's. Raise ``RangedDownloadError`` when a server refuses a part or
    the bytes differ from a checksum of ``RemoteFile``, and ``OSError`` when a file cannot be made. No worker runs after the
    call.
    """
    check()
    for file in files:
        with file.target.open("xb") as made:
            made.truncate(file.size)
    count = min(WORKER_COUNT, os.cpu_count() or 1)
    parts = list(file_parts(files, count * WORKER_CONNECTIONS))
    count = min(count, len(parts))
    download = RangedDownload(files, parts)
    hashed = [position for position, file in enumerate(files) if file.sha256 is not None]
    try:
        for _ in range(count):
            try:
                download.workers.append(Worker(ca_file))
            except OSError as exc:
                raise RangedDownloadError("a process of the download did not start") from exc
        # Each worker has a thread from the start, so the files that wait for their parts cannot take them all.
        with ThreadPoolExecutor(count + HASH_THREAD_COUNT, thread_name_prefix="reef-ranged-download") as pool:
            try:
                try:
                    running = [pool.submit(download.drive, worker) for worker in download.workers]
                    running += [pool.submit(download.verify, position) for position in hashed]
                except RuntimeError as exc:
                    raise RangedDownloadError("a thread of the download did not start") from exc
                while wait(running, CHECK_SECONDS).not_done:
                    check()
            except BaseException as exc:
                # The threads end when the workers do.
                download.fail(exc)
                raise
    finally:
        for worker in download.workers:
            worker.close()
    if download.error is not None:
        raise download.error


__all__ = ["RangedDownloadError", "RemoteFile", "download_files", "reached_directly"]
