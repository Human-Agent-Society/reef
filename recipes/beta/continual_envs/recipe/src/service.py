"""The generation service that builds tasks from traffic sessions: the client of Reef Platform's generation API.

A generation run reads the record folders of its sources, builds Harbor tasks from them, and publishes each task that
passed its review. The service keeps a start's ``request_id`` with the start's body: the same request gives the run
that the first one queued, and another body is refused with 409.

    POST /api/v1/generation/runs {spec, generator, sources, params, targets?, request_id}    start a run
    GET  /api/v1/generation/runs/{id}                                                        one run
    GET  /api/v1/generation/runs/{id}/publications?stage=&limit=&after=                      its published tasks
    POST /api/v1/generation/runs/{id}/cancel                                                 cancel a run
    GET  /api/v1/generation/runs/{id}/items/{stage}/{item}/archive/{digest}                  the tar.gz of one task,
                                                                                             or 302 to it
"""

import hashlib
import http.client
import io
import json
import re
import signal
import stat
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any
from urllib.parse import quote, urlencode, urljoin

#: The states of a run, and those in which it ended.
RUN_STATES = ("queued", "running", "finished", "failed", "cancelled")
ENDED_STATES = ("finished", "failed", "cancelled")
#: The tries of one call within a round, and the wait before the second one. The next round tries again.
ATTEMPTS = 3
RETRY_SECONDS = 1.0
#: The longest time of one request, from the connection to the last byte of its answer.
CALL_TIMEOUT_SECONDS = 60.0
#: The most tasks of one page of a run's publications.
PAGE_ITEMS = 500


class ServiceError(Exception):
    """A call to the generation service failed, or its answer does not have the form of the API."""


class ServiceDownError(ServiceError):
    """The generation service does not answer now."""


class RefusedError(ServiceError):
    """The generation service refused a call with ``status``, from 400 to 499."""

    def __init__(self, call: str, status: int, text: str) -> None:
        super().__init__(f"{call} was refused ({status}): {text[:500]}")
        self.status = status


@dataclass(frozen=True)
class Run:
    """One run of the generation service.

    Values: ``state`` is one of ``RUN_STATES``, and ``error`` the run's error text, empty for none. ``progress`` is the
    run's stage counts as text: it changes while the run's sessions start, end and keep items. Purpose: the service's
    answer gives it; the round reads whether the run ended or is stuck.
    """

    run_id: str
    state: str
    error: str
    progress: str

    @property
    def ended(self) -> bool:
        return self.state in ENDED_STATES


@dataclass(frozen=True)
class Publication:
    """One task revision that a run published.

    Values: ``run_id``, ``stage`` and ``item_id`` name the build item that published it, and ``name`` the task, a
    directory name; each is a non-empty text other than ``.`` and ``..``, and ``name`` has no ``/``. ``digest`` is the
    digest of the revision's files (``directory_digests``), 64 lowercase hexadecimal digits. ``ServiceError`` for any
    other value. Purpose: a page of publications gives it; ``download`` fetches exactly these files.
    """

    run_id: str
    stage: str
    item_id: str
    name: str
    digest: str

    def __post_init__(self) -> None:
        names = (self.run_id, self.stage, self.item_id, self.name)
        if not all(isinstance(part, str) and part and part not in (".", "..") for part in names) or "/" in self.name:
            raise ServiceError("a published task needs its run, stage, item and directory name")
        if not isinstance(self.digest, str) or not re.fullmatch(r"[0-9a-f]{64}", self.digest):
            raise ServiceError("a published task needs the digest of its files")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect, so that the access token goes to the service alone."""

    def redirect_request(self, *_: Any) -> None:
        return None


class GenerationService:
    """The generation API at ``base_url``, called with the workspace access token ``token``."""

    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/") + "/api/v1/generation"
        self.headers = {"Authorization": f"Bearer {token}"}
        self.opener = urllib.request.build_opener(NoRedirect)

    def start(
        self,
        *,
        request_id: str,
        spec: str,
        generator: str,
        source: Mapping[str, Any],
        params: Mapping[str, Any],
        targets: Mapping[str, Any],
    ) -> Run:
        """Queue a run of ``spec`` for ``generator`` on ``source``, or find the run that ``request_id`` queued."""
        body: dict[str, Any] = {
            "spec": spec,
            "generator": generator,
            "sources": [dict(source)],
            "params": dict(params),
            "request_id": request_id,
        }
        if targets:
            body["targets"] = dict(targets)
        return run_of(self.call("POST", "/runs", body=body))

    def run(self, run_id: str) -> Run:
        run = run_of(self.call("GET", f"/runs/{path_part(run_id)}"))
        if run.run_id != run_id:
            raise ServiceError(f"the generation service returned another run for {run_id}")
        return run

    def cancel(self, run_id: str) -> None:
        self.call("POST", f"/runs/{path_part(run_id)}/cancel")

    def publications(self, run_id: str, stage: str) -> list[Publication]:
        """The tasks that the run published so far from its build stage ``stage``, by name and item."""
        found: dict[str, Publication] = {}
        cursors: set[str] = set()
        query = {"stage": stage, "limit": str(PAGE_ITEMS)}
        while True:
            page = self.call("GET", f"/runs/{path_part(run_id)}/publications?{urlencode(query)}")
            rows = page.get("publications")
            if not isinstance(rows, list) or "next" not in page:
                raise ServiceError("the service returned an incomplete page of publications")
            for row in rows:
                if not isinstance(row, dict) or row.get("run_id") != run_id or row.get("stage") != stage:
                    raise ServiceError("a publication belongs to another run or build stage")
                task = Publication(run_id, stage, row.get("item_id"), row.get("name"), row.get("digest"))
                if task.item_id in found:
                    raise ServiceError("the publications repeat a build item")
                found[task.item_id] = task
            following = page["next"]
            if following is None:
                return sorted(found.values(), key=lambda task: (task.name, task.item_id))
            if not isinstance(following, str) or not following or following in cursors:
                raise ServiceError("the cursor of the publications did not advance")
            cursors.add(following)
            query["after"] = following

    def download(self, task: Publication, directory: Path) -> Path:
        """Write the files of ``task`` to ``directory / task.name`` and return that path. ``ServiceError`` when they do
        not have the digest of the publication."""
        path = f"/runs/{path_part(task.run_id)}/items/{path_part(task.stage)}/{path_part(task.item_id)}"
        address = f"{self.base_url}{path}/archive/{task.digest}"
        status, headers, body = self.fetch(address, self.headers)
        if status == 302:
            # The signed address needs no token.
            status, _, body = self.fetch(urljoin(address, headers.get("Location", "")), {})
        if status != 200:
            raise ServiceError(f"the task {task.name} has no download: {status}")
        return unpack(task, body, directory)

    def call(self, method: str, path: str, *, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """One call of the API and its JSON object, tried again after a failure that can pass."""
        headers = {**self.headers, "Content-Type": "application/json"}
        data = None if body is None else json.dumps(body).encode()
        for attempt in range(1, ATTEMPTS + 1):
            try:
                status, _, answer = self.fetch(self.base_url + path, headers, method=method, data=data)
                break
            except ServiceDownError:
                if attempt == ATTEMPTS:
                    raise
                time.sleep(RETRY_SECONDS * attempt)
        if status >= 400:
            raise RefusedError(f"{method} {path}", status, answer.decode(errors="replace"))
        try:
            document = json.loads(answer) if answer else {}
        except ValueError as exc:
            raise ServiceError(f"{method} {path} answered no JSON") from exc
        if not isinstance(document, dict) or status >= 300:
            raise ServiceError(f"{method} {path} answered no JSON object")
        return document

    def fetch(
        self, url: str, headers: Mapping[str, str], *, method: str = "GET", data: bytes | None = None
    ) -> tuple[int, http.client.HTTPMessage, bytes]:
        """The status below 500, the headers and the body of one request; ``ServiceDownError`` for another status, no
        answer, or an answer that is not complete after ``CALL_TIMEOUT_SECONDS``."""
        if not url.startswith(("http://", "https://")):
            raise ServiceError("the generation service gave an address that is no http or https URL")
        request = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
        where = f"{method} {url.split('?', 1)[0]}"
        try:
            with deadline(CALL_TIMEOUT_SECONDS):
                try:
                    with self.opener.open(request, timeout=CALL_TIMEOUT_SECONDS) as response:
                        return response.status, response.headers, response.read()
                except urllib.error.HTTPError as exc:
                    if exc.code >= 500:
                        raise ServiceDownError(f"{where} answered {exc.code}") from exc
                    return exc.code, exc.headers, exc.read()
        except (OSError, http.client.HTTPException, DeadlineError) as exc:
            raise ServiceDownError(f"{where} did not reach the generation service: {exc!r}") from exc


class DeadlineError(Exception):
    """The time of a ``deadline`` block is over. It is no ``OSError``: the library takes one in a connection as the
    failure of one address of the host and tries the next one, and the timer does not fire again."""


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    """Raise ``DeadlineError`` in the block once it took ``seconds``.

    The timeout of a socket starts again with each byte that comes, so a slow answer would never end. The timer
    interrupts the read that waits. It works in the main thread alone, where the script runs."""

    def _expire(signal_number: int, frame: FrameType | None) -> None:
        raise DeadlineError(f"no complete answer after {seconds} s")

    before = signal.signal(signal.SIGALRM, _expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def path_part(value: str) -> str:
    """``value`` as one segment of a path."""
    return quote(value, safe="")


def run_of(document: Mapping[str, Any]) -> Run:
    """The run of an answer of the API; ``ServiceError`` for another object."""
    run_id, state, stages = document.get("id"), document.get("state"), document.get("stages") or []
    if not isinstance(run_id, str) or not run_id or state not in RUN_STATES or not isinstance(stages, list):
        raise ServiceError("the answer of the generation service is not a run")
    counts = ("name", "kept", "active", "rejected", "dropped", "running")
    progress = json.dumps([[stage.get(key) for key in counts] for stage in stages if isinstance(stage, dict)])
    return Run(run_id, str(state), str(document.get("error") or ""), progress)


def unpack(task: Publication, archive: bytes, directory: Path) -> Path:
    """Unpack the tar.gz ``archive`` of ``task`` to ``directory / task.name``; ``ServiceError`` for an archive of
    another directory, with a link or a special file, or whose files do not have the digest of ``task``."""
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        try:
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
                if {member.name.split("/", 1)[0] for member in tar.getmembers()} != {task.name}:
                    raise ServiceError(f"the archive of the task {task.name} holds another directory")
                tar.extractall(staging, filter="data")
            unpacked = Path(staging) / task.name
            digests = directory_digests(unpacked)
        except (tarfile.TarError, OSError, EOFError, ValueError) as exc:
            raise ServiceError(f"the archive of the task {task.name} is not a task: {exc}") from exc
        if task.digest not in digests:
            raise ServiceError(f"the files of the task {task.name} do not match its publication")
        return unpacked.rename(directory / task.name)


def directory_digests(directory: Path) -> tuple[str, str]:
    """The two digests that a publication can have of the task ``directory``, as Reef computes them: of its name, its
    file paths, bytes and executable flags; and the older one, without the flags. ``ValueError`` for a link or a
    special file."""
    content = hashlib.sha256(directory.name.encode())
    flags = hashlib.sha256(b"reef-task-directory-v2\x00")
    paths = sorted(directory.rglob("*"), key=lambda path: path.relative_to(directory).parts)
    for path in paths:
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"{path.name} is not a file")
        name, data = path.relative_to(directory).as_posix().encode(), path.read_bytes()
        content.update(len(name).to_bytes(8, "big") + name + len(data).to_bytes(8, "big") + data)
        flags.update(b"\x01" if mode & 0o111 else b"\x00")
    flags.update(content.digest())
    return flags.hexdigest(), content.hexdigest()
