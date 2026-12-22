"""The generation service that builds tasks from traffic sessions: Reef Platform's generation API.

A generation run reads the record folders of its sources, mines environments from them, builds Harbor tasks on those
environments, and publishes each task that passed its checks and its review as a task item named after the task.
The Platform keeps the versions of each spec and relays each call to the generation Cell. Each route takes a
workspace access token with the scope ``generators:write``:

    POST /api/v1/generation/runs {spec, generator, sources, params, targets?, request_id}
                                                                                 start a run, or the run of request_id
    GET  /api/v1/generation/runs/{id}                                            one run
    GET  /api/v1/generation/runs/{id}/publications?stage=&limit=&after=          the run's published task revisions
    POST /api/v1/generation/runs/{id}/cancel                                     cancel a run
    GET  /api/v1/generation/runs/{id}/items/{stage}/{item}/archive/{digest}      the tar.gz of one task revision, or
                                                                                 302 to it

The service binds a start's ``request_id`` to the start's body: a start with a known request ID and the same body
gives the run that the first start queued, and one with another body is refused (409). So a start, like a read, is
tried again when it fails for a reason that can pass (a 5xx answer, a lost connection, a timeout), at most
``ATTEMPTS`` times with a growing, jittered wait.
"""

from __future__ import annotations

import asyncio
import io
import json
import random
import re
import tarfile
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import aiohttp

from reef.protocol.base import JsonValue
from reef.storage.data.local_tasks import task_directory_digest
from reef.storage.data.tasks import TaskStoreError

#: The states of a run, and those in which it ended.
RUN_STATES = frozenset({"queued", "running", "finished", "failed", "cancelled"})
ENDED_STATES = frozenset({"finished", "failed", "cancelled"})
#: The tries of one read, the wait before the second try, and the bound of one call.
ATTEMPTS = 4
RETRY_SECONDS = 2.0
CALL_TIMEOUT_SECONDS = 60.0
#: The most items of one page of a run's items.
PAGE_ITEMS = 500


class GenerationServiceError(RuntimeError):
    """A call to the generation service failed, or its answer does not have the form of the API."""


class GenerationRefusedError(GenerationServiceError):
    """The generation service refused a call with the HTTP status ``status``.

    Values: ``status`` is a whole number from 400 to 499; the constructor raises ``ValueError`` for any other value.
    The message names the call, the status and the start of the answer's text, for a log.
    Purpose: ``answer`` makes it from the status of the response; the generator decides what a refused start does
    from ``status`` alone, so the text of an answer cannot change that decision.
    """

    def __init__(self, method: str, path: str, status: int, text: str) -> None:
        if isinstance(status, bool) or not isinstance(status, int) or not 400 <= status < 500:
            raise ValueError(f"a refusal has a status from 400 to 499, not {status}")
        super().__init__(f"{method} {path} was refused ({status}): {text[:500]}")
        self.status = status


@dataclass(frozen=True)
class GenerationRun:
    """One run of the generation service.

    Values: ``run_id`` is the run's non-empty ID, ``state`` one of ``RUN_STATES``, ``error`` the run's error text
    ("" for none), and ``created_at`` the time the run was queued, in seconds since the epoch. ``progress`` is the
    run's stage counts as text (``kept``, ``active``, ``rejected``, ``dropped`` and ``running`` of each stage): it
    changes while the run's sessions start, end and keep items.
    Purpose: the service makes it from the API's answer; the generator reads the tasks that the run published so far,
    and takes a run whose ``progress`` stays the same for long as stuck.
    """

    run_id: str
    state: str
    error: str
    created_at: float
    progress: str = ""

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("a generation run has a non-empty ID")
        if self.state not in RUN_STATES:
            raise ValueError(f"a generation run's state is one of {', '.join(sorted(RUN_STATES))}")

    @property
    def ended(self) -> bool:
        return self.state in ENDED_STATES


@dataclass(frozen=True)
class PublishedTask:
    """The receipt of one task revision that a run published.

    Values: ``run_id``, ``stage`` and ``item_id`` name the build item of the run that published the revision, and
    ``name`` the task, a directory name; each is a non-empty string other than ``.`` and ``..``, and ``name`` has no
    ``/``. ``digest`` is the revision's file digest, 64 lowercase hex characters (``task_directory_digest``, with or
    without the task's metadata). The constructor raises ``GenerationServiceError`` for any other value.
    Purpose: ``published_tasks`` makes it from the service's answer; ``download_task`` fetches that revision, and
    ``unpack`` writes its archive to ``directory / name`` only when its files have ``digest``, and raises
    ``GenerationServiceError`` else.
    """

    run_id: str
    stage: str
    item_id: str
    name: str
    digest: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(part, str) and part and part not in (".", "..")
            for part in (self.run_id, self.stage, self.item_id, self.name)
        ):
            raise GenerationServiceError("a verified task needs its publishing run, stage, item and name")
        if "/" in self.name or not isinstance(self.digest, str) or not re.fullmatch(r"[0-9a-f]{64}", self.digest):
            raise GenerationServiceError("a verified task needs a directory name and a file digest")

    def unpack(self, archive: bytes, directory: Path) -> Path:
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            try:
                with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
                    if {member.name.split("/", 1)[0] for member in tar.getmembers()} != {self.name}:
                        raise GenerationServiceError(f"the archive of the task {self.name} holds another directory")
                    tar.extractall(staging, filter="data")
                unpacked = Path(staging) / self.name
                computed = task_directory_digest(unpacked)
            except (tarfile.TarError, TaskStoreError) as error:
                # An unreadable archive, or a task with a link or a special file, is no revision of the task.
                raise GenerationServiceError(f"the archive of the task {self.name} is not a task: {error}") from error
            if self.digest not in (computed.hexdigest(), computed.content.hexdigest()):
                raise GenerationServiceError(f"the downloaded files of task {self.name} do not match its publication")
            return unpacked.rename(directory / self.name)


class GenerationService(ABC):
    """The generation runs of one workspace: start one, read them, cancel one, and download the tasks of one."""

    @abstractmethod
    async def start(
        self,
        *,
        request_id: str,
        spec: str,
        generator: str,
        sources: Sequence[Mapping[str, JsonValue]],
        params: Mapping[str, JsonValue],
        targets: Mapping[str, JsonValue],
    ) -> GenerationRun:
        """Queue a run of ``spec`` (``<name>`` or ``<name>@<version>``) for ``generator``, and return it."""

    @abstractmethod
    async def run(self, run_id: str) -> GenerationRun:
        """The run ``run_id``."""

    @abstractmethod
    async def cancel(self, run_id: str) -> None:
        """Cancel the run ``run_id``. A run that ended does not change."""

    @abstractmethod
    async def published_tasks(self, run_id: str, stage: str) -> tuple[PublishedTask, ...]:
        """The receipts of the task revisions that the run ``run_id`` published so far from its build stage
        ``stage``, by name and item. A run publishes each task when it passes, while the run goes on."""

    @abstractmethod
    async def download_task(self, task: PublishedTask, directory: Path) -> Path:
        """Write the verified task revision to ``directory / task.name`` and return that path."""


class PlatformGenerationService(GenerationService):
    """The generation service of Reef Platform at ``base_url``, with the workspace access token ``token``."""

    def __init__(self, base_url: str, token: str) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("the generation service's URL must be an http or https URL")
        if not token:
            raise ValueError("the generation service needs a workspace access token")
        self.base_url = base_url.rstrip("/") + "/api/v1/generation"
        self.headers = {"Authorization": f"Bearer {token}"}

    async def call(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        body: Mapping[str, JsonValue] | None = None,
    ) -> dict[str, JsonValue]:
        """One call of the API and its JSON object. A call that failed for a reason that can pass is tried again."""
        timeout = aiohttp.ClientTimeout(total=CALL_TIMEOUT_SECONDS)
        for attempt in range(1, ATTEMPTS + 1):
            try:
                async with (
                    aiohttp.ClientSession(timeout=timeout, headers=self.headers) as session,
                    session.request(method, self.base_url + path, params=query, json=body) as response,
                ):
                    text = await response.text()
                    if response.status < 500:
                        return answer(method, path, response.status, text)
                    failure = f"{method} {path} answered {response.status}: {text[:300]}"
            except (TimeoutError, aiohttp.ClientConnectionError) as error:
                failure = f"{method} {path} did not reach the generation service: {error!r}"
            if attempt == ATTEMPTS:
                raise GenerationServiceError(failure)
            await asyncio.sleep(RETRY_SECONDS * 2 ** (attempt - 1) * random.uniform(0.5, 1.5))
        raise GenerationServiceError(f"{method} {path} made no call")

    async def start(
        self,
        *,
        request_id: str,
        spec: str,
        generator: str,
        sources: Sequence[Mapping[str, JsonValue]],
        params: Mapping[str, JsonValue],
        targets: Mapping[str, JsonValue],
    ) -> GenerationRun:
        body: dict[str, JsonValue] = {
            "spec": spec,
            "generator": generator,
            "sources": [dict(source) for source in sources],
            "params": dict(params),
            "request_id": request_id,
        }
        if targets:
            body["targets"] = dict(targets)
        return generation_run(await self.call("POST", "/runs", body=body))

    async def run(self, run_id: str) -> GenerationRun:
        run = generation_run(await self.call("GET", f"/runs/{quote(run_id, safe='')}"))
        if run.run_id != run_id:
            raise GenerationServiceError(f"the generation service returned another run for {run_id}")
        return run

    async def cancel(self, run_id: str) -> None:
        await self.call("POST", f"/runs/{quote(run_id, safe='')}/cancel")

    async def published_tasks(self, run_id: str, stage: str) -> tuple[PublishedTask, ...]:
        publications: dict[str, PublishedTask] = {}
        cursors: set[str] = set()
        query = {"stage": stage, "limit": str(PAGE_ITEMS)}
        while True:
            page = await self.call("GET", f"/runs/{quote(run_id, safe='')}/publications", query=query)
            rows = page.get("publications")
            if not isinstance(rows, list) or "next" not in page:
                raise GenerationServiceError("the service returned an incomplete publication page")
            for row in rows:
                if not isinstance(row, dict) or row.get("run_id") != run_id or row.get("stage") != stage:
                    raise GenerationServiceError("a publication belongs to another run or build stage")
                task = PublishedTask(run_id, stage, row.get("item_id"), row.get("name"), row.get("digest"))
                if task.item_id in publications:
                    raise GenerationServiceError("a publication page repeated a build item")
                publications[task.item_id] = task
            following = page["next"]
            if following is None:
                return tuple(sorted(publications.values(), key=lambda task: (task.name, task.item_id)))
            if not isinstance(following, str) or not following or following in cursors:
                raise GenerationServiceError("the publication cursor did not advance")
            cursors.add(following)
            query = {**query, "after": following}

    async def download_task(self, task: PublishedTask, directory: Path) -> Path:
        timeout = aiohttp.ClientTimeout(total=CALL_TIMEOUT_SECONDS)
        name = task.name
        run, stage, item = (quote(part, safe="") for part in (task.run_id, task.stage, task.item_id))
        url = f"{self.base_url}/runs/{run}/items/{stage}/{item}/archive/{task.digest}"
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                # The signed address needs no token: the token goes to the Platform only.
                async with session.get(url, headers=self.headers, allow_redirects=False) as response:
                    # The archive itself, or a redirect to its signed download.
                    if response.status == 200:
                        archive = await response.read()
                    elif response.status == 302:
                        signed = response.headers["Location"]
                    else:
                        raise GenerationServiceError(f"the task {name} has no download: {response.status}")
                if response.status == 302:
                    async with session.get(signed) as response:
                        if response.status != 200:
                            raise GenerationServiceError(f"the download of the task {name} answered {response.status}")
                        archive = await response.read()
        except (TimeoutError, aiohttp.ClientConnectionError) as error:
            raise GenerationServiceError(f"the task {name} did not download: {error!r}") from error
        return task.unpack(archive, directory)


def answer(method: str, path: str, status: int, text: str) -> dict[str, JsonValue]:
    """The JSON object of an answer. A refusal (4xx) raises ``GenerationRefusedError`` with its status; a
    5xx answer raises ``GenerationServiceError``."""
    if status >= 500:
        raise GenerationServiceError(f"{method} {path} failed ({status}): {text[:500]}")
    if status >= 400:
        raise GenerationRefusedError(method, path, status, text)
    try:
        document = json.loads(text) if text else {}
    except ValueError as error:
        raise GenerationServiceError(f"{method} {path} answered no JSON") from error
    if not isinstance(document, dict):
        raise GenerationServiceError(f"{method} {path} answered no JSON object")
    return document


def generation_run(document: JsonValue) -> GenerationRun:
    """The run of an answer of the API."""
    if not isinstance(document, dict):
        raise GenerationServiceError("a run is a JSON object")
    created_at = document.get("created_at")
    try:
        return GenerationRun(
            run_id=str(document.get("id") or ""),
            state=str(document.get("state") or ""),
            error=str(document.get("error") or ""),
            created_at=float(created_at) if isinstance(created_at, (int, float)) else 0.0,
            progress=json.dumps(
                [
                    [stage.get(key) for key in ("name", "kept", "active", "rejected", "dropped", "running")]
                    for stage in document.get("stages") or []
                    if isinstance(stage, dict)
                ]
            ),
        )
    except ValueError as error:
        raise GenerationServiceError(f"the answer is not a run: {error}") from error
