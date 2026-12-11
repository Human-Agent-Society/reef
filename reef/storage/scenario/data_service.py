"""The reads of a scenario's task stores and of its sample listing through the data service.

``ServiceTaskReads`` opens ``ServiceTaskStoreReads``, which answers each read of ``TaskStoreReads`` with a request to
the data service's task store routes (``GET /reef/scenarios/{scenario}/task-store``, ``.../documents`` and
``.../state-documents``), and ``ServiceSampleListing`` lists the scenario's samples (``GET
/reef/scenarios/{scenario}/samples``). Recipe code in control reads a scenario's task stores this way, so the reads load the data
service, not control, and no recipe opens a store.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from reef.core.job_data import SampleKind
from reef.storage.data.tasks import GenerationState, SplitName, StoredTask, TaskReads, TaskStoreError, TaskStoreReads
from reef.storage.scenario.samples import ListedSample, SampleListing

#: The seconds that one read waits for the data service.
READ_TIMEOUT_SECONDS = 30.0


def read_json(
    url: str, token: str | None, path: str, query: Mapping[str, str | int] | Sequence[tuple[str, str]]
) -> Mapping[str, Any]:
    """The JSON answer of ``GET {url}{path}`` with ``query``: a mapping, or pairs for a name that repeats. Raise
    ``TaskStoreError`` for a request that fails or an answer other than 200."""
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    params = httpx.QueryParams(dict(query) if isinstance(query, Mapping) else list(query))
    try:
        response = httpx.get(f"{url}{path}", params=params, headers=headers, timeout=READ_TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        raise TaskStoreError(f"the data service did not answer {path}: {exc}") from exc
    if response.status_code != 200:
        raise TaskStoreError(f"the data service answered {path} with {response.status_code}: {response.text[:200]}")
    answer: Mapping[str, Any] = response.json()
    return answer


class ServiceTaskStoreReads(TaskStoreReads):
    """The reads of the task store ``name`` of ``scenario``, which the data service at ``url`` answers.

    Values: ``url`` is the data service's base URL without a trailing slash, ``token`` a bearer token that it
    accepts or None, and ``scenario`` and ``name`` non-empty strings. Each read sends one request; an answer other
    than 200, or a request that fails, raises ``TaskStoreError``.
    Purpose: ``ServiceTaskReads.open`` makes one.
    """

    def __init__(self, url: str, token: str | None, scenario: str, name: str) -> None:
        if not url or not scenario or not name:
            raise ValueError("a task store read names the data service, the scenario and the store")
        self.url = url.rstrip("/")
        self.token = token
        self.scenario = scenario
        self.name = name

    def read(self, route: str, **query: str) -> Mapping[str, Any]:
        """The JSON answer of ``GET /reef/scenarios/{scenario}/task-store{route}`` with ``name`` and ``query``."""
        path = f"/reef/scenarios/{quote(self.scenario, safe='')}/task-store{route}"
        return read_json(self.url, self.token, path, {"name": self.name, **query})

    def generation(self, generation: int) -> GenerationState | None:
        return next((state for state in self.generations() if state.generation == generation), None)

    def generations(self) -> tuple[GenerationState, ...]:
        return tuple(GenerationState.from_json(state) for state in self.read("")["generations"])

    def tasks(self, *, split: SplitName | None = None) -> tuple[StoredTask, ...]:
        tasks = (StoredTask.from_json(task) for task in self.read("")["tasks"])
        return tuple(task for task in tasks if split in (None, task.split))

    def documents(self) -> Mapping[str, str]:
        return dict(self.read("/documents")["documents"])

    def state_document(self, key: str) -> str | None:
        found: str | None = self.read("/state-documents", prefix=key)["documents"].get(key)
        return found

    def state_document_keys(self, *, prefix: str = "") -> tuple[str, ...]:
        return tuple(self.read("/state-documents", prefix=prefix)["documents"])


@dataclass(frozen=True)
class DataServiceReads:
    """Where recipe code in control reads a scenario's stores: the data service.

    Values: ``url`` is the service's base URL, a non-empty string kept without surrounding spaces and without a
    trailing slash. ``token`` is a bearer token that the service accepts, or ``None`` for none.

    Operations: ``task_reads(scenario)`` opens the data service's reads of the task stores of ``scenario``.
    Purpose: the service assembly makes one for a deployment that sets ``data.url`` and puts it in the process's
    ``LiveObjects``; the scenario factory gives each scenario's trainers its ``task_reads``.
    """

    url: str
    token: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.url, str) or not self.url.strip():
            raise ValueError("the data service requires a url")
        object.__setattr__(self, "url", self.url.strip().rstrip("/"))

    def task_reads(self, scenario: str) -> ServiceTaskReads:
        """The data service's reads of the task stores of ``scenario``."""
        return ServiceTaskReads(self.url, self.token, scenario)

    def sample_listing(self, scenario: str) -> ServiceSampleListing:
        """The data service's listing of the samples of ``scenario``."""
        return ServiceSampleListing(self.url, self.token, scenario)


class ServiceTaskReads(TaskReads):
    """Opens the reads of the task stores of ``scenario`` that the data service at ``url`` answers, with ``token``.

    Purpose: ``DataServiceReads.task_reads`` makes one for the trainers of a scenario when the deployment names the
    data service (``data.url``).
    """

    def __init__(self, url: str, token: str | None, scenario: str) -> None:
        self.url = url
        self.token = token
        self.scenario = scenario

    def open(self, name: str) -> ServiceTaskStoreReads:
        return ServiceTaskStoreReads(self.url, self.token, self.scenario, name)


class ServiceSampleListing(SampleListing):
    """The listing of the samples of ``scenario`` that the data service at ``url`` answers, with ``token``.

    Values: as ``ServiceTaskStoreReads``. A request that fails, or an answer other than 200, raises
    ``TaskStoreError``. Purpose: ``DataServiceReads.sample_listing`` makes one for the trainers of a scenario.
    """

    def __init__(self, url: str, token: str | None, scenario: str) -> None:
        if not url or not scenario:
            raise ValueError("a sample listing names the data service and the scenario")
        self.url = url.rstrip("/")
        self.token = token
        self.scenario = scenario

    def listing(
        self, *, after_sequence: int = 0, limit: int = 256, kind: SampleKind | None = None
    ) -> tuple[ListedSample, ...]:
        query: dict[str, str | int] = {"after": after_sequence, "limit": limit}
        if kind is not None:
            query["kind"] = kind
        page = read_json(self.url, self.token, f"/reef/scenarios/{quote(self.scenario, safe='')}/samples", query)
        return tuple(ListedSample.from_json(sample) for sample in page["samples"])


__all__ = [
    "READ_TIMEOUT_SECONDS",
    "DataServiceReads",
    "ServiceSampleListing",
    "ServiceTaskReads",
    "ServiceTaskStoreReads",
    "read_json",
]
