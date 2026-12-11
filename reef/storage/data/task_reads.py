"""The reads of a scenario's task stores through the data service.

``ServiceTaskReads`` opens ``ServiceTaskStoreReads``, which answers each read of ``TaskStoreReads`` with a request to
the data service's task store routes (``GET /reef/scenarios/{scenario}/task-store``, ``.../documents`` and
``.../state-documents``). Recipe code in control reads a scenario's task stores this way, so the reads load the data
service, not control, and no recipe opens a store.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from reef.storage.data.tasks import GenerationState, SplitName, StoredTask, TaskReads, TaskStoreError, TaskStoreReads

#: The seconds that one read waits for the data service.
READ_TIMEOUT_SECONDS = 30.0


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
        target = f"{self.url}/reef/scenarios/{quote(self.scenario, safe='')}/task-store{route}"
        headers = {} if self.token is None else {"Authorization": f"Bearer {self.token}"}
        try:
            response = httpx.get(
                target, params={"name": self.name, **query}, headers=headers, timeout=READ_TIMEOUT_SECONDS
            )
        except httpx.HTTPError as exc:
            raise TaskStoreError(f"the data service did not answer a read of task store {self.name!r}: {exc}") from exc
        if response.status_code != 200:
            raise TaskStoreError(
                f"the data service answered a read of task store {self.name!r} with {response.status_code}: "
                f"{response.text[:200]}"
            )
        answer: Mapping[str, Any] = response.json()
        return answer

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


__all__ = ["READ_TIMEOUT_SECONDS", "DataServiceReads", "ServiceTaskReads", "ServiceTaskStoreReads"]
