"""The reads of a scenario's task stores and of its sample listing through the data service.

``ServiceTaskReads`` opens ``ServiceTaskStoreReads``, which answers each read of ``TaskStoreReads`` with a request to
the data service's task store routes (``GET /reef/scenarios/{scenario}/task-store``, ``.../documents`` and
``.../state-documents``), and ``ServiceSampleListing`` lists the scenario's samples (``GET
/reef/scenarios/{scenario}/samples``). Recipe code in control reads a scenario's task stores this way, so the reads load the data
service, not control, and no recipe opens a store.

Each read sends the credential that the deployment's ``DataServiceCredentials`` gives for the read's scenario: the
deployment's service token by default (``StaticDataServiceCredentials``), or a plugin's (``data.credentials``), such
as a short credential for that scenario alone. The service URL uses HTTPS unless its host is loopback or one that the
deployment names (``data.plain-http-hosts``), and the reads ignore proxy settings of the environment.
"""

from __future__ import annotations

import atexit
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import quote

import httpx

from reef.core.http.origins import service_url
from reef.core.plugins import Plugin
from reef.protocol.samples import SampleKind
from reef.storage.data.tasks import GenerationState, SplitName, StoredTask, TaskReads, TaskStoreError, TaskStoreReads
from reef.storage.scenario.samples import ListedSample, SampleListing

#: The seconds that one read waits for the data service.
READ_TIMEOUT_SECONDS = 30.0

HTTP_CLIENT_LOCK = threading.Lock()
HTTP_CLIENT_HOLDER: list[httpx.Client] = []


def pooled_http_client() -> httpx.Client:
    """Return the process-shared pooled ``httpx.Client`` for data service reads."""
    with HTTP_CLIENT_LOCK:
        if not HTTP_CLIENT_HOLDER:
            # The client ignores proxy variables, so the token goes only to the data service. It still trusts the
            # certificate authorities of ``SSL_CERT_FILE`` or ``SSL_CERT_DIR``, as a client with ``trust_env`` does.
            client = httpx.Client(
                timeout=READ_TIMEOUT_SECONDS,
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
                trust_env=False,
                verify=httpx.create_ssl_context(trust_env=True),
            )
            HTTP_CLIENT_HOLDER.append(client)
            atexit.register(client.close)
        return HTTP_CLIENT_HOLDER[0]


class DataServiceCredentials(Plugin, ABC):
    """Where a read of the data service takes its bearer token.

    Operations: ``credential(scenario)`` gives the bearer token of a read of ``scenario``'s data, or None to send no
    token. A source that cannot give one now raises ``TaskStoreError``, and the read fails with it. The data service
    checks the credential: a source should give one that reads ``scenario`` only, and briefly.
    Purpose: the service assembly builds the deployment's source (``data.credentials``, or
    ``StaticDataServiceCredentials``) and gives it to ``DataServiceReads``; each read asks it for its scenario's
    credential, so a source can keep and renew short credentials.
    """

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any], *, environ: Mapping[str, str]) -> Self:
        """The source of ``config``, the ``config`` of ``data.credentials``, in the environment ``environ``."""

    @abstractmethod
    def credential(self, scenario: str) -> str | None:
        """The bearer token of a read of ``scenario``'s data, or None for none."""


class StaticDataServiceCredentials(DataServiceCredentials):
    """Gives every read the same ``token``: the deployment's first service token (``reef.tokens``), or None.

    Purpose: the default source of a deployment that sets ``data.url`` and no ``data.credentials``.
    """

    def __init__(self, token: str | None) -> None:
        self.token = token

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, environ: Mapping[str, str]) -> Self:
        return cls(config.get("token"))

    def credential(self, scenario: str) -> str | None:
        return self.token


def read_json(
    url: str, token: str | None, path: str, query: Mapping[str, str | int] | Sequence[tuple[str, str]]
) -> Mapping[str, Any]:
    """The JSON answer of ``GET {url}{path}`` with ``query``: a mapping, or pairs for a name that repeats. Raise
    ``TaskStoreError`` for a request that fails or an answer other than 200."""
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    params = httpx.QueryParams(dict(query) if isinstance(query, Mapping) else list(query))
    try:
        response = pooled_http_client().get(f"{url}{path}", params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise TaskStoreError(f"the data service did not answer {path}: {exc}") from exc
    if response.status_code != 200:
        raise TaskStoreError(f"the data service answered {path} with {response.status_code}: {response.text[:200]}")
    answer: Mapping[str, Any] = response.json()
    return answer


class ServiceTaskStoreReads(TaskStoreReads):
    """The reads of the task store ``name`` of ``scenario``, which the data service at ``url`` answers.

    Values: ``url`` is the data service's base URL without a trailing slash, with HTTPS unless its host is loopback or
    one of ``http_hosts`` (``service_url``), ``credentials`` the source of each read's bearer token, and ``scenario`` and ``name`` non-empty
    strings. Each read sends one request with the
    credential of ``scenario``; an answer other than 200, a request that fails, or a source that gives no credential
    raises ``TaskStoreError``.
    Purpose: ``ServiceTaskReads.open`` makes one.
    """

    def __init__(
        self,
        url: str,
        credentials: DataServiceCredentials,
        scenario: str,
        name: str,
        *,
        http_hosts: frozenset[str] = frozenset(),
    ) -> None:
        if not scenario or not name:
            raise ValueError("a task store read names the scenario and the store")
        self.url = service_url(url, "data.url", http_hosts=http_hosts)
        self.credentials = credentials
        self.scenario = scenario
        self.name = name

    def read(self, route: str, **query: str) -> Mapping[str, Any]:
        """The JSON answer of ``GET /reef/scenarios/{scenario}/task-store{route}`` with ``name`` and ``query``."""
        path = f"/reef/scenarios/{quote(self.scenario, safe='')}/task-store{route}"
        return read_json(self.url, self.credentials.credential(self.scenario), path, {"name": self.name, **query})

    def generations_and_tasks(
        self, *, split: SplitName | None = None
    ) -> tuple[tuple[GenerationState, ...], tuple[StoredTask, ...]]:
        answer = self.read("")
        generations = tuple(GenerationState.from_json(state) for state in answer["generations"])
        tasks = (StoredTask.from_json(task) for task in answer["tasks"])
        return generations, tuple(task for task in tasks if split in (None, task.split))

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
        return tuple(self.state_documents(prefix=prefix))

    def state_documents(self, *, prefix: str = "", nested: bool = True) -> Mapping[str, str]:
        documents = self.read("/state-documents", prefix=prefix)["documents"]
        return {key: document for key, document in documents.items() if nested or "/" not in key[len(prefix) :]}


@dataclass(frozen=True)
class DataServiceReads:
    """Where recipe code in control reads a scenario's stores: the data service.

    Values: ``url`` is the service's base URL, kept without surrounding spaces and without a trailing slash: an
    HTTP(S) origin and literal base path (``service_url``), with HTTPS unless its host is loopback or one of
    ``http_hosts``, the hosts that the deployment trusts with plain HTTP (``data.plain-http-hosts``). ``credentials``
    gives the bearer token of each read (``DataServiceCredentials``).

    Operations: ``task_reads(scenario)`` opens the data service's reads of the task stores of ``scenario``.
    Purpose: the service assembly makes one for a deployment that sets ``data.url`` and puts it in the process's
    ``LiveObjects``; the scenario factory gives each scenario's trainers its ``task_reads``.
    """

    url: str
    credentials: DataServiceCredentials
    http_hosts: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.url, str):
            raise ValueError("data.url must be a non-empty URL")
        object.__setattr__(self, "url", service_url(self.url.strip(), "data.url", http_hosts=self.http_hosts))

    def task_reads(self, scenario: str) -> ServiceTaskReads:
        """The data service's reads of the task stores of ``scenario``."""
        return ServiceTaskReads(self.url, self.credentials, scenario, http_hosts=self.http_hosts)

    def sample_listing(self, scenario: str) -> ServiceSampleListing:
        """The data service's listing of the samples of ``scenario``."""
        return ServiceSampleListing(self.url, self.credentials, scenario, http_hosts=self.http_hosts)


class ServiceTaskReads(TaskReads):
    """Opens the reads of the task stores of ``scenario`` that the data service at ``url`` answers, with the
    credentials of ``credentials``.

    Values: as ``ServiceTaskStoreReads``, without ``name``.
    Purpose: ``DataServiceReads.task_reads`` makes one for the trainers of a scenario when the deployment names the
    data service (``data.url``).
    """

    def __init__(
        self,
        url: str,
        credentials: DataServiceCredentials,
        scenario: str,
        *,
        http_hosts: frozenset[str] = frozenset(),
    ) -> None:
        if not scenario:
            raise ValueError("a task read names the scenario")
        self.url = service_url(url, "data.url", http_hosts=http_hosts)
        self.credentials = credentials
        self.scenario = scenario
        self.http_hosts = http_hosts

    def open(self, name: str) -> ServiceTaskStoreReads:
        return ServiceTaskStoreReads(self.url, self.credentials, self.scenario, name, http_hosts=self.http_hosts)


class ServiceSampleListing(SampleListing):
    """The listing of the samples of ``scenario`` that the data service at ``url`` answers, with the credentials of
    ``credentials``.

    Values: as ``ServiceTaskStoreReads``. A request that fails, or an answer other than 200, raises
    ``TaskStoreError``. Purpose: ``DataServiceReads.sample_listing`` makes one for the trainers of a scenario.
    """

    def __init__(
        self,
        url: str,
        credentials: DataServiceCredentials,
        scenario: str,
        *,
        http_hosts: frozenset[str] = frozenset(),
    ) -> None:
        if not scenario:
            raise ValueError("a sample listing names the scenario")
        self.url = service_url(url, "data.url", http_hosts=http_hosts)
        self.credentials = credentials
        self.scenario = scenario

    def listing(
        self, *, after_sequence: int = 0, limit: int = 256, kind: SampleKind | None = None
    ) -> tuple[ListedSample, ...]:
        query: dict[str, str | int] = {"after": after_sequence, "limit": limit}
        if kind is not None:
            query["kind"] = kind
        path = f"/reef/scenarios/{quote(self.scenario, safe='')}/samples"
        page = read_json(self.url, self.credentials.credential(self.scenario), path, query)
        return tuple(ListedSample.from_json(sample) for sample in page["samples"])


__all__ = [
    "READ_TIMEOUT_SECONDS",
    "DataServiceCredentials",
    "DataServiceReads",
    "ServiceSampleListing",
    "ServiceTaskReads",
    "ServiceTaskStoreReads",
    "StaticDataServiceCredentials",
    "read_json",
]
