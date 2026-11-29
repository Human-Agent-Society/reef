"""How ``POST /reef/harness/import`` commits a sync of a person's harness files (RFC #1048, harness supplement).

Control commits a sync itself (``reef.control.operations.harness.harness_import``). The harness service writes no snapshot: it adds a
``harness_sync`` item to control's sync queue, and control's ``HarnessSyncWorker`` commits the sync and finishes the
item with its answer. The harness service waits up to ``SYNC_WAIT_SECONDS`` for the item.

An item's payload is the request body (``HarnessSyncRequest``). Its result is ``{"answer": ...}``, the answer of
the sync, or ``{"refused": {"kind", "message"}}`` when control refused the files: ``kind`` is ``conflict`` (HTTP 409),
``not_found`` (404) or ``invalid`` (400) (``HarnessSyncResult``). ``HARNESS_SYNC_CONTRACT`` names these messages.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Self

from reef.artifact.artifact import ArtifactConflictError, ArtifactError, ArtifactNotFoundError
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import HarnessImportAnswer, harness_import
from reef.core.errors import InternalError, ReefError, ScenarioNotFoundError
from reef.core.messages import EmptyMessage, Message, MessageError, read_object, read_optional_object, read_string
from reef.execution.workers import QueueWorker
from reef.storage.coordination.contracts import QueueContract, WorkKind
from reef.storage.coordination.work_queue import JsonValue, WorkItem, WorkQueue

#: The queue of control's harness syncs, and the kind of its items.
HARNESS_SYNC_QUEUE = "harness_sync"
HARNESS_SYNC_KIND = "harness_sync"
#: How long the harness service waits for control to commit an import.
SYNC_WAIT_SECONDS = 30.0
SYNC_POLL_SECONDS = 0.1
#: The kinds of a refused import, by the HTTP status that the harness service answers: 409, 404 and 400.
RefusalKind = Literal["conflict", "not_found", "invalid"]
REFUSAL_KINDS: tuple[RefusalKind, ...] = ("conflict", "not_found", "invalid")
#: The error of a ``base_artifact_id`` that is not a non-empty string, in the words of ``harness_artifact``.
BASE_ARTIFACT_ERROR = "artifact_id must be a non-empty string"


@dataclass(frozen=True)
class HarnessSyncRequest(Message):
    """The payload of a ``harness_sync`` item: a sync of a person's harness files, the body of
    ``POST /reef/harness/import`` as the client sent it.

    The item keeps every key of the body, because the hash in the item's ID covers the whole body.

    JSON keys:

    - ``files`` (object): each file's path under the adapter's render roots, mapped to the file's text (a string).
    - ``base_artifact_id`` (string or null): the non-empty ID of the harness artifact that the client installed. Left
      out when null, except that a null that the client sent stays. Control refuses a sync without it once it found
      the scenario.
    - ``<other key>`` (any JSON type): another key of the body, as the client sent it. It is written but not read.

    Purpose: the harness service's routes parse the body (``from_json``) and its ``QueuedImports`` stores it;
    control's ``HarnessSyncWorker`` reads it and commits it with ``harness_import``. Control's own app
    (``DirectImports``) commits the body without the queue.
    """

    files: dict[str, str]
    base_artifact_id: str | None = None
    extra: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.base_artifact_id == "":
            raise MessageError(BASE_ARTIFACT_ERROR)
        if "files" in self.extra or (
            "base_artifact_id" in self.extra
            and (self.extra["base_artifact_id"] is not None or self.base_artifact_id is not None)
        ):
            raise MessageError("extra holds no files, and a base_artifact_id only as null and without the field")

    def to_json(self) -> dict[str, JsonValue]:
        base: dict[str, JsonValue] = {}
        if self.base_artifact_id is not None:
            base["base_artifact_id"] = self.base_artifact_id
        return {**self.extra, "files": dict(self.files), **base}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        files = value.get("files")
        if not isinstance(files, Mapping) or not all(
            isinstance(path, str) and isinstance(text, str) for path, text in files.items()
        ):
            raise MessageError("files must map each path under the adapter's roots to the file's text")
        base_artifact_id = value.get("base_artifact_id")
        if base_artifact_id is not None and (not isinstance(base_artifact_id, str) or not base_artifact_id):
            raise MessageError(BASE_ARTIFACT_ERROR)
        fields = {"files"} if base_artifact_id is None else {"files", "base_artifact_id"}
        extra = {key: item for key, item in value.items() if key not in fields}
        return cls({str(path): str(text) for path, text in files.items()}, base_artifact_id, extra)


@dataclass(frozen=True)
class ImportRefusal(Message):
    """Why control refused a harness sync: the ``refused`` object of a ``HarnessSyncResult``.

    JSON keys:

    - ``kind`` (string): ``"conflict"`` (the active tree and the files both changed one file; HTTP 409),
      ``"not_found"`` (no such scenario, harness component or artifact; 404) or ``"invalid"`` (the files or the
      scenario refuse the sync; 400).
    - ``message`` (string): the error, for the person.

    Purpose: control's ``HarnessSyncWorker`` stores it in a ``HarnessSyncResult``; the harness service's
    ``import_answer`` reads it and raises its error.
    """

    kind: RefusalKind
    message: str

    def __post_init__(self) -> None:
        if self.kind not in REFUSAL_KINDS:
            raise MessageError(f"kind is one of {', '.join(REFUSAL_KINDS)}")

    def to_json(self) -> dict[str, JsonValue]:
        return {"kind": self.kind, "message": self.message}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        kind = next((name for name in REFUSAL_KINDS if name == value.get("kind")), None)
        if kind is None:
            raise MessageError(f"kind is one of {', '.join(REFUSAL_KINDS)}")
        return cls(kind, read_string(value, "message"))


@dataclass(frozen=True)
class HarnessSyncResult(Message):
    """The result of a ``harness_sync`` item: control's answer to the sync, or why it refused the sync.

    Exactly one of ``answer`` and ``refused`` is present. A reader that finds ``refused`` not null ignores ``answer``.

    JSON keys:

    - ``answer`` (object, a ``HarnessImportAnswer``): present when control committed the sync; the answer of the sync.
    - ``refused`` (object, an ``ImportRefusal``): present when control refused the sync; why it refused.

    Purpose: control's ``HarnessSyncWorker`` stores it; the harness service's ``import_answer`` reads it.
    """

    outcome: HarnessImportAnswer | ImportRefusal

    def to_json(self) -> dict[str, JsonValue]:
        if isinstance(self.outcome, ImportRefusal):
            return {"refused": self.outcome.to_json()}
        return {"answer": self.outcome.to_json()}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        refused = read_optional_object(value, "refused")
        if refused is not None:
            return cls(ImportRefusal.from_json(refused))
        return cls(HarnessImportAnswer.from_json(read_object(value, "answer")))


#: A ``harness_sync`` item. Its ID is ``harness_sync:<sha256 of the scenario and the payload>``, with ``:<n>`` after
#: it for the n-th item of the same sync.
HARNESS_SYNC_KIND_CONTRACT = WorkKind(
    HARNESS_SYNC_KIND,
    "Commit a sync of a person's harness files onto the active harness of the item's scenario, and answer the "
    "harness service.",
    HarnessSyncRequest,
    HarnessSyncResult,
    EmptyMessage,
)
#: The queue of control's harness syncs.
HARNESS_SYNC_CONTRACT = QueueContract(
    HARNESS_SYNC_QUEUE,
    "The harness syncs that the harness service asks control to commit, for POST /reef/harness/import.",
    ("harness",),
    ("control",),
    (HARNESS_SYNC_KIND_CONTRACT,),
)


class HarnessImportPendingError(ArtifactError):
    """Control did not commit an import within ``SYNC_WAIT_SECONDS``: no control instance runs, or it is busy.

    The import stays queued, and control commits it when it takes the item; a retry of the same files waits for
    the same item. Purpose: ``QueuedImports`` raises it; the service answers 503.
    """


class HarnessImports(ABC):
    """How a harness app commits ``POST /reef/harness/import``.

    Values: ``import_files(scenario_name, request)`` commits the sync of the person's files in ``request`` for the
    scenario ``scenario_name`` and returns its answer (``harness_import``), or raises the error of a refused
    import: ``ArtifactConflictError``, ``ArtifactNotFoundError`` or ``ValueError``.

    Purpose: control's app uses ``DirectImports``; the harness service's app uses ``QueuedImports``.
    """

    @abstractmethod
    def import_files(self, scenario_name: str, request: HarnessSyncRequest) -> HarnessImportAnswer: ...


class DirectImports(HarnessImports):
    """Commits each import in this process, which runs control."""

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.dispatcher = dispatcher

    def import_files(self, scenario_name: str, request: HarnessSyncRequest) -> HarnessImportAnswer:
        return harness_import(self.dispatcher, scenario_name, request.files, request.base_artifact_id)


class QueuedImports(HarnessImports):
    """Adds each import to control's sync queue and waits for control's answer.

    Values: ``queue`` is the deployment's work queue. An item's ID is a hash of its scenario and payload, with
    ``:<n>`` after it for the ``n``-th item of the same import: a retry of an import whose item is not final waits
    for that item, and an import whose earlier items all ended gets a new one. ``HarnessImportPendingError`` when
    control does not answer within ``SYNC_WAIT_SECONDS``.
    """

    def __init__(self, queue: WorkQueue) -> None:
        self.queue = queue

    def import_files(self, scenario_name: str, request: HarnessSyncRequest) -> HarnessImportAnswer:
        # The route checked the files; control checks the scenario when it takes the item.
        work = request.to_json()
        encoded = json.dumps({"scenario": scenario_name, "payload": work}, sort_keys=True, separators=(",", ":"))
        base_id = f"{HARNESS_SYNC_KIND}:{hashlib.sha256(encoded.encode()).hexdigest()}"
        item_id, number = base_id, 1
        # An item that ended answered an earlier import: the active tree may have moved since, so it is not reused.
        while (earlier := self.queue.read(HARNESS_SYNC_QUEUE, item_id)) is not None and earlier.final:
            number += 1
            item_id = f"{base_id}:{number}"
        self.queue.append(
            HARNESS_SYNC_KIND_CONTRACT.new_work(HARNESS_SYNC_QUEUE, item_id, scenario_name, HARNESS_SYNC_KIND, request)
        )
        deadline = time.monotonic() + SYNC_WAIT_SECONDS
        while True:
            item = self.queue.read(HARNESS_SYNC_QUEUE, item_id)
            if item is not None and item.final:
                return import_answer(item)
            if time.monotonic() >= deadline:
                raise HarnessImportPendingError(
                    f"control did not commit the import of scenario {scenario_name!r} within {SYNC_WAIT_SECONDS:.0f} s; "
                    "send it again to wait for it"
                )
            time.sleep(SYNC_POLL_SECONDS)


def import_answer(item: WorkItem) -> HarnessImportAnswer:
    """The answer of the final ``harness_sync`` item ``item``, or the error of the import that control refused.

    ``ArtifactError`` (HTTP 503) for an item that failed, because control could not run it, and for a result that
    is not a ``HarnessSyncResult``.
    """
    try:
        result = None if item.state == "failed" else HARNESS_SYNC_KIND_CONTRACT.result_of(item)
    except MessageError as exc:
        raise ArtifactError(f"control's import result holds no answer: {exc}") from exc
    if result is None:
        raise ArtifactError(f"control could not commit the import: {item.error}")
    outcome = result.outcome
    if isinstance(outcome, HarnessImportAnswer):
        return outcome
    if outcome.kind == "conflict":
        raise ArtifactConflictError(outcome.message)
    if outcome.kind == "not_found":
        raise ArtifactNotFoundError(outcome.message)
    raise ValueError(outcome.message)


class HarnessSyncWorker(QueueWorker):
    """Control's worker of the ``harness_sync`` items: it commits each import with ``harness_import``.

    Values: as ``QueueWorker``, on ``HARNESS_SYNC_QUEUE``; ``dispatcher`` runs control. A refused import
    finishes its item with ``{"refused": ...}``, so the harness service answers with its error; an artifact store
    failure fails the attempt, which a later attempt retries.

    Purpose: the assembly of a process that runs control starts one.
    """

    def __init__(self, queue: WorkQueue, dispatcher: Dispatcher, *, worker_id: str, poll_seconds: float = 0.2) -> None:
        super().__init__(
            queue, HARNESS_SYNC_QUEUE, [HARNESS_SYNC_KIND], worker_id=worker_id, poll_seconds=poll_seconds
        )
        self.dispatcher = dispatcher

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        try:
            # A payload that is not a request (``MessageError``, a ``ValueError``) is refused as invalid.
            request = HARNESS_SYNC_KIND_CONTRACT.payload_of(item)
            answer = harness_import(self.dispatcher, item.scenario, request.files, request.base_artifact_id)
        except ArtifactConflictError as exc:
            return HarnessSyncResult(ImportRefusal("conflict", str(exc))).to_json()
        except (ArtifactNotFoundError, ScenarioNotFoundError) as exc:
            return HarnessSyncResult(ImportRefusal("not_found", str(exc))).to_json()
        except (ArtifactError, InternalError):
            # The artifact store or Reef itself failed: a retry of the same import can pass.
            raise
        except (ReefError, ValueError) as exc:
            # The files or the scenario refuse the import, such as a tree that the trainer cannot start from.
            return HarnessSyncResult(ImportRefusal("invalid", str(exc))).to_json()
        return HarnessSyncResult(answer).to_json()


__all__ = [
    "HARNESS_SYNC_CONTRACT",
    "HARNESS_SYNC_KIND",
    "HARNESS_SYNC_KIND_CONTRACT",
    "HARNESS_SYNC_QUEUE",
    "SYNC_WAIT_SECONDS",
    "DirectImports",
    "HarnessImportPendingError",
    "HarnessImports",
    "HarnessSyncRequest",
    "HarnessSyncResult",
    "HarnessSyncWorker",
    "ImportRefusal",
    "QueuedImports",
    "import_answer",
]
