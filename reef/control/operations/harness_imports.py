"""How ``POST /reef/harness/import`` commits a sync of a person's harness files (RFC #1048, harness supplement).

Control commits a sync itself (``reef.control.operations.harness.harness_import``). The harness service writes no snapshot: it adds a
``harness_sync`` item to control's sync queue, and control's ``HarnessSyncWorker`` commits the sync and finishes the
item with its answer. The harness service waits up to ``SYNC_WAIT_SECONDS`` for the item.

An item's payload is the request body (``HarnessSyncRequest``). Its result is ``{"answer": ...}``, the answer of
the sync, or ``{"refused": {"kind", "message"}}`` when control refused the files: ``kind`` is ``conflict`` (HTTP 409),
``scenario_not_found`` or ``not_found`` (404), or ``invalid`` (400) (``HarnessSyncResult``). ``HARNESS_SYNC_CONTRACT``
names these messages.
"""

from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping

from reef.artifact.artifact import ArtifactConflictError, ArtifactError, ArtifactNotFoundError
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_import
from reef.control.operations.item_ends import ItemEnds
from reef.core.errors import InternalError, ScenarioCapacityFullError, ScenarioNotFoundError, ServiceUnavailableError
from reef.core.work.harness import (
    HARNESS_SYNC_KIND,
    HARNESS_SYNC_KIND_CONTRACT,
    HARNESS_SYNC_QUEUE,
    HarnessImportAnswer,
    HarnessSyncRequest,
    HarnessSyncResult,
    ImportRefusal,
)
from reef.core.work.queue import WorkItem
from reef.execution.workers import ItemDeferredError, QueueWorker
from reef.protocol.base import JsonValue, MessageError, ReefError
from reef.storage.coordination.work_queue import WorkQueue

#: How long the harness service waits for control to commit an import.
SYNC_WAIT_SECONDS = 30.0


class HarnessImportPendingError(ArtifactError):
    """Control did not commit an import within ``SYNC_WAIT_SECONDS``: no control instance runs, or it is busy.

    The import stays queued, and control commits it when it takes the item; a retry of the same files waits for
    the same item. Purpose: ``QueuedImports`` raises it; the service answers 503.

    Its code is ``harness_import_pending``, and it is retryable.
    """

    code = "harness_import_pending"


class HarnessImports(ABC):
    """How a harness app commits ``POST /reef/harness/import``.

    Values: ``import_files(scenario_name, request)`` commits the sync of the person's files in ``request`` for the
    scenario ``scenario_name`` and returns its answer (``harness_import``), or raises the error of a refused
    import: ``ArtifactConflictError``, ``ScenarioNotFoundError``, ``ArtifactNotFoundError`` or ``ValueError``.

    Purpose: control's app uses ``DirectImports``; the harness service's app uses ``QueuedImports``.
    """

    @abstractmethod
    async def import_files(self, scenario_name: str, request: HarnessSyncRequest) -> HarnessImportAnswer: ...


class DirectImports(HarnessImports):
    """Commits each import in this process, which runs control."""

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.dispatcher = dispatcher

    async def import_files(self, scenario_name: str, request: HarnessSyncRequest) -> HarnessImportAnswer:
        return await asyncio.to_thread(
            harness_import, self.dispatcher, scenario_name, request.files, request.base_artifact_id
        )


class QueuedImports(HarnessImports):
    """Adds each import to control's sync queue and waits for control's answer.

    Values: ``queue`` is the deployment's work queue. An item's ID is a hash of its scenario and payload, with
    ``:<n>`` after it for the ``n``-th item of the same import: a retry of an import whose item is not final waits
    for that item, and an import whose earlier items all ended gets a new one. ``HarnessImportPendingError`` when
    control does not answer within ``SYNC_WAIT_SECONDS``.
    """

    def __init__(self, queue: WorkQueue) -> None:
        self.queue = queue
        self.ends = ItemEnds(queue, HARNESS_SYNC_QUEUE)

    async def import_files(self, scenario_name: str, request: HarnessSyncRequest) -> HarnessImportAnswer:
        item_id = await asyncio.to_thread(self.queue_import, scenario_name, request)
        item = (await self.ends.wait([item_id], SYNC_WAIT_SECONDS)).get(item_id)
        if item is None:
            raise HarnessImportPendingError(
                f"control did not commit the import of scenario {scenario_name!r} within {SYNC_WAIT_SECONDS:.0f} s; "
                "send it again to wait for it"
            )
        return import_answer(item)

    def queue_import(self, scenario_name: str, request: HarnessSyncRequest) -> str:
        """Add the import to control's queue, unless an item of it has not ended; return the item's ID."""
        # The route checked the files; control checks the scenario when it takes the item.
        base_id = request.base_id(scenario_name)
        item_id, number = base_id, 1
        # An item that ended answered an earlier import: the active tree may have moved since, so it is not reused.
        while (earlier := self.queue.read(HARNESS_SYNC_QUEUE, item_id)) is not None and earlier.final:
            number += 1
            item_id = f"{base_id}:{number}"
        self.queue.append(
            HARNESS_SYNC_KIND_CONTRACT.new_work(HARNESS_SYNC_QUEUE, item_id, scenario_name, HARNESS_SYNC_KIND, request)
        )
        return item_id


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
    if outcome.kind == "scenario_not_found":
        raise ScenarioNotFoundError(outcome.message)
    if outcome.kind == "not_found":
        raise ArtifactNotFoundError(outcome.message)
    raise ValueError(outcome.message)


class HarnessSyncWorker(QueueWorker):
    """Control's worker of the ``harness_sync`` items: it commits each import with ``harness_import``.

    Values: as ``QueueWorker``, on ``HARNESS_SYNC_QUEUE``; ``dispatcher`` runs control. A refused import
    finishes its item with ``{"refused": ...}``, so the harness service answers with its error; an artifact store
    failure, or an unavailable service that the import needs, fails the attempt, which a later attempt retries. An
    import that finds no free load slot waits in the queue, and its attempt does not count.

    Purpose: the assembly of a process that runs control starts one.
    """

    #: A person waits for the import, so it looks for a free load slot often.
    first_deferral_seconds = 1.0
    max_deferral_seconds = 30.0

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
        except ScenarioNotFoundError as exc:
            return HarnessSyncResult(ImportRefusal("scenario_not_found", str(exc))).to_json()
        except ArtifactNotFoundError as exc:
            return HarnessSyncResult(ImportRefusal("not_found", str(exc))).to_json()
        except ScenarioCapacityFullError as exc:
            # ``reef.max-loaded-scenarios`` leaves no slot now, and a training job can hold one for hours.
            raise ItemDeferredError(f"waiting for a free load slot: {exc}") from exc
        except (ArtifactError, InternalError, ServiceUnavailableError):
            # The artifact store, a service that the import needs or Reef itself failed: a retry can pass.
            raise
        except (ReefError, ValueError) as exc:
            # The files or the scenario refuse the import, such as a tree that the trainer cannot start from.
            return HarnessSyncResult(ImportRefusal("invalid", str(exc))).to_json()
        return HarnessSyncResult(answer).to_json()


__all__ = [
    "SYNC_WAIT_SECONDS",
    "DirectImports",
    "HarnessImportPendingError",
    "HarnessImports",
    "HarnessSyncWorker",
    "QueuedImports",
    "import_answer",
]
