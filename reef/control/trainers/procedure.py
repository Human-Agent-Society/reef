"""Publish committed procedure transitions and replay interrupted commands."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import nullcontext
from threading import Lock

from reef.control.recipe.interface import (
    ProcessTrajectories,
    PutState,
    RecipeDecision,
    RequestTraining,
    StartEvaluation,
)
from reef.control.recipe.interface.decisions import decision_from_json
from reef.control.recipe.run_state import RUNS_KEY, RunState, call_id_for
from reef.core.errors import InternalError
from reef.core.recipe_commands import RecipeCommandResult, RecipeRevision
from reef.core.values import JsonValue
from reef.core.work.commands import RECIPE_COMMAND
from reef.storage.coordination.control_lease import ControlLease
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.tasks import TaskStorage
from reef.storage.sql.scenario.recipe_journal import RecipeJournal, open_journal, read_journal
from reef.storage.sql.scenario.tasks import SQLTaskStore

CALLS = (StartEvaluation, ProcessTrajectories, RequestTraining)


class StaleProcedureError(InternalError, RuntimeError):
    """Raised when a replaced or removed scenario instance attempts to commit a procedure transition."""

    def __init__(self, message: str, *, samples_created: int = 0, judged: bool = False) -> None:
        super().__init__(message)
        self.samples_created = samples_created
        self.judged = judged


class ProcedureCommitGuard(ABC):
    """Serializes procedure journal commits with scenario replacement or removal."""

    @property
    @abstractmethod
    def lock(self) -> Lock:
        """The lock held while committing a procedure transition or replacing the scenario."""

    @abstractmethod
    def is_current(self) -> bool:
        """Return whether the bound scenario instance is still the active instance."""


def read_receipt(storage: TaskStorage, name: str, item: WorkItem) -> RecipeCommandResult | None:
    """Resolve a lost acknowledgement in the original namespace, even after an unmount."""
    component = RECIPE_COMMAND.payload_of(item).component
    store = storage.open(name if component is None else f"{component}/{name}")
    if not isinstance(store, SQLTaskStore):
        return None
    previous = read_journal(store, item.id)
    return None if previous is None else RecipeCommandResult.from_json(previous)


class ProcedureTransitions:
    """The journal and revision of one loaded trainer. The trainer serializes all its transitions.

    Keep each outstanding intent until its step ends or the trainer acknowledges the request.
    On the first tick a restored StepRunner also asks for its current call. Use the saved
    payload once, in place of the reconstructed call. Both have the same durable call ID.
    """

    @classmethod
    def open(
        cls,
        storage: TaskStorage,
        name: str,
        lease: ControlLease,
        owner: str,
        epoch: int,
        digest: str,
        *,
        guard: ProcedureCommitGuard | None = None,
    ) -> ProcedureTransitions | None:
        journal = open_journal(storage, name, lease, owner, epoch, digest)
        return None if journal is None else cls(journal, guard=guard)

    def __init__(
        self,
        journal: RecipeJournal,
        *,
        guard: ProcedureCommitGuard | None = None,
    ) -> None:
        self.journal = journal
        self.guard = guard
        document = read_journal(journal.store, "snapshot")
        snapshot = None if document is None else RecipeRevision.from_json(document)
        self.version: int = 0 if snapshot is None else snapshot.version
        self.same_mount = snapshot is not None and snapshot.recipe_sha256 == journal.digest
        self.initial_state: JsonValue = None if snapshot is None else snapshot.state
        self.restoring = True
        self.invalid = False
        self.reply: RecipeCommandResult | None = None

    def persist(
        self,
        state: JsonValue,
        decisions: Sequence[RecipeDecision],
        item: WorkItem | None,
    ) -> tuple[RecipeDecision, ...]:
        """Commit the durable part before delivering any calls outside the trainer."""
        guard = self.guard
        with nullcontext() if guard is None else guard.lock:
            if guard is not None and not guard.is_current():
                raise StaleProcedureError("the scenario instance was replaced before commit")
            if not isinstance(state, dict):
                raise RuntimeError("the mounted procedure did not supply its status")
            changes = {d.key: d.value for d in decisions if isinstance(d, PutState)}
            calls = [d for d in decisions if isinstance(d, CALLS)]
            remaining = [d for d in decisions if not isinstance(d, (PutState, *CALLS))]
            pending: dict[str, JsonValue] | None = None
            if state.get("status") == "running":
                saved = None
                if self.same_mount and (not self.restoring or self.initial_state == state):
                    saved = read_journal(self.journal.store, "outbox")
                if saved is None or "expired" in saved:
                    previous = {}
                elif "calls" in saved:
                    previous = saved["calls"]
                else:
                    previous = {saved["call_id"]: saved}
                # Deliver only newly emitted calls. After a restart use the committed payload for each original ID.
                for call in calls:
                    if not self.restoring or call.call_id not in previous:
                        previous[call.call_id] = call.to_json()
                    remaining.append(decision_from_json(previous[call.call_id]))
                if "next_number" in state:
                    active = {
                        call_id_for(RUNS_KEY, attempt)
                        for attempt in RunState.from_json(state).attempts()
                        if attempt.status == "running" and (attempt.request_id is None or attempt.early_stop_reason)
                    }
                    pending = {"calls": {key: previous[key] for key in active if key in previous}}
                elif calls:
                    pending = previous[calls[0].call_id]
                elif state.get("request_id") is None and saved is not None and "calls" not in saved:
                    pending = saved
            elif state.get("status") == "stopped":
                # A crash between committing expiry and dispatch must not orphan calls. Only replay cancellations.
                expired = [call.to_json() for call in calls if call.deadline == 0]
                if self.restoring and self.same_mount and not expired:
                    saved = read_journal(self.journal.store, "outbox")
                    if saved and "expired" in saved:
                        expired = saved["expired"]
                if expired:
                    pending = {"expired": [*expired]}
                    remaining.extend(decision_from_json(value) for value in expired if value.get("deadline") == 0)
            self.version = self.journal.commit(
                changes=changes, state=state, outbox=pending, item=item, expected_version=self.version
            )
            self.initial_state = None
            self.restoring = False
            self.same_mount = True
            if item is not None:
                self.reply = RecipeCommandResult.applied(self.version, item.scenario, state)
            return tuple(remaining)
