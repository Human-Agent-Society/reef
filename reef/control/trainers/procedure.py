"""Publish committed procedure transitions and replay interrupted commands."""

from __future__ import annotations

from collections.abc import Sequence

from reef.control.recipe.interface import (
    ProcessTrajectories,
    PutState,
    RecipeDecision,
    RequestTraining,
    StartEvaluation,
)
from reef.control.recipe.interface.decisions import decision_from_json
from reef.core.values import JsonValue
from reef.storage.coordination.control_lease import ControlLease
from reef.storage.coordination.recipe_commands import RECIPE_COMMAND, RecipeCommandResult
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.tasks import TaskStorage
from reef.storage.sql.scenario.recipe_journal import RecipeJournal, open_journal, read_journal
from reef.storage.sql.scenario.tasks import SQLTaskStore

CALLS = (StartEvaluation, ProcessTrajectories, RequestTraining)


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

    A procedure waits for at most one call. Keep that intent until the next state replaces it.
    On the first tick a restored StepRunner also asks for its current call. Use the saved
    payload once, in place of the reconstructed call. Both have the same durable call ID.
    """

    @classmethod
    def open(
        cls, storage: TaskStorage, name: str, lease: ControlLease, owner: str, epoch: int, digest: str
    ) -> ProcedureTransitions | None:
        journal = open_journal(storage, name, lease, owner, epoch, digest)
        return None if journal is None else cls(journal)

    def __init__(self, journal: RecipeJournal) -> None:
        self.journal = journal
        snapshot = read_journal(journal.store, "snapshot")
        self.version: int = 0 if snapshot is None else snapshot["version"]
        self.same_mount = snapshot is not None and snapshot["recipe_sha256"] == journal.digest
        self.initial_state: JsonValue = None if snapshot is None else snapshot["state"]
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
        if not isinstance(state, dict):
            raise RuntimeError("the mounted procedure did not supply its status")
        changes = {d.key: d.value for d in decisions if isinstance(d, PutState)}
        calls = [d for d in decisions if isinstance(d, CALLS)]
        if len(calls) > 1:
            raise ValueError("a procedure may only start one step at a time")
        pending = calls[0].to_json() if calls else None
        remaining = [d for d in decisions if not isinstance(d, (PutState, *CALLS))]
        # An idempotent run command can produce no new call. Keep the outstanding intent,
        # leaving delivery to the runner's first tick after a restart.
        if (
            self.same_mount
            and (not self.restoring or self.initial_state == state)
            and state.get("status") == "running"
            and state.get("request_id") is None
            and (self.restoring or not calls)
        ):
            saved = read_journal(self.journal.store, "outbox")
            if saved is not None and (pending is None or saved["call_id"] == pending["call_id"]):
                pending = saved
        if calls and pending is not None:
            remaining.append(decision_from_json(pending))
        self.version = self.journal.commit(
            changes=changes, state=state, outbox=pending, item=item, expected_version=self.version
        )
        self.initial_state = None
        self.restoring = False
        self.same_mount = True
        if item is not None:
            self.reply = RecipeCommandResult(
                self.version, result={"scenario": item.scenario, "status": {"procedure": state}}
            )
        return tuple(remaining)
