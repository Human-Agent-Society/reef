"""Apply one procedure command at a time per scenario, including after a Control handoff."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from threading import Event

from reef.core.recipe_commands import RecipeCommandResult
from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMANDS
from reef.core.work.queue import WorkItem
from reef.execution.workers import QueueWorker, WorkerStoppedError
from reef.protocol.base import JsonValue
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue


class CommandTarget(ABC):
    """The active dispatcher, which serializes commands with remounts and trainer cycles."""

    @abstractmethod
    def apply_recipe_command(self, item: WorkItem) -> RecipeCommandResult:
        """Apply or reject this claim, or return the decision of its previous attempt."""


class RecipeCommandWorker(QueueWorker):
    """The active Control process consumes a bounded number of independent scenarios."""

    def __init__(self, queue: WorkQueue, target: CommandTarget, *, worker_id: str) -> None:
        super().__init__(queue, RECIPE_COMMANDS, [RECIPE_COMMAND.kind], worker_id=worker_id, slots=4, poll_seconds=0.5)
        self.target = target

    def begin_stop(self) -> None:
        self.stopped.set()

    def run_item(self, item: WorkItem, lease_lost: Event) -> Mapping[str, JsonValue]:
        if lease_lost.is_set():
            raise WorkLeaseLostError("recipe command claim expired")
        if self.stopped.is_set():
            raise WorkerStoppedError("Control is stopping")
        try:
            return self.target.apply_recipe_command(item).to_json()
        except (ControlLeaseConflictError, WorkerStoppedError) as error:
            self.begin_stop()
            raise WorkerStoppedError(str(error)) from error
