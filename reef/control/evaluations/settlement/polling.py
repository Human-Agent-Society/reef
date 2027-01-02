"""Change cursor and settlement deadlines for one evaluation reader thread."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Sequence

from reef.control.evaluations.activation.activations import ActivationRetry, EvaluationActivations
from reef.control.evaluations.progress import (
    settled_state,
)
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    TASK_TEMPLATE_KIND,
    item_position,
)
from reef.core.work.queue import FINAL_STATES, WorkItem
from reef.storage.coordination.work_queue import WorkQueue

#: The seconds between two reads of the queue's changes when nothing changed.
RESULT_POLL_SECONDS = 0.2
#: The seconds after which a settle at the end of a rollout's capacity wait runs again when it failed.
DUE_SETTLE_RETRY_SECONDS = 5.0


class SettlementSchedule:
    """One timer lock guards due settlements and activation retries. Never run a callback under it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.due: dict[tuple[str, str], float] = {}

    def settle_after(self, scenario: str, evaluation_id: str, due_at: float) -> None:
        """Keep the earliest queue-time deadline per evaluation."""
        with self.lock:
            key = (scenario, evaluation_id)
            self.due[key] = min(due_at, self.due.get(key, due_at))

    def apply_due(
        self,
        now: float,
        activations: EvaluationActivations,
        settle: Callable[[str, str], bool],
        retry_seconds: float,
    ) -> dict[tuple[str, str, str], ActivationRetry]:
        """Take both sets of timers together, then settle outside their shared lock."""
        with self.lock:
            due = [key for key, due_at in self.due.items() if due_at <= now]
            for key in due:
                self.due.pop(key)
            retries = activations.pop_due(time.time())
        for scenario, evaluation_id in due:
            if not settle(scenario, evaluation_id):
                self.settle_after(scenario, evaluation_id, now + retry_seconds)
        return retries


class SettlementSteps(ABC):
    """The three steps of settlement that ``ResultReader`` runs on its thread."""

    @abstractmethod
    def settle_changed(self, scenario: str, evaluation_id: str) -> bool:
        """Settle one evaluation, and return whether that ended without a failure."""

    @abstractmethod
    def begin_changed(self, scenario: str, evaluation_id: str) -> bool:
        """Settle one evaluation that has not begun, since a worker may have taken its first work; leave any other as
        it is. Return whether that ended without a failure."""

    @abstractmethod
    def fail_stopped(self, scenarios: tuple[str, ...] | None = None) -> tuple[str, ...]:
        """Fail the evaluations of ``scenarios``, by default of all, whose rollouts the queue lost. Return the
        scenarios that need another scan."""


class SettlementCursor:
    """One reader's queue position and last successfully settled states.

    Restarting the reader replays every item. Lease extensions and progress lines
    that leave the state unchanged require no further settlement.

    A settle decides from the rollouts and templates that ended. An item that was not final and is not final now
    can only show that a worker took the evaluation's first work, so the cursor calls
    ``begin_changed`` for it.
    """

    def __init__(self) -> None:
        self.sequence = 0
        self.settled: OrderedDict[str, tuple[str, int, bool]] = OrderedDict()

    def apply(
        self,
        changes: Sequence[WorkItem],
        steps: SettlementSteps,
        schedule: SettlementSchedule,
        queue: WorkQueue,
        retry_seconds: float,
    ) -> None:
        """Advance over every change, scheduling failures that may never change again."""
        touched: dict[str, tuple[str, bool]] = {}
        states: dict[str, dict[str, tuple[str, int, bool]]] = {}
        for item in changes:
            self.sequence = item.changed_sequence
            if item.kind not in (EVALUATION_ROLLOUT_KIND, TASK_TEMPLATE_KIND):
                continue
            state = settled_state(item)
            before = self.settled.get(item.id)
            if before != state:
                # The ID names the evaluation, as the payload does.
                evaluation_id = item_position(item.id)[0]
                settles = item.final or before is None or before[0] in FINAL_STATES
                touched[evaluation_id] = item.scenario, settles or touched.get(evaluation_id, ("", False))[1]
                states.setdefault(evaluation_id, {})[item.id] = state
        for evaluation_id, (scenario, settles) in touched.items():
            # A final rollout may never change again after the queue cursor advances.
            step = steps.settle_changed if settles else steps.begin_changed
            if step(scenario, evaluation_id):
                for item_id, item_state in states[evaluation_id].items():
                    self.settled[item_id] = item_state
                    self.settled.move_to_end(item_id)
                while len(self.settled) > 100_000:
                    self.settled.popitem(last=False)
            else:
                schedule.settle_after(scenario, evaluation_id, queue.current_time() + retry_seconds)
