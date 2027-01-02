"""The hold of a benchmark together with its tasks, which a data store can offer as one operation (``TaskHolds``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from reef.storage.data.items import StoredItem


class TaskHolds(ABC):
    """The writes of a data store that hold tasks in one split (``DataStore.task_holds``)."""

    @abstractmethod
    def hold_tasks(
        self, owner: str, scenario: str, benchmark: str, split: str, item_ids: Sequence[str]
    ) -> tuple[StoredItem, ...]:
        """Make ``scenario`` hold ``benchmark`` in ``split``, and put the tasks ``item_ids`` in it, in one transaction.

        It does what ``ScenarioHolds.hold`` and ``DataStore.join_set`` do, and returns the tasks. A task that
        ``scenario`` uses in another split is a ``ValueError`` (``check_one_split``), and nothing changes then. So of
        two calls that give one task two splits, also in two processes, one is refused.
        """


def check_one_split(used: Mapping[str, frozenset[str]], scenario: str, split: str) -> None:
    """Raise ``ValueError`` when ``scenario`` uses a task in another split than ``split``. ``used`` maps the IDs of the
    tasks to the splits of their uses (``ItemUses.splits``)."""
    for item_id, splits in used.items():
        others = splits - {split}
        if others:
            raise ValueError(
                f"the scenario {scenario!r} uses the task {item_id!r} in the split {min(others)}: "
                f"this request does not also put it in {split}"
            )
