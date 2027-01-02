"""The holds of tasks in one split by the SQL data store."""

from __future__ import annotations

from collections.abc import Sequence

from reef.core.work.data import check_owner
from reef.storage.data.items import StoredItem
from reef.storage.data.metadata import ListChange
from reef.storage.data.sets import SET_KEYS, check_hold
from reef.storage.data.task_holds import TaskHolds, check_one_split
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.sets import HOLDS_LOCK
from reef.storage.sql.data.writes import ItemWrites


class SQLTaskHolds(TaskHolds):
    """The ``TaskHolds`` of a SQL data store. ``item_writes`` writes the sets and the uses of the tasks."""

    def __init__(self, database: SQLDataDatabase, item_writes: ItemWrites) -> None:
        self.database = database
        self.item_writes = item_writes

    def hold_tasks(
        self, owner: str, scenario: str, benchmark: str, split: str, item_ids: Sequence[str]
    ) -> tuple[StoredItem, ...]:
        check_owner(owner)
        check_hold(scenario, "benchmark", benchmark, split)
        item_sets = self.item_writes.item_sets
        with self.database.transaction() as connection:
            # Each change of a use has the lock of its scenario, so the splits that this reads stay until it commits.
            # All scenarios that the tasks' new set wakes are locked in one call, as ``patch_items`` does.
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            holders = item_sets.holds_of(connection, owner, {"benchmark": [benchmark]})
            held_by = {holder for held in holders.values() for holder, _ in held}
            self.database.lock_scenarios(connection, owner, held_by | {scenario})
            check_one_split(
                self.item_writes.item_uses.splits_in(connection, owner, scenario, item_ids), scenario, split
            )
            collections = item_sets.collections_of(connection, owner)
            item_sets.hold_in(connection, owner, scenario, "benchmark", benchmark, split, collections)
            joined = {SET_KEYS["benchmark"]: ListChange(added=(benchmark,))}
            return self.item_writes.update_lists(owner, item_ids, joined, connection=connection)
