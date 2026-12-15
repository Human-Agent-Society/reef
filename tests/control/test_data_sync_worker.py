"""Control's ``DataSyncWorker`` runs each ``data_sync`` item with the owner of its payload."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing

from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.storage.coordination.work_queue import NewWork
from reef.storage.data.queue import DATA_SYNC_KIND, DATA_SYNC_QUEUE
from reef.storage.data.sync import request_data_sync
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


class RecordedSyncs(ItemSync):
    """Records each sync that the worker asks for: ``(owner, scenarios)``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def sync_items(self, owner: str, scenarios: Iterable[str]) -> None:
        self.calls.append((owner, list(scenarios)))


def test_the_sync_requests_of_two_owners_of_one_scenario_each_run_with_their_owner() -> None:
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        request_data_sync(queue, "acme", "math")
        request_data_sync(queue, "beta", "math")
        # An item that the code queued before the owner was part of the serial key runs as well.
        queue.append(
            NewWork(DATA_SYNC_QUEUE, "data_sync:math:0", "math", DATA_SYNC_KIND, {"owner": "gamma"}, "data_sync:math")
        )
        target = RecordedSyncs()
        worker = DataSyncWorker(queue, target, worker_id="sync-test")
        while worker.run_once():
            pass
        assert sorted(target.calls) == [("acme", ["math"]), ("beta", ["math"]), ("gamma", ["math"])]
        assert [(item.state, item.result) for item in queue.items(DATA_SYNC_QUEUE)] == [("finished", {})] * 3
