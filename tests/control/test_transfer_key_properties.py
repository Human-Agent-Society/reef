"""Counterexample search over the life of keyed exports: repeats, lost workers, restarts and retention (RFC #2674)."""

from __future__ import annotations

import json
import tarfile
import tempfile
import time
from contextlib import closing
from pathlib import Path

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from reef.control.data_access import DataAccess
from reef.control.operations.data_transfer import ArchiveWriters, start_transfer, transfer_status
from reef.core.errors import RequestStatusError
from reef.core.work.data import DATA_EXPORT_KIND, DATA_QUEUE
from reef.core.work.queue import WorkItem
from reef.data.worker import DataExport
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from tests.support.queue_transport import expire_lease

pytestmark = pytest.mark.property

KEYS = st.sampled_from(("one", "two"))
#: Two request bodies without their URI: the first trajectory, and every trajectory.
SELECTIONS: dict[str, dict[str, object]] = {"first": {"ids": ["t1"]}, "all": {"kind": "trajectory"}}


class KeyedExports(RuleBasedStateMachine):
    """Two keys and two selections share one destination. Each step of a worker can interleave with every other step,
    so a worker that lost its lease can still write, also after retention deleted its item."""

    def __init__(self) -> None:
        super().__init__()
        self.directory = tempfile.TemporaryDirectory(prefix="reef-keyed-exports-")
        self.work = Path(self.directory.name)
        self.target = self.work / "export.tar.gz"
        self.store = SQLiteDataStore(self.work / "data", LocalTaskFileStore(self.work / "tasks"))
        #: The model: the selection of each key that the queue still holds.
        self.kept: dict[str, str] = {}
        self.ids: dict[str, str] = {}
        self.claims: list[WorkItem] = []
        self.written: dict[int, dict[str, int]] = {}
        self.stored = 0
        self.open()

    def open(self) -> None:
        self.database = SQLiteCoordinationDatabase(self.work / "queue")
        self.queue = SQLWorkQueue(self.database, lease_seconds=60, max_attempts={DATA_QUEUE: 2})
        self.data = DataAccess(self.store, self.queue, None)

    @initialize()
    def first_items(self) -> None:
        self.store_item()
        self.store_item()

    @rule()
    def store_item(self) -> None:
        self.stored += 1
        name = f"t{self.stored}"
        content = {
            "schema_version": "ATIF-v1.4",
            "session_id": name,
            "agent": {"name": "a", "version": "1"},
            "steps": [{"step_id": 1, "source": "user", "message": name}],
        }
        self.store.create("acme", [NewItem(name, content, {"kind": "trajectory"})])

    @rule(key=KEYS, selection=st.sampled_from(sorted(SELECTIONS)))
    def start(self, key: str, selection: str) -> None:
        body = {"uri": self.target.as_uri(), **SELECTIONS[selection]}
        if self.kept.get(key, selection) != selection:
            with pytest.raises(RequestStatusError, match="already started another export"):
                start_transfer(self.data, "acme", "exports", body, key=key)
            return
        before = transfer_status(self.data, "acme", "exports", self.ids[key]) if key in self.kept else None
        answer = start_transfer(self.data, "acme", "exports", body, key=key)
        assert answer["request"] == body
        assert answer == before if before is not None else answer["state"] == "queued"
        assert self.ids.setdefault(key, str(answer["id"])) == answer["id"]
        self.kept[key] = selection

    @rule()
    def take(self) -> None:
        claim = self.queue.take(DATA_QUEUE, f"worker-{len(self.claims)}", [DATA_EXPORT_KIND])
        if claim is not None:
            self.claims.append(claim)

    @precondition(lambda self: self.claims)
    @rule(choice=st.integers(0, 7), report=st.booleans())
    def run_a_claim(self, choice: int, report: bool) -> None:
        """Run a claim, current or lost, and end before the report, as a killed worker does, unless ``report``."""
        self.run_export(self.claims[choice % len(self.claims)], report)

    @rule()
    def serve(self) -> None:
        """An undisturbed worker. Random steps alone seldom end an export, and retention deletes only ended ones."""
        taken = len(self.claims)
        self.take()
        for claim in self.claims[taken:]:
            self.run_export(claim, True)

    def run_export(self, claim: WorkItem, report: bool) -> None:
        before = self.target.read_bytes() if self.target.exists() else None
        try:
            result = DataExport(self.data, ArchiveWriters()).run(claim).to_json()
        except FileExistsError as error:
            assert before is not None and claim.created_sequence not in self.written
            failure, result = str(error), None
        else:
            if before is None:
                self.written[claim.created_sequence] = result
            assert self.written == {claim.created_sequence: result}
        assert before is None or self.target.read_bytes() == before
        if report:
            try:
                if result is None:
                    self.queue.fail(DATA_QUEUE, claim.id, claim.worker_id, failure, retryable=True, claim=claim)
                else:
                    self.queue.finish(DATA_QUEUE, claim.id, claim.worker_id, result, claim=claim)
            except WorkLeaseLostError:
                pass

    @rule()
    def lose_workers(self) -> None:
        for item in self.queue.items(DATA_QUEUE):
            if item.worker_id is not None and item.lease_expires_at is not None:
                expire_lease(self.queue, item)
        self.queue.maintenance.requeue_expired()

    @rule()
    def delete_ended(self) -> None:
        self.queue.maintenance.delete_final(finished_before=time.time() + 1)
        left = {item.id for item in self.queue.items(DATA_QUEUE)}
        self.kept = {key: selection for key, selection in self.kept.items() if self.ids[key] in left}

    @rule()
    def restart(self) -> None:
        self.database.close()
        self.open()

    @invariant()
    def a_finished_export_describes_its_own_archive(self) -> None:
        items = self.queue.items(DATA_QUEUE)
        assert sorted(item.id for item in items) == sorted(self.ids[key] for key in self.kept)
        for item in items:
            if item.state != "finished":
                continue
            with tarfile.open(self.target) as tar:
                manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
            exported = [entry["id"] for entry in manifest]
            assert exported == ["t1"] if "ids" in item.payload else exported[:2] == ["t1", "t2"]
            assert item.result == {"items": len(manifest), "bytes": self.target.stat().st_size}

    def teardown(self) -> None:
        with closing(self.database):
            self.directory.cleanup()


TestKeyedExports = KeyedExports.TestCase
TestKeyedExports.settings = settings(max_examples=100, stateful_step_count=25, deadline=None)
