"""A worker hands back the items that a newer Reef wrote, and a worker that knows their keys runs each one once."""

from __future__ import annotations

import logging
from contextlib import closing
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.messages import DeclarativeMessage, declared_fields
from reef.core.work.catalog import QUEUES
from reef.core.work.data import DATA_SYNC_KIND_CONTRACT, DATA_SYNC_QUEUE, DataExportRequest, DataSyncRequest
from reef.core.work.evaluation import EvaluationRollout
from reef.core.work.inference import ServeRequest
from reef.core.work.jobs import CheckPayload, JobCheckPayload, JobPayload
from reef.core.work.queue import NewWork, WorkItem
from reef.execution.workers import NEWER_ITEM_SECONDS, QueueWorker
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

DECLARED = sorted(
    {
        kind.payload
        for queue in QUEUES
        for kind in queue.kinds
        if issubclass(kind.payload, DeclarativeMessage) and declared_fields(kind.payload)
    },
    key=lambda message: message.__name__,
)
KIND = DATA_SYNC_KIND_CONTRACT.kind


class RecordingWorker(QueueWorker):
    """Records the items that it runs. ``knows_all`` makes it a worker of the newer Reef that wrote them."""

    def __init__(self, queue: SQLWorkQueue, name: str, *, knows_all: bool) -> None:
        super().__init__(queue, DATA_SYNC_QUEUE, [KIND], worker_id=name)
        self.knows_all = knows_all
        self.ran: list[str] = []

    def unknown_payload_keys(self, item: WorkItem) -> tuple[str, ...]:
        return () if self.knows_all else super().unknown_payload_keys(item)

    def run_item(self, item, lease_lost):
        self.ran.append(item.id)
        return {}


@pytest.mark.property
@given(st.sampled_from(DECLARED), st.sets(st.text(min_size=1, max_size=12), max_size=3))
@example(EvaluationRollout, {"environment", "seed"})
def test_the_unknown_keys_are_those_that_no_field_reads(message, added):
    known = {field.declaration.json_key for field in declared_fields(message)}
    value = dict.fromkeys([*known, *added, *message.constants])
    assert message.unknown_keys(value) == tuple(sorted(added - known - message.constants.keys() - message.retired))


def test_a_key_inside_a_nested_message_has_a_path() -> None:
    job = dict.fromkeys(field.declaration.json_key for field in declared_fields(JobPayload))
    check = {**JobCheckPayload.constants, "job_id": "j1", "job": {**job, "priority": 1}}
    assert CheckPayload.unknown_keys(check) == ("job.priority",)
    assert CheckPayload.unknown_keys({**check, "job": job}) == ()
    selected = {"owner": "o", "uri": "file:///a", "set": {"kind": "benchmark", "name": "b"}}
    assert DataExportRequest.unknown_keys(selected) == ()
    newer = {**selected, "since": 1, "set": {**selected["set"], "split": "test"}}
    assert DataExportRequest.unknown_keys(newer) == ("since", "set.split")
    assert ServeRequest.unknown_keys({"beside": {"a": {"component": "c", "selection": {}}}}) == ()
    assert ServeRequest.unknown_keys({"beside": {"a": {"component": "c", "share": 0.1}}}) == ("beside.share",)


@pytest.mark.property
@settings(deadline=None, max_examples=60)
@given(
    st.lists(st.booleans(), min_size=1, max_size=3),
    st.lists(st.sampled_from(["old", "new", "wait", "cancel"]), max_size=12),
)
@example([True], ["old", "wait"] * 6)
def test_old_and_new_workers_together_run_each_item_once_and_lose_none(newer, steps):
    """Any order of an old worker, a new one, time and a cancel. An item goes to the old worker far more often than it
    has attempts."""
    now = 100.0
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={DATA_SYNC_QUEUE: 2})
        old = RecordingWorker(queue, "old", knows_all=False)
        new = RecordingWorker(queue, "new", knows_all=True)
        payload = DataSyncRequest("owner").to_json()
        ids = [f"item-{index}" for index in range(len(newer))]
        with patch.object(database, "current_time", side_effect=lambda: now):
            for item_id, is_newer in zip(ids, newer, strict=True):
                added = {"only": ["a"]} if is_newer else {}
                queue.append(NewWork(DATA_SYNC_QUEUE, item_id, "s", KIND, {**payload, **added}))
            for step in [*steps, "wait", *["new"] * len(ids)]:
                if step == "wait":
                    now += NEWER_ITEM_SECONDS
                elif step == "cancel":
                    queue.cancel(DATA_SYNC_QUEUE, ids[0], "cancelled")
                else:
                    (old if step == "old" else new).run_once()
            ran = old.ran + new.ran
            assert len(ran) == len(set(ran))
            assert not {item_id for item_id, is_newer in zip(ids, newer, strict=True) if is_newer} & set(old.ran)
            for item_id in ids:
                item = queue.read(DATA_SYNC_QUEUE, item_id)
                assert item.state == ("finished" if item_id in ran else "failed")
                # Only the cancel ends an item that did not run.
                assert item_id in ran or item.cancelled


def test_old_workers_alone_say_that_they_cannot_run_the_item(caplog) -> None:
    now = 100.0
    with closing(SQLiteCoordinationDatabase(None)) as database, caplog.at_level(logging.WARNING):
        queue = SQLWorkQueue(database, max_attempts={DATA_SYNC_QUEUE: 1})
        worker = RecordingWorker(queue, "old", knows_all=False)
        with patch.object(database, "current_time", side_effect=lambda: now):
            queue.append(NewWork(DATA_SYNC_QUEUE, "i1", "s", KIND, {"owner": "owner", "only": ["a"]}))
            for _ in range(5):
                assert worker.run_once()
                # It does not take the item again at once.
                assert not worker.run_once()
                now += NEWER_ITEM_SECONDS
            item = queue.read(DATA_SYNC_QUEUE, "i1")
    assert item.state == "queued" and item.deferred_attempt_count == 0
    assert "a newer Reef wrote this item" in item.error and "only" in item.error
    assert worker.health_snapshot()["newer_items"] == 1
    assert sum("a newer Reef wrote this item" in record.message for record in caplog.records) == 1


#: Each payload key that a released or earlier Reef wrote. Add the new keys of a payload here, and never remove one: a
#: key that Reef stops reading goes into ``retired`` of its message. Without that, a new worker would hand back the old
#: items as if a newer Reef had written them.
WRITTEN_KEYS = {
    "ArtifactCopyRequest": "artifact_ids",
    "DataImportRequest": "metadata owner set_instances uri",
    "DataSyncRequest": "owner",
    "EvaluationRollout": "agent artifact_id component environment evaluation_id log_probs model owner repeat requires_prepared_templates sandbox scenario selection served serving_config task_digest task_index task_name tree",
    "JobPayload": "backend component data model parameters previous_job_id request sources start train_from_artifact_id",
    "RoundWork": "attempt carry config expires_at history round run_id serving_artifact source start_artifact",
    "ScheduledStop": "served stop_after",
    "ServeArtifactRequest": "component evaluation_id rollout_seed selection serving_config",
    "ServeRequest": "aliases artifact_id beside model redeploy selection serving_config",
}


def test_reef_reads_or_retires_each_payload_key_that_it_ever_wrote() -> None:
    for message in {*DECLARED, ServeRequest}:
        declared = {field.declaration.json_key for field in declared_fields(message)}
        written = set(WRITTEN_KEYS[message.__name__].split())
        assert declared <= written, f"add the new keys of {message.__name__} to WRITTEN_KEYS"
        assert written <= declared | message.retired, f"retire the removed keys of {message.__name__}"
