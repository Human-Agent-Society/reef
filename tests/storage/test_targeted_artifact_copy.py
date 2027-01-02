"""Tests for targeted artifact copy requests and full repair pass compatibility."""

from contextlib import closing, nullcontext
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from reef.core.work.data import ARTIFACT_COPY_KIND, DATA_QUEUE, ArtifactCopyRequest, ItemCount, check_owner
from reef.core.work.queue import NewWork, WorkItem
from reef.data.worker import ArtifactCopy, DataJob, DataWorker
from reef.protocol.base import MessageError
from reef.storage.data.artifact_items import artifact_copy_key, request_artifact_copy
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


def test_artifact_copy_request_round_trip_and_validation() -> None:
    full = ArtifactCopyRequest()
    assert full.to_json() == {}
    assert ArtifactCopyRequest.from_json({}) == full
    assert ArtifactCopyRequest.from_json({"artifact_ids": None}) == full

    targeted = ArtifactCopyRequest(("a1", "a2"))
    assert targeted.to_json() == {"artifact_ids": ["a1", "a2"]}
    assert ArtifactCopyRequest.from_json({"artifact_ids": ["a1", "a2", "a1"]}) == targeted
    assert ArtifactCopyRequest(("a1", "a2", "a1")) == targeted

    with pytest.raises(MessageError):
        ArtifactCopyRequest(())
    with pytest.raises(MessageError):
        ArtifactCopyRequest(("",))
    with pytest.raises(MessageError):
        ArtifactCopyRequest.from_json({"artifact_ids": []})
    with pytest.raises(MessageError):
        ArtifactCopyRequest.from_json({"artifact_ids": [123]})  # type: ignore[list-item]
    with pytest.raises(MessageError):
        ArtifactCopyRequest.from_json({"unexpected": True})


def test_request_artifact_copy_uses_distinct_serial_keys_for_targeted_ids() -> None:
    queue = MagicMock()
    request_artifact_copy(queue, "scen")
    request_artifact_copy(queue, "scen", artifact_ids=("a1",))
    request_artifact_copy(queue, "scen", artifact_ids=("a2",))
    request_artifact_copy(queue, "scen", artifact_ids=("a1", "a2"))

    keys = [call.args[3] for call in queue.request.call_args_list]
    payloads = [call.args[4] for call in queue.request.call_args_list]
    assert keys[0] == f"{ARTIFACT_COPY_KIND}:scen"
    assert payloads[0] == {}
    assert keys[1] != keys[2]
    assert len(set(keys)) == 4
    assert artifact_copy_key("scen", ("a2", "a1")) == artifact_copy_key("scen", ("a1", "a2"))
    assert payloads[1] == {"artifact_ids": ["a1"]}
    assert payloads[2] == {"artifact_ids": ["a2"]}


def test_copy_scenario_artifacts_filters_before_read_many(idle_dispatcher, monkeypatch) -> None:
    rows = [
        {"artifact_id": "a1", "component": "model"},
        {"artifact_id": "a2", "component": "model"},
        {"artifact_id": "a3", "component": "model"},
    ]
    read_calls: list[list[str]] = []
    created_ids: list[str] = []

    class Store:
        def read_many(self, owner: str, item_ids: list[str], *, content: bool = True) -> list:
            assert content is False
            read_calls.append(list(item_ids))
            return []

        def create(self, owner: str, items: list) -> tuple[SimpleNamespace, ...]:
            results = []
            for item in items:
                is_new = item.item_id not in created_ids
                if is_new:
                    created_ids.append(item.item_id)
                results.append(SimpleNamespace(item_id=item.item_id, inserted=is_new))
            return tuple(results)

    class Current:
        components = SimpleNamespace(single=True, components={"model": SimpleNamespace(kind="model")})
        repository = SimpleNamespace(snapshot_uri=lambda ref: f"file:///{ref}/")

        def rows(self):
            return rows

        def resolve_artifact(self, artifact_id: str, component: str):
            return None, SimpleNamespace(ref=artifact_id)

    dispatcher = idle_dispatcher
    job = ArtifactCopy(dispatcher.lifecycle.access, replace(dispatcher.data, store=Store()), None)
    monkeypatch.setattr(dispatcher.storage, "read_settings", lambda scenario: SimpleNamespace(owner="owner"))
    monkeypatch.setattr(dispatcher.lifecycle.access, "artifacts", lambda scenario: nullcontext(Current()))

    # Targeted copy reads and creates only a2.
    assert job.copy("scen", artifact_ids=("a2",)) == 1
    assert read_calls == [["scen/a2"]]
    assert created_ids == ["scen/a2"]

    # Missing target ID exits before calling read_many.
    read_calls.clear()
    created_ids.clear()
    assert job.copy("scen", artifact_ids=("missing",)) == 0
    assert read_calls == []
    assert created_ids == []

    # Legacy empty payload runs full repair pass through ArtifactCopy.run.
    item = WorkItem(
        "data", "c:1", "scen", ARTIFACT_COPY_KIND, {}, state="running", worker_id="w", lease_expires_at=10.0
    )
    assert job.run(item).items == 3
    assert read_calls == [["scen/a1", "scen/a2", "scen/a3"]]
    assert created_ids == ["scen/a1", "scen/a2", "scen/a3"]
    # Second copy where create reports inserted=False must count 0 newly stored items.
    assert job.copy("scen", artifact_ids=("a2",)) == 0


def test_artifact_copy_key_names_its_artifacts_in_an_http_request() -> None:
    from reef.data.tasks import submit_task

    captured: list[tuple[str, str, str, str, dict]] = []

    class FakeQueue:
        def attempts_allowed(self, queue_name: str) -> int:
            return 3

        def request(self, queue_name, scenario, kind, serial_key, payload, *, available_at=None):
            captured.append((queue_name, scenario, kind, serial_key, payload))
            return WorkItem(queue_name, "id:1", scenario, kind, payload, state="queued", serial_key=serial_key)

    fake_queue = FakeQueue()
    status, _ = submit_task(
        fake_queue,  # type: ignore[arg-type]
        "data",
        "control",
        {
            "scenario": "scen",
            "operation": "copy_artifacts",
            "ordering_key": artifact_copy_key("scen", ("a1",)),
            "artifact_ids": ["a1"],
        },
    )
    assert status == 200
    assert captured[-1][3] == artifact_copy_key("scen", ("a1",))

    status_full, _ = submit_task(
        fake_queue,  # type: ignore[arg-type]
        "data",
        "control",
        {"scenario": "scen", "operation": "copy_artifacts"},
    )
    assert status_full == 200
    assert captured[-1][3] == artifact_copy_key("scen")
    assert artifact_copy_key("scen", ("a", "b,c")) != artifact_copy_key("scen", ("a,b", "c"))
    multi_digest = artifact_copy_key("scen", ("a", "b")).rsplit(":", 1)[-1]
    assert artifact_copy_key("scen", ("a", "b")) != artifact_copy_key("scen", (multi_digest,))
    assert artifact_copy_key("scen", ("a1",)) != artifact_copy_key("scen:id:a1")
    assert artifact_copy_key("scen", ("a", "b")) != artifact_copy_key(f"scen:set:{multi_digest}")
    with pytest.raises(ValueError):
        check_owner("scen/id:a1")

    # Dot-segment IDs are percent-encoded; very long IDs stay within the 1024-char HTTP limit.
    from reef.data.wire import check_path_identifier

    dot_key = artifact_copy_key("scen", ("a/../b",))
    check_path_identifier(dot_key, "ordering_key")
    assert "/id:a%2F..%2Fb" in dot_key

    long_id = "x" * 2000
    long_key = artifact_copy_key("scen", (long_id,))
    assert len(long_key) <= 1024
    assert "/id-sha256:" in long_key
    assert long_key != artifact_copy_key("scen")
    assert long_key != artifact_copy_key("scen", ("short",))
    assert long_key != artifact_copy_key("scen", (long_id, "other"))


def test_data_worker_defaults_to_four_slots_and_runs_items_concurrently() -> None:
    barrier = Barrier(2, timeout=5.0)
    entered: list[str] = []

    class ConcurrentJob(DataJob):
        kind = "data_import"

        def run(self, item: WorkItem, checkpoint: object) -> ItemCount:
            entered.append(item.id)
            barrier.wait()
            return ItemCount(1)

    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=10.0)
        worker = DataWorker(queue, (ConcurrentJob(),), worker_id="data-test", poll_seconds=0.01)
        assert worker.slots == 4
        custom = DataWorker(queue, (ConcurrentJob(),), worker_id="data-custom", poll_seconds=0.01, slots=2)
        assert custom.slots == 2
        queue.append(NewWork(DATA_QUEUE, "i1", "s1", "data_import", {}))
        queue.append(NewWork(DATA_QUEUE, "i2", "s2", "data_import", {}))
        worker.start()
        try:
            deadline_tries = 0
            while not all(queue.read(DATA_QUEUE, item_id).final for item_id in ("i1", "i2")):
                deadline_tries += 1
                assert deadline_tries < 500, "data worker did not run two items concurrently"
                import time

                time.sleep(0.01)
        finally:
            worker.stop()
        assert sorted(entered) == ["i1", "i2"]
