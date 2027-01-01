"""Regression tests for flat-memory data and evaluation trajectory exports (#3209, #3185)."""

from __future__ import annotations

import gc
import json
import tarfile
import weakref
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

from typing import Any, cast

import pytest
from tests.support.harbor_tasks import task_for

from reef.control.data_access import DataAccess
from reef.control.evaluation_reads import EvaluationReads
from reef.control.operations import data_transfer
from reef.control.operations.data_transfer import ArchiveWriters, run_export
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.evaluation.policy import PolicyModel
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.data import MAX_QUERY_LIMIT, DataExportRequest, ExportSet
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout
from reef.core.work.queue import NewWork
from reef.storage.data.items import NewItem, StoredItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.segments import LocalSegmentStore
from reef.storage.scenario.evaluations import EvaluationSource
from reef.storage.scenario.record_items import evaluation_call_item
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore


def trajectory_doc(session_id: str, marker: str) -> dict[str, object]:
    """Minimal ATIF trajectory document with a distinct marker."""
    return {
        "schema_version": "ATIF-v1.4",
        "session_id": session_id,
        "agent": {"name": "a"},
        "steps": [{"step_id": 1, "message": marker}],
    }


def chat_call(task_index: int, repeat: int, attempt: int, index: int, prompt: str, reply: str) -> EvaluationCall:
    """A kept HTTP 200 chat call for one evaluation rollout."""
    summary = EvaluationCallSummary(
        task_index, repeat, attempt, index, "/v1/chat/completions", 200, 10.0 * attempt + index, 0.5, None, None,
        "stop", 0,
    )  # fmt: skip
    return EvaluationCall(
        summary,
        {"model": "m", "messages": [{"role": "user", "content": prompt}]},
        {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]},
    )


class RecordingAccess:
    """Minimal ``DataAccess`` stand-in exposing only ``require_store`` for ``run_export``."""

    def __init__(self, store: SQLiteDataStore) -> None:
        self.store = store

    def require_store(self) -> SQLiteDataStore:
        return self.store


class ArchiveCapture:
    """Minimal ``ArchiveWriters`` stand-in that records the written tar.gz bytes in memory."""

    def __init__(self, target: Path) -> None:
        self.target = target

    def write(self, uri: str, archive: Path) -> None:
        self.target.write_bytes(archive.read_bytes())

    def write_export(self, uri: str, archive: Path) -> None:
        self.write(uri, archive)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "expected_ids"),
    [
        ("trajectory_set", ["t0", "t1", "t2", "t3", "t4"]),
        ("benchmark", ["task-0", "task-1", "task-2", "task-3", "task-4"]),
        ("kind", ["t0", "t1", "t2", "t3", "t4", "t-other"]),
    ],
)
def test_run_export_by_set_and_filter_pages_with_export_read_items_and_drops_each_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, expected_ids: list[str]
) -> None:
    monkeypatch.setattr(data_transfer, "EXPORT_READ_ITEMS", 2)
    task_root = tmp_path / "tasks"
    target = tmp_path / "export.tar.gz"
    with closing(
        SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(tmp_path / "t"), LocalSegmentStore(tmp_path / "s"))
    ) as store:
        store.create(
            "acme",
            [
                NewItem(
                    f"t{n}", trajectory_doc(f"t{n}", f"m-{n}"), {"kind": "trajectory", "trajectory_sets": ["day-1"]}
                )
                for n in range(5)
            ]
            + [
                NewItem(
                    "t-other",
                    trajectory_doc("t-other", "other"),
                    {"kind": "trajectory", "trajectory_sets": ["day-2"]},
                )
            ],
        )
        store.create(
            "acme",
            [
                NewItem(
                    f"task-{n}",
                    write_harbor_task(task_for(f"task-{n}", "r1", 9000 + n), task_root),
                    {"kind": "task", "benchmarks": ["bench-1"]},
                )
                for n in range(5)
            ]
            + [
                NewItem(
                    "task-other",
                    write_harbor_task(task_for("task-other", "r1", 9010), task_root),
                    {"kind": "task", "benchmarks": ["bench-2"]},
                )
            ],
        )
        store.create(
            "globex",
            [
                NewItem("g0", trajectory_doc("g0", "g"), {"kind": "trajectory", "trajectory_sets": ["day-1"]}),
            ],
        )

        queries: list[tuple[int, int]] = []
        earlier: list[weakref.ref[StoredItem]] = []
        held: list[int] = []
        original_query = store.query

        def spy_query(owner, item_filter, *, after=0, limit=1000, content=True, before=None):
            gc.collect()
            held.append(sum(reference() is not None for reference in earlier))
            queries.append((after, limit))
            found = original_query(owner, item_filter, after=after, limit=limit, content=content, before=before)
            earlier.extend(weakref.ref(item) for item in found)
            return found

        monkeypatch.setattr(store, "query", spy_query)
        selection: dict[str, Any]
        if mode == "trajectory_set":
            selection = {"set": ExportSet("trajectory_set", "day-1")}
        elif mode == "benchmark":
            selection = {"set": ExportSet("benchmark", "bench-1")}
        elif mode == "kind":
            selection = {"kind": "trajectory"}
        else:
            selection = {}
        request = DataExportRequest("acme", target.as_uri(), **selection)
        result = run_export(
            cast(DataAccess, RecordingAccess(store)), cast(ArchiveWriters, ArchiveCapture(target)), request
        )

    assert result.items == len(expected_ids)
    # Every query uses EXPORT_READ_ITEMS (2) with a strictly increasing cursor and drops prior pages (keeping at most
    # the single item currently held by the caller loop).
    assert all(limit == 2 for _, limit in queries)
    assert [after for after, _ in queries] == sorted(after for after, _ in queries)
    assert len({after for after, _ in queries}) == len(queries)
    assert held == [0] + [1] * (len(queries) - 1)

    with tarfile.open(target) as tar:
        manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
        assert [entry["id"] for entry in manifest] == expected_ids
        for entry in manifest:
            if entry["kind"] == "task":
                assert f"{entry['path']}/task.toml" in tar.getnames()
            else:
                expected_marker = "other" if entry["id"] == "t-other" else f"m-{entry['id'][1:]}"
                assert json.loads(tar.extractfile(entry["path"]).read()) == trajectory_doc(
                    entry["id"], expected_marker
                )


@pytest.mark.unit
def test_run_export_unfiltered_lists_without_content_and_reads_many_in_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_transfer, "EXPORT_READ_ITEMS", 2)
    task_root = tmp_path / "tasks"
    default_target = tmp_path / "export-default.tar.gz"
    paged_target = tmp_path / "export-paged.tar.gz"
    all_ids = ["t0", "t1", "t2", "t3", "t4", "t-other", "task-0", "task-1", "task-2", "task-3", "task-4", "task-other"]
    with closing(
        SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(tmp_path / "t"), LocalSegmentStore(tmp_path / "s"))
    ) as store:
        store.create(
            "acme",
            [
                NewItem(
                    f"t{n}", trajectory_doc(f"t{n}", f"m-{n}"), {"kind": "trajectory", "trajectory_sets": ["day-1"]}
                )
                for n in range(5)
            ]
            + [
                NewItem(
                    "t-other",
                    trajectory_doc("t-other", "other"),
                    {"kind": "trajectory", "trajectory_sets": ["day-2"]},
                )
            ],
        )
        store.create(
            "acme",
            [
                NewItem(
                    f"task-{n}",
                    write_harbor_task(task_for(f"task-{n}", "r1", 9000 + n), task_root),
                    {"kind": "task", "benchmarks": ["bench-1"]},
                )
                for n in range(5)
            ]
            + [
                NewItem(
                    "task-other",
                    write_harbor_task(task_for("task-other", "r1", 9010), task_root),
                    {"kind": "task", "benchmarks": ["bench-2"]},
                )
            ],
        )
        store.create(
            "globex",
            [NewItem("g0", trajectory_doc("g0", "g"), {"kind": "trajectory", "trajectory_sets": ["day-1"]})],
        )

        # Default limit is MAX_QUERY_LIMIT, content=False, and read_many loads in EXPORT_READ_ITEMS chunks.
        default_queries: list[tuple[int, int, bool]] = []
        default_batches: list[list[str]] = []
        original_query = store.query
        original_read_many = store.read_many

        def spy_default_query(owner, item_filter, *, after=0, limit=MAX_QUERY_LIMIT, content=True, before=None):
            default_queries.append((after, limit, content))
            return original_query(owner, item_filter, after=after, limit=limit, content=content, before=before)

        def spy_default_read_many(owner, item_ids, *, content=True):
            default_batches.append(list(item_ids))
            return original_read_many(owner, item_ids, content=content)

        with monkeypatch.context() as default_patch:
            default_patch.setattr(store, "query", spy_default_query)
            default_patch.setattr(store, "read_many", spy_default_read_many)
            default_result = run_export(
                cast(DataAccess, RecordingAccess(store)),
                cast(ArchiveWriters, ArchiveCapture(default_target)),
                DataExportRequest("acme", default_target.as_uri()),
            )

        assert default_result.items == len(all_ids)
        assert default_queries and all(
            limit == MAX_QUERY_LIMIT and not content for _, limit, content in default_queries
        )
        assert default_batches == [all_ids[i : i + 2] for i in range(0, len(all_ids), 2)]

        # Exercise multiple MAX_QUERY_LIMIT listing pages, reversed read_many order, memory lifetime, and a deletion
        # between listing and loading.
        monkeypatch.setattr(data_transfer, "MAX_QUERY_LIMIT", 5)
        queries: list[tuple[int, int, bool]] = []
        read_batches: list[list[str]] = []
        listed_refs: list[weakref.ref[StoredItem]] = []
        full_refs: list[weakref.ref[StoredItem]] = []
        held_listed: list[int] = []
        held_full: list[int] = []
        deleted = False

        def spy_query(owner, item_filter, *, after=0, limit=MAX_QUERY_LIMIT, content=True, before=None):
            nonlocal deleted
            queries.append((after, limit, content))
            found = original_query(owner, item_filter, after=after, limit=limit, content=content, before=before)
            listed_refs.extend(weakref.ref(item) for item in found)
            if not deleted and any(item.item_id == "t3" for item in found):
                deleted = True
                assert store.delete("acme", "t3")
            return found

        def spy_read_many(owner, item_ids, *, content=True):
            gc.collect()
            held_listed.append(sum(reference() is not None for reference in listed_refs))
            held_full.append(sum(reference() is not None for reference in full_refs))
            read_batches.append(list(item_ids))
            found = original_read_many(owner, item_ids, content=content)
            full_refs.extend(weakref.ref(item) for item in found)
            # Return out of order to confirm run_export preserves listed order.
            return tuple(reversed(found))

        monkeypatch.setattr(store, "query", spy_query)
        monkeypatch.setattr(store, "read_many", spy_read_many)
        result = run_export(
            cast(DataAccess, RecordingAccess(store)),
            cast(ArchiveWriters, ArchiveCapture(paged_target)),
            DataExportRequest("acme", paged_target.as_uri()),
        )

    expected_ids = [item_id for item_id in all_ids if item_id != "t3"]
    assert result.items == len(expected_ids)
    assert all(limit == 5 and not content for _, limit, content in queries)
    assert [after for after, _, _ in queries] == sorted(after for after, _, _ in queries)
    assert len({after for after, _, _ in queries}) == len(queries)
    # 12 listed items split across pages of 5, 5, 2, each loaded in chunks of EXPORT_READ_ITEMS (2).
    assert read_batches == [
        all_ids[0:2],
        all_ids[2:4],
        all_ids[4:5],
        all_ids[5:7],
        all_ids[7:9],
        all_ids[9:10],
        all_ids[10:12],
    ]
    assert held_listed == [0] * len(read_batches)
    assert held_full == [0] + [1] * (len(read_batches) - 1)

    with tarfile.open(paged_target) as tar:
        manifest = [json.loads(line) for line in tar.extractfile("manifest.jsonl").read().splitlines()]
        assert [entry["id"] for entry in manifest] == expected_ids
        for entry in manifest:
            if entry["kind"] == "task":
                assert f"{entry['path']}/task.toml" in tar.getnames()
            else:
                expected_marker = "other" if entry["id"] == "t-other" else f"m-{entry['id'][1:]}"
                assert json.loads(tar.extractfile(entry["path"]).read()) == trajectory_doc(
                    entry["id"], expected_marker
                )


class StubEvaluationStore:
    """Read-only evaluation store returning one sentinel record for ``e1``."""

    def __init__(self, known: str) -> None:
        self.known = known

    def read(self, evaluation_id: str) -> object | None:
        return object() if evaluation_id == self.known else None


class StubEvaluationSource:
    """Minimal ``EvaluationSource`` backed by ``StubEvaluationStore``."""

    def __init__(self, known: str, owner: str) -> None:
        self.store = StubEvaluationStore(known)
        self.owner = owner

    def evaluation_store(self, scenario: str):
        return nullcontext(self.store)

    def scenario_owner(self, scenario: str) -> str | None:
        return self.owner


@pytest.mark.unit
def test_exported_rollouts_omits_payloads_and_reads_one_rollout_payload_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        closing(SQLiteCoordinationDatabase(None)) as database,
        closing(SQLiteDataStore(None, LocalTaskFileStore())) as store,
    ):
        queue = SQLWorkQueue(database)
        large_harness = {"name": "tree", "files": {"skills/s0/SKILL.md": "x" * 16_384}}
        rollouts = [
            EvaluationRollout(
                "s", "e1", "a1", "weights", index, f"task-{index}", 0, PolicyModel("m"), large_harness, "docker", {}
            )
            for index in range(3)
        ]
        for index, rollout in enumerate(rollouts):
            queue.append(
                NewWork(EVALUATIONS_QUEUE, rollout.item_id(), "s", EVALUATION_ROLLOUT_KIND, rollout.to_json())
            )
            attempts = 2 if index == 0 else 1
            for attempt in range(attempts):
                taken = queue.take(EVALUATIONS_QUEUE, "w1", [EVALUATION_ROLLOUT_KIND])
                assert taken is not None
                if attempt < attempts - 1:
                    queue.fail(EVALUATIONS_QUEUE, taken.id, "w1", "retry", retryable=True)
                else:
                    queue.finish(EVALUATIONS_QUEUE, taken.id, "w1", {"score": float(index)})
        store.create(
            "o",
            [
                evaluation_call_item("s", "a1", "e1", chat_call(0, 0, 1, 0, "try 1", "old")),
                evaluation_call_item("s", "a1", "e1", chat_call(0, 0, 2, 0, "try 2", "ok-0")),
                evaluation_call_item("s", "a1", "e1", chat_call(1, 0, 1, 0, "solve 1", "ok-1")),
                evaluation_call_item("s", "a1", "e1", chat_call(2, 0, 1, 0, "solve 2", "ok-2")),
            ],
        )

        reads = EvaluationReads(cast(EvaluationSource, StubEvaluationSource("e1", "o")), queue, store)
        full_items = reads.rollouts("e1", "s", payload=True)

        items_payload_flags: list[bool] = []
        read_ids: list[str] = []
        original_items = queue.items
        original_read = queue.read

        def spy_items(queue_name, *, scenario=None, kind=None, id_prefix=None, states=None, payload=True, **kwargs):
            items_payload_flags.append(payload)
            return original_items(
                queue_name, scenario=scenario, kind=kind, id_prefix=id_prefix, states=states, payload=payload, **kwargs
            )

        def spy_read(queue_name, item_id):
            read_ids.append(item_id)
            return original_read(queue_name, item_id)

        monkeypatch.setattr(queue, "items", spy_items)
        monkeypatch.setattr(queue, "read", spy_read)

        assert reads.exported_rollouts("s", "missing") is None
        exported = reads.exported_rollouts("s", "e1")
        assert exported is not None
        assert items_payload_flags == [False]
        assert len(exported) == 3
        assert all(item.payload == {} for item in exported)
        assert read_ids == []

        # Full-payload items do not trigger queue.read.
        expected_latest = [reads.rollout_trajectories("s", "e1", item, every_attempt=False) for item in full_items]
        expected_all = [reads.rollout_trajectories("s", "e1", item, every_attempt=True) for item in full_items]
        assert read_ids == []

        # Payload-less items load their payload one rollout at a time and produce identical trajectories.
        actual_latest = [reads.rollout_trajectories("s", "e1", item, every_attempt=False) for item in exported]
        assert read_ids == [item.id for item in exported]
        assert actual_latest == expected_latest

        read_ids.clear()
        actual_all = [reads.rollout_trajectories("s", "e1", item, every_attempt=True) for item in exported]
        assert read_ids == [item.id for item in exported]
        assert actual_all == expected_all

        # State, attempt count, and result come from the first read (the passed-in item), not the re-read copy.
        overridden = replace(exported[1], result={"score": 0.25})
        [scored] = reads.rollout_trajectories("s", "e1", overridden, every_attempt=False)
        assert scored["extra"]["reef"]["reward"] == 0.25

        # A rollout removed between exported_rollouts and export yields no lines.
        deleted = replace(exported[2], id=f"{exported[2].id}-gone")
        assert reads.rollout_trajectories("s", "e1", deleted, every_attempt=False) == []
        assert list(reads.iter_rollout_trajectories("s", "e1", deleted, every_attempt=True)) == []
