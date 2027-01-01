"""Check SQLite against small models of a record log, conversation links and set membership."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.conversations import conversation

from reef.core.trajectory.index import TrajectoryIndex
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.item_kinds import copied_record
from reef.storage.data.items import NewItem, ScenarioArchivedError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.data.segments import LocalSegmentStore
from reef.storage.scenario.record_items import ItemRecordStore, record_item
from reef.storage.scenario.records import AppendResult, RecordConflictError
from reef.storage.scenario.samples import SampleStore
from reef.storage.sql.data import writes
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase


@contextmanager
def database():
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as store:
        yield store


# Fixes: 7494d6eb5, fb57d2b48
@settings(max_examples=20, deadline=None)
@given(st.lists(st.integers(1, 5), min_size=1, max_size=12), st.integers(1, 5))
@example([1, 1, 2, 1], 2)
def test_the_first_receipt_wins_across_batches_and_archive_ends_writes(ids, width):
    """Retries change timestamps. Conflicting payloads roll back the whole batch."""
    with database() as store:
        records = ItemRecordStore(store, "owner", "math", store.scenario_generation("owner", "math"))
        log = {}
        calls = [conversation(f"r{i}", i, created_at=float(n)) for n, i in enumerate(ids)]
        for batch in batched(calls, width):
            expected = []
            for item in batch:
                new = item.agent_record_id not in log
                receipt = log.setdefault(item.agent_record_id, item)
                expected.append(AppendResult(receipt, new))
            assert records.append_many(batch) == tuple(expected)

        late = conversation("late", 1)
        with pytest.raises(RecordConflictError):
            records.append_many([late, replace(calls[-1], payload={"changed": True})])
        assert records.replay("math") == tuple(log.values())
        assert records.read_many("math", [*log, "late"]) == log
        assert records.replay("other") == ()

        assert store.delete_scenario("owner", "math") == len(log)
        assert records.replay("math") == ()
        with pytest.raises(ScenarioArchivedError):
            records.append(late)
        assert [item.item_id for item in store.query("owner", ItemFilter())] == [f"math/{key}" for key in log]


# Fixes: 83a6f3ab7
@given(st.lists(st.integers(0, 20), min_size=1, max_size=12, unique=True), st.sampled_from(["math", "other"]))
def test_copied_references_are_item_ids_even_in_the_original_scenario(numbers, target):
    references = [f"r{i}" for i in numbers]
    report = AgentRecord("report", "math", RequestType.REPORT, {"references": references}, 1.0, tuple(references))
    item = record_item(report)
    copy = copied_record(item.item_id, item.content, "math", target)
    assert copy.agent_record_id == "math/report"
    assert copy.scenario == target
    assert list(copy.references) == copy.payload["references"] == [f"math/{key}" for key in references]
    assert item.content["references"] == references


# Fixes: a0a6092b9
@settings(max_examples=25, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=8), st.integers(1, 4))
@example([(True, True), (True, True)], 1)
@example([(False, True), (True, True), (True, False)], 3)
def test_a_scoped_continuation_needs_one_matching_answer_in_both_indexes(candidates, width):
    """All candidates have identical prompts. Only the scope and the actual reply distinguish them."""

    def scoped(name, turns, same_scope, same_reply):
        record = conversation(name, turns)
        metadata = {"tags": {"trajectory-scope": "ours" if same_scope else "theirs"}}
        payload = {**record.payload, "metadata": metadata}
        if not same_reply:
            payload["response"] = {"choices": [{"message": {"role": "assistant", "content": "different"}}]}
        return replace(record, payload=payload)

    calls = [scoped(f"r{i}", 1, *pair) for i, pair in enumerate(candidates)]
    matches = [f"r{i}" for i, pair in enumerate(candidates) if all(pair)]
    calls.append(scoped("end", 3, True, True))
    expected = matches[0] if len(matches) == 1 else None
    index = TrajectoryIndex()
    for call in calls:
        index.add(call)
    assert index.calls["end"].parent == expected
    with database() as store:
        for batch in batched(calls, width):
            store.create("owner", [record_item(call) for call in batch])
        link = store.record_links("owner", ["math/end"])["math/end"]
        assert link.parent == (None if expected is None else f"math/{expected}")


def trajectory(name, **metadata):
    content = {"schema_version": "ATIF-v1.7", "agent": {}, "steps": [{"source": "user", "message": "hi"}]}
    return NewItem(name, content, {"kind": "trajectory", **metadata})


# Fixes: ba3219442
@settings(max_examples=20, deadline=None)
@given(
    st.lists(
        st.lists(st.sampled_from(["z", "a", "é", "A", "海", "aa"]), min_size=1, unique=True), min_size=1, max_size=6
    ),
    st.integers(1, 4),
)
@example([["é", "z", "a"], ["z"]], 1)
def test_paging_sets_with_tied_first_items_lists_each_name_once(rows, limit):
    counts = Counter(name for names in rows for name in names)
    with database() as store:
        store.create("owner", [trajectory(f"t{i}", trajectory_sets=names) for i, names in enumerate(rows)])
        store.stored_sets.create("owner", "trajectory_set", name="empty")
        store.stored_sets.create("owner", "trajectory_set", name=rows[0][0])
        counts["empty"] = 0
        cursor, listed = None, []
        while page := store.sets("owner", "trajectory_set", after_name=cursor, limit=limit):
            assert 1 <= len(page) <= limit
            listed.extend((item.name, item.item_count) for item in page)
            assert len(listed) <= len(counts)
            cursor = page[-1].name
        assert listed == sorted(counts.items())


# Fixes: 91c39a686
@settings(max_examples=20, deadline=None)
@given(
    st.sampled_from([float("nan"), float("inf"), -float("inf"), "a\0b", {"k\0": "v"}]),
    st.lists(st.booleans(), max_size=8),
)
def test_invalid_nested_metadata_leaves_bulk_creates_and_edits_unchanged(bad, path):
    for as_list in path:
        bad = [1, bad] if as_list else {"branch": bad}
    with database() as store:
        with pytest.raises(ValueError, match=r"NUL|finite numbers"):
            store.create("owner", [trajectory("first"), trajectory("second", note=bad)])
        assert store.query("owner", ItemFilter()) == ()
        store.create("owner", [trajectory("first"), trajectory("second")])
        before = store.query("owner", ItemFilter())
        with pytest.raises(ValueError, match=r"NUL|finite numbers"):
            store.update("owner", ["first", "second"], {"note": bad})
        assert store.query("owner", ItemFilter()) == before


# Fixes: 4d1ec1b3f
@settings(max_examples=10, deadline=None)
@given(st.lists(st.integers(0, 100), min_size=2, max_size=5, unique=True))
def test_concurrent_updates_to_different_scenarios_preserve_every_use(scenarios):
    """Each writer adds one use of the same item. Their arrival order is unconstrained."""

    uses = {f"s{i}": "train" for i in scenarios}
    start = Barrier(len(uses))
    with database() as store:
        store.create("owner", [trajectory("a")])

        def update(scenario):
            start.wait(timeout=10)
            store.update("owner", ["a"], {"scenarios": {scenario: uses[scenario]}})

        with ThreadPoolExecutor(len(uses)) as pool:
            list(pool.map(update, uses))
        assert store.read("owner", "a").scenarios == uses


# Fixes: 147f54b1d, dd9de791b, bffd3a642
@settings(max_examples=15, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=12), st.integers(1, 4))
@example([False, True, False, True], 1)
def test_sample_pages_are_scenario_local_and_do_not_read_segment_bodies(in_scope, limit):
    """Make every item use a segment, then make those bodies unavailable before listing."""

    with (
        TemporaryDirectory() as root,
        closing(SQLiteScenarioDatabase()) as state,
        closing(LocalTaskFileStore()) as files,
    ):
        segments = LocalSegmentStore(Path(root))
        with closing(SQLiteDataStore(None, files, segments)) as store:
            samples = SampleStore(store, "owner", "math", state.training_state())
            items = [
                trajectory(f"t{i}", scenarios={"math" if ours else "other": "train"})
                for i, ours in enumerate(in_scope)
            ]
            with patch.object(writes, "CREATE_SEGMENT_BYTES", 1):
                store.create("owner", items)
            with patch.object(segments, "read", side_effect=AssertionError("listing read content")):
                listed, cursor = [], 0
                while page := samples.listing(after_sequence=cursor, limit=limit):
                    assert 0 < len(page) <= limit
                    assert page[-1].sequence > cursor
                    listed.extend(row.sample_id for row in page)
                    cursor = page[-1].sequence
                assert listed == [f"t{i}" for i, ours in enumerate(in_scope) if ours]


# Fixes: d44df122b
@settings(max_examples=25, deadline=None)
@given(st.lists(st.sampled_from(["read", "query", "summary", "uses"]), min_size=1, max_size=12))
def test_no_mutation_of_result_documents_edits_the_next_read(operations):
    with database() as store:
        (created,) = store.create("owner", [trajectory("t", scenarios={"s": "train"})])
        created.metadata["scenarios"].clear()
        for operation in [*operations, "read"]:
            if operation == "read":
                row = store.read("owner", "t")
            elif operation == "query":
                (row,) = store.query("owner", ItemFilter(scenario="s"))
            elif operation == "summary":
                (row,) = store.read_many("owner", ["t"], content=False)
            else:
                (usage,) = store.uses.page("owner", "s", kinds=["trajectory"])
                row = usage.item
            assert row.metadata["scenarios"] == {"s": "train"}
            assert row.digest == created.digest
            row.metadata["scenarios"].clear()
            if operation == "summary":
                assert row.content is None
            else:
                assert row.content["steps"][0]["message"] == "hi"
                row.content["steps"][0]["message"] = "caller edit"
