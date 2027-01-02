"""The data store keeps the calls of evaluations and recipe runs apart from the data of a scenario."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from itertools import batched

import pytest
import sqlalchemy
import sqlalchemy.event
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select

from reef.core.evaluation.calls import (
    EvaluationCall,
    EvaluationCallTotals,
    EvaluationTrajectory,
)
from reef.core.trajectory.index import (
    RecordLink,
    call_key,
)
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.storage.data.items import (
    NewItem,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.metadata import created_metadata, patched_metadata
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.record_items import (
    evaluation_call_item,
    evaluation_call_items,
    evaluation_trajectory_item,
    evaluation_trajectory_items,
    record_item,
    stored_evaluation_call,
)
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from tests.support.conversations import calls, conversation
from tests.support.data_store import ATIF, evaluation_call, rollout_call, run_call, trajectory


def earlier_form(item: NewItem) -> NewItem:
    """``item``, an evaluation call, with the form of its origin from before RFC #2246: the same ID and content."""
    origin = dict(item.metadata["origin"])
    run, call = origin.pop("run"), origin.pop("call")
    task_index, repeat, attempt, *caller = run["session"].split(":")
    origin["evaluation"] = {
        "evaluation_id": run["id"],
        "task_index": int(task_index),
        "repeat": int(repeat),
        "attempt": int(attempt),
        **call,
        "caller": caller[0] if caller else "agent",
    }
    return NewItem(item.item_id, item.content, {**item.metadata, "origin": origin})


def test_an_evaluation_call_links_to_the_calls_of_its_attempt_that_have_the_form_before(store):
    first, second = evaluation_call(1, 1, 0), evaluation_call(2, 1, 1)
    agent, _ = evaluation_call(1, 1, 0)
    judged = EvaluationCall(replace(agent.summary, caller="verifier", label="judge"), agent.request, agent.response)
    verifier = evaluation_call_item("coding", "a1", "e1", judged)
    # One attempt holds a call of each form: the new call links to the one that an earlier release stored.
    store.create("acme", [earlier_form(first[1]), second[1], earlier_form(verifier)])
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2)}
    assert store.record_links("acme", [second[1].item_id, verifier.item_id]) == {
        second[1].item_id: RecordLink(first[1].item_id, entries[2]),
        verifier.item_id: RecordLink(None, entries[1]),
    }
    assert stored_evaluation_call(store.read("acme", second[1].item_id)) == second[0]
    assert stored_evaluation_call(store.read("acme", verifier.item_id)) == judged
    found = evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(0, 0))
    assert [item.item_id for item in found] == [first[1].item_id, second[1].item_id, verifier.item_id]
    totals = store.call_totals.read("acme", "coding", "e1", [(0, 0)])
    assert {key: total.count for key, total in totals[(0, 0)].items()} == {(1, "agent"): 2, (1, "verifier"): 1}

    changed = evaluation_call(3, 1, 2)[1]
    for change, message in (
        (lambda origin: {**origin, "run": {**origin["run"], "session": "0:0"}}, "session"),
        (lambda origin: {**origin, "run": {**origin["run"], "session": "0:0:2"}}, "evaluation call has the ID"),
        (lambda origin: {**origin, "run": {**origin["run"], "id": "e2"}}, "evaluation_id"),
        (lambda origin: {**origin, "call": {**origin["call"], "task_index": 0}}, "origin.call"),
        (lambda origin: {**origin, "call": {**origin["call"], "status": 99}}, "status"),
        (lambda origin: {**origin, "evaluation": {}}, "run and call"),
    ):
        metadata = {**changed.metadata, "origin": change(changed.metadata["origin"])}
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem(changed.item_id, changed.content, metadata)])
    assert store.create("acme", [changed])[0].inserted


# Fixes: ab22a8311
def test_a_call_listing_advances_by_indexed_sequence_only_as_each_page_is_consumed(store, monkeypatch):
    items = []
    for index in range(7):
        items.extend([rollout_call(0, 1, index), rollout_call(0, 1, index, scenario="elsewhere")])
    # If every record belongs to e1, SQLite can legitimately choose the equally selective (owner, kind,
    # sequence) index. Give it statistics on records of the same kind spread across many evaluations.
    call, _ = evaluation_call(0, 1, 0)
    store.create("acme", [evaluation_call_item("coding", "a1", f"other-{i}", call) for i in range(64)])
    expected = store.create("acme", items)[::2]
    if isinstance(store, SQLiteDataStore):
        with store.database.transaction() as connection:
            connection.exec_driver_sql("ANALYZE data_item")
    query = store.query
    starts = []
    statements = []

    @sqlalchemy.event.listens_for(store.database.engine, "before_cursor_execute")
    def capture(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT") and "ORDER BY" in statement:
            statements.append((statement, parameters))

    @settings(max_examples=7, deadline=None)
    @given(st.integers(1, 10))
    @example(3)
    def check(page_size):
        starts.clear()
        statements.clear()

        def one_page(owner, item_filter, *, after, content):
            assert item_filter.group == ("evaluation_id", "e1") and not content
            starts.append(after)
            return query(owner, item_filter, after=after, limit=page_size, content=content)

        monkeypatch.setattr(store, "query", one_page)
        calls = evaluation_call_items(store, "acme", "coding", "e1", content=False)
        assert not starts
        assert next(calls) == expected[0]
        assert starts == [0]
        assert list(calls) == list(expected[1:])
        assert starts == [0, *(page[-1].sequence for page in batched(expected, page_size))]
        assert len(statements) == len(starts)
        # A literal JSON path makes the equality constraint match the expression in the installed index.
        with store.database.transaction(read_only=True) as connection:
            if store.database.engine.dialect.name == "postgresql":
                definition = connection.scalar(
                    sqlalchemy.text(
                        "SELECT indexdef FROM pg_indexes WHERE schemaname = :schema AND indexname = 'data_item_by_evaluation_sequence'"
                    ),
                    {"schema": store.database.schema},
                )
                assert (
                    "owner," in definition and "'evaluation_id'" in definition and definition.endswith(", sequence)")
                )
                assert all("'evaluation_id'" in statement for statement, _ in statements)
            else:
                for statement, parameters in statements:
                    plan = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters).all()
                    assert any("data_item_by_evaluation_sequence" in row[-1] for row in plan), plan

    check()


def test_the_calls_of_one_rollout_leave_out_the_other_rollouts_of_the_evaluation(store):
    store.create(
        "acme",
        [
            rollout_call(1, 1, 0, repeat=1, caller="verifier"),
            rollout_call(1, 1, 0, repeat=10),
            rollout_call(11, 1, 0, repeat=1),
            rollout_call(1, 1, 0, repeat=1),
            trajectory("coding/e1:1:1:not-a-call"),
            evaluation_call_item("other", "a1", "e1", evaluation_call(1, 1, 8)[0]),
        ],
    )
    store.create("another-owner", [rollout_call(1, 1, 0, repeat=1)])
    kept = evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(1, 1))
    assert [item.item_id for item in kept] == ["coding/e1:1:1:1:verifier:0", "coding/e1:1:1:1:0"]
    assert not list(evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(1, 0)))
    assert len(list(evaluation_call_items(store, "acme", "coding", "e1", content=False))) == 4
    assert store.call_totals.read("acme", "coding", "e1", [(1, 2), (1, 1)]) == {
        (1, 1): totals((1, "agent", 1, 0, 3, 2), (1, "verifier", 1, 0, 3, 2))
    }
    assert store.call_totals.read("acme", "coding", "e1", [(1, 0), (1, 2)]) == {}


def totals(*values: tuple[int, str, int, int, int, int]) -> dict:
    """``RolloutCallTotals`` from ``(attempt, caller, count, failed, prompt_tokens, completion_tokens)`` rows."""
    return {(attempt, caller): EvaluationCallTotals(*counts) for attempt, caller, *counts in values}


def test_the_store_adds_up_the_calls_of_each_rollout_as_they_are_written(store):
    first = [rollout_call(1, 1, 0), rollout_call(1, 1, 1, status=500, tokens=(None, None)), rollout_call(1, 2, 0)]
    store.create("acme", first)
    store.create("acme", [first[0], rollout_call(1, 1, 0, caller="verifier", tokens=(7, None)), rollout_call(2, 1, 0)])
    # Calls of another scenario or owner, and items that are no calls, count in no total of this evaluation.
    store.create("acme", [rollout_call(1, 1, 5, scenario="other"), trajectory("coding/e1:1:0:not-a-call")])
    store.create("another-owner", [rollout_call(1, 1, 9)])
    rollout_one = totals((1, "agent", 2, 1, 3, 2), (2, "agent", 1, 0, 3, 2), (1, "verifier", 1, 0, 7, 0))
    assert store.call_totals.read("acme", "coding", "e1", None) == {
        (1, 0): rollout_one,
        (2, 0): totals((1, "agent", 1, 0, 3, 2)),
    }, "a call that the owner stores already counts once"
    selected = [(1, 0), (1, 1), (2, 1), (3, 0), (1, 0), (1, 2**64)]
    assert store.call_totals.read("acme", "coding", "e1", selected) == {(1, 0): rollout_one}
    assert store.call_totals.read("acme", "coding", "e1", []) == {}
    assert store.call_totals.read("acme", "coding", "e2", None) == {}
    assert store.delete("acme", first[2].item_id)
    assert store.call_totals.read("acme", "coding", "e1", [(1, 0)]) == {
        (1, 0): totals((1, "agent", 2, 1, 3, 2), (1, "verifier", 1, 0, 7, 0))
    }, "a deleted call leaves its totals, and an attempt without a call has none"
    store.deleted_items.restore("acme", [first[2].item_id])
    assert store.call_totals.read("acme", "coding", "e1", [(1, 0)]) == {(1, 0): rollout_one}


def test_a_store_counts_the_calls_that_it_kept_before_it_kept_their_totals(open_durable_store, monkeypatch):
    monkeypatch.setattr("reef.storage.sql.data.call_totals.CALL_TOTAL_FILL_SEQUENCES", 2)
    with closing(open_durable_store()) as store:
        store.create("acme", [rollout_call(1, 1, index) for index in range(3)])
        store.create("acme", [trajectory("t1"), rollout_call(2, 1, 0), rollout_call(1, 1, 0, scenario="other")])
        # The database of an earlier Reef has the items and no table of totals.
        with store.database.transaction() as connection:
            store.database.call_totals_table.drop(connection)
            store.database.call_total_fill_table.drop(connection)
    with closing(open_durable_store()) as store:
        assert store.call_totals.read("acme", "coding", "e1", None) is None, "the earlier calls are not counted"
        store.call_totals.write("acme", "coding", "e1", (1, 0), totals((1, "agent", 9, 0, 0, 0)))
        # Calls that this Reef writes count at once, and the fill does not count them again.
        later = rollout_call(1, 1, 3)
        store.create("acme", [later])
        assert not store.call_totals.fill_call_totals(0.0), "a fill stops after a page when its time is up"
        assert store.delete("acme", later.item_id) and store.deleted_items.restore("acme", [later.item_id])
        assert store.call_totals.fill_call_totals(60.0)
        assert store.call_totals.read("acme", "coding", "e1", None) == {
            (1, 0): totals((1, "agent", 4, 0, 12, 8)),
            (2, 0): totals((1, "agent", 1, 0, 3, 2)),
        }
        assert store.call_totals.fill_call_totals(60.0), "a complete fill reads nothing"
    with closing(open_durable_store()) as store:
        assert store.call_totals.read("acme", "other", "e1", None) == {(1, 0): totals((1, "agent", 1, 0, 3, 2))}


def test_a_reader_repairs_the_totals_of_one_rollout(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", [rollout_call(1, 1, 0), rollout_call(1, 2, 0), rollout_call(2, 1, 0)])
        repaired = totals((1, "agent", 5, 1, 0, 0), (3, "verifier", 1, 0, 2, 2))
        store.call_totals.write("acme", "coding", "e1", (1, 0), repaired)
        assert store.call_totals.read("acme", "coding", "e1", None) == {
            (1, 0): repaired,
            (2, 0): totals((1, "agent", 1, 0, 3, 2)),
        }
        store.call_totals.write("acme", "coding", "e1", (2, 0), {})
        assert store.call_totals.read("acme", "coding", "e1", [(2, 0)]) == {}


def test_sqlite_probes_sequences_sets_and_evaluations_before_statistics_exist():
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as store:
        plans = []

        @sqlalchemy.event.listens_for(store.database.engine, "before_cursor_execute")
        def explain(connection, cursor, statement, parameters, context, executemany):
            if statement.startswith("SELECT") and "data_item" in statement:
                plan = cursor.execute("EXPLAIN QUERY PLAN " + statement, parameters).fetchall()
                plans.append(" ".join(row[-1] for row in plan))

        store.query("acme", ItemFilter(kind="record", group=("evaluation_id", "e1"), origin="coding"), content=False)
        store.query("acme", ItemFilter(kind="record", id_prefix="coding/"), content=False)
        store.query("acme", ItemFilter(kind="trajectory", trajectory_set="examples"), content=False)
        with store.database.transaction(read_only=True) as connection:
            store.database.metadata_of(connection, "acme", list(range(64)))
        evaluation, prefix, members, sequence = plans
        assert "data_item_by_evaluation_sequence" in evaluation
        assert "item_id>?" in prefix and "item_id<?" in prefix
        assert "name=?" in members and "INTEGER PRIMARY KEY" in members
        assert "INTEGER PRIMARY KEY" in sequence


def test_a_prefix_read_reads_the_index_range_of_the_prefix(postgres_config, tmp_path):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        statements: list[str] = []

        def keep(connection, cursor, statement, parameters, context, executemany):
            if "data_item.item_id" in statement and statement.lstrip().startswith("SELECT"):
                statements.append(statement)

        store.create("acme", [rollout_call(1, 1, 0)])
        sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", keep)
        try:
            assert [
                item.item_id
                for item in evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(1, 0))
            ]
        finally:
            sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", keep)
        # An expression of the sequence, which the primary key does not order, so PostgreSQL reads the ID range.
        assert statements and all("ORDER BY reef" in text and ".sequence + " in text for text in statements)


def test_sparse_rollout_reads_do_not_scan_the_other_calls_on_sqlite(tmp_path):
    with closing(SQLiteDataStore(None, LocalTaskFileStore(tmp_path))) as store:
        with store.database.transaction(read_only=True) as connection:
            sqlite = connection.connection.driver_connection
        store.create("acme", [rollout_call(0, 1, 0), rollout_call(11, 1, 0)])

        def read_sparse_rollouts() -> tuple[int, int]:
            progress = 0

            def count() -> int:
                nonlocal progress
                progress += 1
                return 0

            sqlite.set_progress_handler(count, 100)
            try:
                found = [
                    item.item_id
                    for index in range(12)
                    for item in evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(index, 0))
                ]
                assert found == ["coding/e1:0:0:1:0", "coding/e1:11:0:1:0"]
                item_steps, progress = progress, 0
                kept = store.call_totals.read("acme", "coding", "e1", [(0, 0), (11, 0), (11, 1)])
                assert set(kept) == {(0, 0), (11, 0)}
                return item_steps, progress
            finally:
                sqlite.set_progress_handler(None, 0)

        item_steps, total_steps = read_sparse_rollouts()
        store.create("acme", [rollout_call(index, 1, 0) for index in range(12, 512)])
        # A page with calls needs neither the other tasks nor the other repeats of a selected task.
        store.create("acme", [rollout_call(0, 1, 0, repeat=i) for i in range(1, 501)])
        crowded_items, crowded_totals = read_sparse_rollouts()
        assert crowded_items <= 2 * item_steps + 10
        assert crowded_totals <= 2 * total_steps + 10
        # Statistics can change the plan for a multi-task page from an index seek to a table scan.
        with store.database.transaction() as connection:
            connection.exec_driver_sql("ANALYZE data_evaluation_call_total")
        _, analyzed_totals = read_sparse_rollouts()
        assert analyzed_totals <= 2 * total_steps + 10

        # One rollout can span several storage pages. The cursor follows insertion order, not ID sort order.
        new_calls = [rollout_call(0, 1, index) for index in range(MAX_QUERY_LIMIT + 1, 0, -1)]
        store.create("acme", new_calls)
        kept = evaluation_call_items(store, "acme", "coding", "e1", content=False, rollout=(0, 0))
        assert [item.item_id for item in kept] == ["coding/e1:0:0:1:0", *(call.item_id for call in new_calls)]


def test_an_evaluation_call_links_only_within_its_attempt_and_is_no_scenarios_data(store):
    first, second = evaluation_call(1, 1, 0), evaluation_call(2, 1, 1)
    # A failed call with no reply, and one with an error body, take part in the links as calls without a reply.
    no_reply = evaluation_call(3, 1, 2, status=502, response=None)
    error = evaluation_call(3, 1, 3, status=500, response={"error": {"message": "the engine stopped"}})
    retried = evaluation_call(2, 2, 0)
    store.create("acme", [item for _, item in (first, second, no_reply, error, retried)])
    # The scenario's own calls come later and have the same messages, but they never link to an evaluation call.
    store.create("acme", calls(1, 2))
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2, 3)}
    ids = [item.item_id for _, item in (first, second, no_reply, error, retried)]
    assert store.record_links("acme", [*ids, "coding/call-1", "coding/call-2"]) == {
        "coding/e1:0:0:1:0": RecordLink(None, entries[1]),
        "coding/e1:0:0:1:1": RecordLink("coding/e1:0:0:1:0", entries[2]),
        "coding/e1:0:0:1:2": RecordLink("coding/e1:0:0:1:1", entries[3]),
        # The same request again retries the failed call.
        "coding/e1:0:0:1:3": RecordLink("coding/e1:0:0:1:2", entries[3]),
        "coding/e1:0:0:2:0": RecordLink(None, entries[2]),
        "coding/call-1": RecordLink(None, entries[1]),
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
    }
    for call, item in (first, second, no_reply, error, retried):
        assert stored_evaluation_call(store.read("acme", item.item_id)) == call
    # The node of a continued call keeps only the messages after its parent's.
    nodes, items = store.database.nodes_table, store.database.items_table
    with store.database.transaction() as connection:
        kept = connection.execute(
            select(nodes.c.entries_json)
            .join(items, (items.c.owner == nodes.c.owner) & (items.c.sequence == nodes.c.node_sequence))
            .where(items.c.item_id == "coding/e1:0:0:1:1")
        ).scalar_one()
    assert len(json.loads(kept)) == entries[2] - entries[1]

    found = store.query(
        "acme", ItemFilter(kind="record", origin="coding", group=("evaluation_id", "e1")), content=False
    )
    assert [item.item_id for item in found] == ids
    assert all(item.scenarios == {} for item in found)
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == [
        "coding/call-1",
        "coding/call-2",
    ]
    assert [use.item.item_id for use in store.uses.page("acme", "coding", kinds=("record",))] == [
        "coding/call-1",
        "coding/call-2",
    ]
    with pytest.raises(ValueError, match="no scenario"):
        store.update("acme", [ids[0]], {"scenarios": {"coding": "train"}})
    with pytest.raises(ValueError, match="never changes"):
        store.update("acme", [ids[0]], {"evaluation_id": "e2"})
    # The budget holds the bytes of the scenario's own calls and of their nodes, not of the evaluation calls.
    items, nodes = store.database.items_table, store.database.nodes_table
    own = items.c.item_id.in_(["coding/call-1", "coding/call-2"])
    with store.database.transaction(read_only=True) as connection:
        held = connection.execute(select(func.sum(func.length(items.c.content_json))).where(own)).scalar_one()
        held += connection.execute(
            select(func.sum(nodes.c.body_bytes))
            .join(items, (items.c.owner == nodes.c.owner) & (items.c.sequence == nodes.c.node_sequence))
            .where(own)
        ).scalar_one()
    assert store.record_retention.prune(held) == 0
    # Pruning deletes and counts the scenario's own calls only; evaluation calls stay.
    assert store.record_retention.prune(0) == 2
    assert store.record_retention.loss("acme", "coding").record_count == 2
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == ids


def test_a_verifier_call_links_apart_from_the_agent_calls_and_a_call_kept_before_reads_as_an_agent_call(store):
    agent, _ = evaluation_call(1, 1, 0)
    summary = replace(agent.summary, caller="verifier", label="judge:quality")
    verifier = EvaluationCall(summary, agent.request, agent.response)
    verifier_item = evaluation_call_item("coding", "a1", "e1", verifier)
    assert verifier_item.item_id == "coding/e1:0:0:1:verifier:0"
    # A call kept before RFC #1293 has no caller and no label in its metadata.
    old = earlier_form(evaluation_call_item("coding", "a1", "e1", agent))
    location = {
        key: value for key, value in old.metadata["origin"]["evaluation"].items() if key not in ("caller", "label")
    }
    old = NewItem(
        old.item_id, old.content, {**old.metadata, "origin": {**old.metadata["origin"], "evaluation": location}}
    )
    store.create("acme", [old, verifier_item])
    # The same messages in the same attempt, but a verifier call never links to an agent call.
    assert store.record_links("acme", [verifier_item.item_id])[verifier_item.item_id].parent is None
    assert stored_evaluation_call(store.read("acme", old.item_id)) == agent
    assert stored_evaluation_call(store.read("acme", verifier_item.item_id)) == verifier
    with pytest.raises(ValueError, match="evaluation call has the ID"):
        content = {**verifier_item.content, "agent_record_id": "e1:0:0:1:0"}
        store.create("acme", [NewItem("coding/e1:0:0:1:0", content, verifier_item.metadata)])


def test_verifier_metadata_selects_a_rollout_even_with_imported_file_names(store):
    def file(index, repeat, *, scenario="coding", evaluation="e1"):
        return evaluation_trajectory_item(
            scenario, evaluation, EvaluationTrajectory(index, repeat, 1, 0, "trajectory.json", ATIF)
        )

    wanted = file(1, 2)
    imported = NewItem("coding/imported", wanted.content, wanted.metadata)
    store.create(
        "acme", [file(11, 2), file(1, 20), file(1, 2, scenario="other"), file(1, 2, evaluation="e2"), wanted, imported]
    )
    store.create("other", [wanted])
    rows = list(evaluation_trajectory_items(store, "acme", "coding", "e1", content=False, rollout=(1, 2)))
    assert [(item.item_id, item.content) for item in rows] == [(wanted.item_id, None), (imported.item_id, None)]
    assert not list(evaluation_trajectory_items(store, "acme", "coding", "e1", content=False, rollout=(1, 1)))


def test_a_trajectory_that_a_verifier_wrote_is_no_scenarios_data(store):
    trajectory = EvaluationTrajectory(0, 0, 1, 0, "trajectory.json", ATIF)
    item = evaluation_trajectory_item("coding", "e1", trajectory)
    assert item.item_id == "coding/e1:0:0:1:verifier:trajectory:0"
    store.create("acme", [item])
    [found] = evaluation_trajectory_items(store, "acme", "coding", "e1", content=True)
    assert (found.content, found.scenarios, found.metadata["evaluation"]["name"]) == (ATIF, {}, "trajectory.json")
    assert list(evaluation_trajectory_items(store, "acme", "other", "e1", content=False)) == []
    for metadata, message in (
        ({**item.metadata, "scenarios": {"coding": "train"}}, "empty scenarios"),
        ({**item.metadata, "origin": {"scenario": "coding", "component": "", "records": []}}, "no origin"),
        ({**item.metadata, "evaluation_id": "e2"}, "evaluation_id"),
        ({**item.metadata, "evaluation": {**item.metadata["evaluation"], "attempt": 0}}, "attempt"),
        ({"kind": "task", "evaluation_id": "e1"}, "only an evaluation call"),
    ):
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem("coding/other", ATIF, metadata)])


@given(st.one_of(st.lists(st.integers()), st.dictionaries(st.sampled_from(["a", "b"]), st.booleans())), st.booleans())
@example([], False)
def test_evaluation_reply_policy_compares_the_json_value_of_copied_metadata(legacy, policy):
    field = "evaluation_requires_unique_reply"
    item = evaluation_call(1, 1, 0)[1]
    # Before the policy bit existed, metadata could use the name for any JSON value.
    metadata = created_metadata("acme", {**item.metadata, field: legacy})
    assert patched_metadata(metadata, {}) == metadata
    assert patched_metadata(metadata, {"note": "ok"})[field] == legacy
    current = {**metadata, field: policy}
    assert patched_metadata(current, {field: policy})[field] is policy
    for other in (not policy, int(policy), None):
        with pytest.raises(ValueError, match="reply policy"):
            patched_metadata(current, {field: other})


def test_the_metadata_of_an_evaluation_call_is_checked(store):
    item = earlier_form(evaluation_call(1, 1, 0)[1])
    origin = item.metadata["origin"]
    call = origin["evaluation"]
    for change, message in (
        ({"scenarios": {"coding": "train"}}, "no scenario"),
        ({"evaluation_id": "e2"}, "evaluation_id"),
        ({"origin": {**origin, "source": "replay"}}, "source"),
        ({"origin": {**origin, "source": "inference"}}, "evaluation"),
        ({"origin": {**origin, "evaluation": {**call, "attempt": 0}}}, "attempt"),
        ({"origin": {**origin, "evaluation": {**call, "index": 7}}}, "evaluation call has the ID"),
        ({"origin": {**origin, "evaluation": {**call, "caller": "judge"}}}, "caller"),
        ({"origin": {**origin, "evaluation": {**call, "label": "x"}}}, "an agent call has no label"),
    ):
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem(item.item_id, item.content, {**item.metadata, **change})])
    assert store.create("acme", [item])[0].inserted
    plain = record_item(conversation("call-1", 1, scenario="coding"))
    with pytest.raises(ValueError, match="evaluation_id"):
        store.create("acme", [NewItem(plain.item_id, plain.content, {**plain.metadata, "evaluation_id": "e1"})])
    explicit = {**plain.metadata, "origin": {**plain.metadata["origin"], "source": "inference"}}
    assert store.create("acme", [NewItem(plain.item_id, plain.content, explicit)])[0].inserted


def test_a_call_of_a_run_links_only_within_its_session_and_is_no_scenarios_data(store):
    first, second, other_session, other_run = (
        run_call(1, "s1", 0),
        run_call(2, "s1", 1),
        run_call(2, "s2", 0),
        run_call(2, "s1", 0, run_id="r2"),
    )
    evaluation = evaluation_call(2, 1, 0)[1]
    store.create("acme", [first, second, other_session, other_run, evaluation, *calls(1, 2)])
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2)}
    ids = [item.item_id for item in (first, second, other_session, other_run)]
    assert ids == [
        "coding/generation:r1:s1:0",
        "coding/generation:r1:s1:1",
        "coding/generation:r1:s2:0",
        "coding/generation:r2:s1:0",
    ]
    assert store.record_links("acme", [*ids, evaluation.item_id, "coding/call-2"]) == {
        ids[0]: RecordLink(None, entries[1]),
        ids[1]: RecordLink(ids[0], entries[2]),
        # The same messages in another session, another run, an evaluation and the scenario's traffic link apart.
        ids[2]: RecordLink(None, entries[2]),
        ids[3]: RecordLink(None, entries[2]),
        evaluation.item_id: RecordLink(None, entries[2]),
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
    }
    assert store.read("acme", ids[1]).content == second.content
    found = store.query("acme", ItemFilter(kind="record", id_prefix="coding/generation:r1:"), content=False)
    assert [item.item_id for item in found] == ids[:3]
    assert all(item.scenarios == {} for item in found)
    assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == [
        "coding/call-1",
        "coding/call-2",
    ]
    with pytest.raises(ValueError, match="no scenario"):
        store.update("acme", [ids[0]], {"scenarios": {"coding": "train"}})
    # Pruning deletes and counts the scenario's own calls only.
    assert store.record_retention.prune(0) == 2
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == [*ids, evaluation.item_id]


def test_the_metadata_of_a_call_of_a_run_is_checked(store):
    item = run_call(1, "s1", 0)
    origin = item.metadata["origin"]
    call = origin["call"]
    other_id = "call of a run is an inference with the ID"
    for change, message in (
        ({"scenarios": {"coding": "train"}}, "no scenario"),
        ({"evaluation_id": "e1"}, "evaluation_id"),
        ({"origin": {**origin, "source": "Generation"}}, "source"),
        ({"origin": {**origin, "source": "g" * 32}}, "source"),
        ({"origin": {**origin, "source": "inference"}}, "run and call"),
        ({"origin": {key: value for key, value in origin.items() if key != "run"}}, "run and call"),
        ({"origin": {key: value for key, value in origin.items() if key != "call"}}, "run and call"),
        ({"origin": {**origin, "call": {**call, "label": "x"}}}, "origin.call"),
        ({"origin": {**origin, "call": {**call, "status": 99}}}, "status"),
        ({"origin": {**origin, "call": {**call, "duration_s": None}}}, "no call summary"),
        ({"origin": {**origin, "call": {**call, "index": 3}}}, other_id),
        ({"origin": {**origin, "run": {"id": "r1"}}}, "origin.run"),
        ({"origin": {**origin, "run": {"id": "r:1", "session": "s1"}}}, "origin.run"),
        ({"origin": {**origin, "run": {"id": "r1", "session": "s/1"}}}, "origin.run"),
        ({"origin": {**origin, "run": {"id": "r1", "session": "s2"}}}, other_id),
        ({"origin": {**origin, "source": "replay"}}, other_id),
    ):
        with pytest.raises(ValueError, match=message):
            store.create("acme", [NewItem(item.item_id, item.content, {**item.metadata, **change})])
    assert store.create("acme", [item])[0].inserted
