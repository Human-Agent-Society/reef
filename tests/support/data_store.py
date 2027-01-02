"""Shared items and helpers for the ``test_data_store*`` test modules."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace

import pytest
from sqlalchemy import func, select

from reef.core.evaluation.calls import (
    EvaluationCall,
    EvaluationCallSummary,
)
from reef.core.model_calls import CallSummary
from reef.core.work.data import ITEM_KINDS, MAX_QUERY_LIMIT
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.item_kinds import (
    run_call_id,
)
from reef.storage.data.items import (
    NewItem,
)
from reef.storage.scenario.record_items import (
    evaluation_call_item,
    record_item,
    run_call_item,
)
from reef.storage.sql.data.token_ids import attach_token_ids
from reef.storage.sql.data.trajectory_nodes import NodeTexts, trajectory_json
from tests.support.conversations import conversation

ATIF = {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1, "message": "hi"}]}


ORIGIN = {"scenario": "coding", "artifact_id": "a1"}


def record_content(record_id: str) -> dict:
    """The content of the record item of the inference ``record_id`` (``reef.storage.scenario.record_items``)."""
    return {
        "agent_record_id": record_id,
        "request_type": "inference",
        "payload": {},
        "created_at": 1.0,
        "references": [],
        "artifact_id": None,
    }


def trajectory(item_id: str, text: str = "hi", **metadata) -> NewItem:
    content = {**ATIF, "steps": [{"step_id": 1, "message": text}]}
    return NewItem(item_id, content, {"kind": "trajectory", **metadata})


def assert_sqlite_writer_excluded(store):
    with closing(sqlite3.connect(store.database.engine.url.database, timeout=0)) as competing:
        with pytest.raises(sqlite3.OperationalError) as locked:
            competing.execute("BEGIN IMMEDIATE")
        assert locked.value.sqlite_errorcode == sqlite3.SQLITE_BUSY


def following(record: AgentRecord, parent: str) -> AgentRecord:
    """``record`` with the receipt that its ``x-reef-parent`` header named (``metadata.parent``)."""
    return replace(record, payload={**record.payload, "metadata": {"parent": parent}})


def long_conversation(
    record_id: str, message_count: int, parent: str | None = None, *, scenario: str = "coding"
) -> AgentRecord:
    """A call of ``scenario`` whose request is the first ``message_count`` messages of one long conversation."""
    messages = [
        {"role": "assistant" if index % 2 else "user", "content": f"message {index}"} for index in range(message_count)
    ]
    record = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"model": "m", "messages": messages, "response": {}},
        agent_record_id=record_id,
    )
    return record if parent is None else following(record, parent)


def node_counts(store) -> tuple[int, int]:
    """The number of trajectory nodes that the SQL data store ``store`` keeps, and the sum of their counts."""
    nodes = store.database.nodes_table
    with store.database.transaction() as connection:
        count, uses = connection.execute(select(func.count(), func.sum(nodes.c.record_count))).one()
    return count, uses or 0


def evaluation_call(turns: int, attempt: int, index: int, status: int = 200, response: object = "reply"):
    """The record item of call ``index`` of attempt ``attempt`` of rollout (0, 0) of evaluation ``e1`` of ``coding``:
    the request of a conversation of ``turns`` turns, with its reply, or ``response`` when it is not ``"reply"``."""
    payload = dict(conversation("unused", turns, scenario="coding").payload)
    reply = payload.pop("response")
    summary = EvaluationCallSummary(
        0, 0, attempt, index, "/v1/chat/completions", status, 10.0 + index, 0.5, None, None, None, 0
    )
    call = EvaluationCall(summary, payload, reply if response == "reply" else response)
    return call, evaluation_call_item("coding", "a1", "e1", call)


def rollout_call(
    task_index: int,
    attempt: int,
    index: int,
    *,
    repeat: int = 0,
    caller: str = "agent",
    status: int = 200,
    tokens: tuple[int | None, int | None] = (3, 2),
    scenario: str = "coding",
) -> NewItem:
    """The record item of call ``index`` of ``caller`` of attempt ``attempt`` of rollout ``(task_index, repeat)`` of
    evaluation ``e1`` of ``scenario``, without bodies."""
    summary = EvaluationCallSummary(
        task_index, repeat, attempt, index, "/v1/chat/completions", status, 10.0, 0.5, *tokens,
        "stop" if status == 200 else None, 0, caller,
    )  # fmt: skip
    return evaluation_call_item(scenario, "a1", "e1", EvaluationCall(summary, None, None))


def run_call(turns: int, session: str, index: int, run_id: str = "r1") -> NewItem:
    """The record item of call ``index`` of session ``session`` of the generation run ``run_id`` of ``coding``: a
    conversation of ``turns`` turns."""
    record = conversation(run_call_id("generation", run_id, session, index), turns, scenario="coding")
    summary = CallSummary(index, "/v1/chat/completions", 200, 10.0 + index, 0.5)
    return run_call_item(replace(record, artifact_id="a1"), "generation", run_id, session, asdict(summary))


def benchmark_task(tmp_path, name: str, *benchmarks: str, **metadata) -> NewItem:
    """The task item ``name`` in ``benchmarks``, with a directory of one file."""
    directory = tmp_path / "tasks" / name
    directory.mkdir(parents=True)
    (directory / "instruction.md").write_text(f"Do {name}.\n")
    return NewItem(name, directory, {"kind": "task", "benchmarks": list(benchmarks), **metadata})


def last_use_sequence(store, scenario: str) -> int:
    """The sequence of the newest use by ``scenario`` of an item of acme, or 0 when it has none."""
    uses = store.uses.page("acme", scenario, kinds=ITEM_KINDS, content=False)
    assert len(uses) < MAX_QUERY_LIMIT, "the page holds every use"
    return uses[-1].sequence if uses else 0


def uses_of(store, scenario: str, after: int = 0, kind: str = "task") -> list[tuple[str, str, str | None]]:
    """Each use by ``scenario`` of an item of ``kind`` of acme after ``after``, in use order: item, split, held set."""
    uses = store.uses.page("acme", scenario, kinds=(kind,), after=after, content=False)
    assert [use.sequence for use in uses] == sorted({use.sequence for use in uses}), "each use has its own sequence"
    return [(use.item.item_id, use.split, use.held_set) for use in uses]


def install_external_retention(store):
    """Archive in the current store without scheduling automatic purge."""
    from reef.storage.data.deleted_items import ItemLifecycle

    class Policy(ItemLifecycle):
        def archive(self, owner, item_ids):
            return store.deactivate_many(owner, item_ids)

        def purge_at(self, item):
            return None

    store.deleted_items.lifecycle = Policy()


def inference_record(record_id: str, body: str, *, scenario: str = "coding") -> NewItem:
    return record_item(
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.INFERENCE,
            payload={
                "model": "m",
                "messages": [{"role": "user", "content": f"{record_id}:{body}"}],
                "response": {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            },
            agent_record_id=record_id,
            created_at=1.0,
        )
    )


def rewrite_as_version_14(store) -> None:
    """Give the open ``store`` the tables and the content that a Reef of version 14 would have written: each call of a
    trajectory node holds all its token IDs, in the row or in the segment line, and no row holds them apart."""
    database = store.database
    nodes = database.nodes_table
    prefix = "" if nodes.schema is None else f"{nodes.schema}."
    with database.transaction(read_only=True) as connection:
        rows = connection.execute(select(nodes).order_by(nodes.c.node_sequence)).mappings().all()
        changes = []
        for row in rows:
            owner, sequence = row["owner"], row["node_sequence"]
            content = database.trajectory_nodes(owner).contents(connection, [sequence])[sequence]
            texts = database.trajectory_nodes(owner).texts(connection, [row])[sequence]
            call = json.loads(content.call_json)
            if content.token_ids is not None:
                call = attach_token_ids(call, content.token_ids)
            older = NodeTexts(texts.entries_json, texts.shape_json, trajectory_json(call), None)
            changes.append((row, older))
    for row, older in changes:
        values = {"body_bytes": older.size(), "tokens_json": None, "token_marks": None}
        if row["segment_id"] is None:
            values |= {"call_json": older.call_json}
        else:
            (place,) = database.write_segment(database.partition(row["owner"]), [older.line()])
            values |= {
                "segment_id": place.segment_id, "segment_offset": place.offset, "segment_length": place.length
            }  # fmt: skip
        with database.transaction() as connection:
            connection.execute(nodes.update().where(nodes.c.node_sequence == row["node_sequence"]).values(**values))
    with database.transaction() as connection:
        for column in ("tokens_json", "token_marks"):
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_record_node DROP COLUMN {column}")
        connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 14")
