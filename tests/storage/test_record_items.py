"""Record items (RFC #1028): each inference and report of a scenario is an item of the scenario's owner."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import asdict, replace
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.model_calls import CallSummary
from reef.core.trajectory.atif import make_trajectory
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.item_kinds import copied_record
from reef.storage.data.items import ScenarioArchivedError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.record_items import (
    ItemRecordStore,
    RunCallStore,
    evaluation_call_item,
    record_item,
    run_call_summary,
    run_session_calls,
    run_session_trajectories,
    used_record,
    used_records_named,
)
from reef.storage.scenario.records import AppendResult, RecordConflictError, RecordStore
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.data import reads
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.storage.sql.tables import batches
from tests.support.conversations import conversation


def record(record_id: str, request_type: RequestType = RequestType.REPORT, **payload) -> AgentRecord:
    return AgentRecord.create(
        scenario="math", request_type=request_type, payload=payload, agent_record_id=record_id, created_at=1.0
    )


def test_a_record_item_keeps_the_record_and_says_where_it_came_from():
    served = AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload={"tokens": [1, 2], "artifact_id": "artifact-1"},
        agent_record_id="i1",
        created_at=1.0,
        artifact_id="artifact-1",
    )
    item = record_item(served)
    assert item.item_id == "math/i1"
    assert item.content == {
        "agent_record_id": "i1",
        "request_type": "inference",
        "payload": {"tokens": [1, 2], "artifact_id": "artifact-1"},
        "created_at": 1.0,
        "references": [],
        "artifact_id": "artifact-1",
    }
    assert item.metadata == {
        "kind": "record",
        "scenarios": {"math": "train"},
        "origin": {"scenario": "math", "artifact_id": "artifact-1"},
    }
    assert record_item(record("r1", score=1.0)).metadata["origin"] == {
        "scenario": "math",
        "artifact_id": None,
    }


def test_a_copy_in_another_scenario_names_the_copies_of_its_references():
    inference = record_item(record("i1", RequestType.INFERENCE, tokens=[1]))
    report = record_item(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"score": 1.0, "references": ["i1"]},
            agent_record_id="r1",
            created_at=2.0,
        )
    )
    assert copied_record(inference.item_id, inference.content, "math", "code").agent_record_id == "math/i1"
    copy = copied_record(report.item_id, report.content, "math", "code")
    assert (copy.scenario, copy.references, copy.payload["references"]) == ("code", ("math/i1",), ["math/i1"])
    # A copy in its origin names the items themselves too.
    own = copied_record(report.item_id, report.content, "math", "math")
    assert (own.agent_record_id, own.references) == ("math/r1", ("math/i1",))
    for item_id, content, reason in [
        ("other/r1", report.content, "has the ID"),
        ("math/r1", {**report.content, "request_type": "train"}, "'inference' or 'report'"),
        ("math/r1", {**report.content, "extra": 1}, "exactly the keys"),
        ("math/r1", {**report.content, "created_at": "now"}, "created_at"),
    ]:
        with pytest.raises(ValueError, match=reason):
            copied_record(item_id, content, "math", "code")


def test_another_scenario_of_the_owner_reads_the_records_it_uses_and_stores_no_copy(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(None, task_files)
    with closing(SQLiteScenarioStorage(tmp_path / "records", task_files=task_files, data=data)) as storage:
        for scenario in ("math", "code"):
            storage.write_settings(scenario, ScenarioSettings(owner="acme"))
        with closing(storage.open("math")) as session:
            session.records.append(record("i1", RequestType.INFERENCE, tokens=[1]))
            session.records.append(record("r1", score=1.0, references=["i1"]))
        data.update("acme", ["math/i1", "math/r1"], {"scenarios": {"code": "train"}})
        with closing(storage.open("code")) as session:
            used = used_record(data, "acme", "code", "math/r1")
            assert (used.agent_record_id, used.references, used.scenario) == ("math/r1", ("math/i1",), "code")
            assert session.records.read("code", "math/r1") is None, "the scenario stores no copy"
            assert [item.item_id for item in data.query("acme", ItemFilter())] == ["math/i1", "math/r1"]

            # A scenario does not read its own items as records of another scenario.
            assert used_record(data, "acme", "math", "math/i1") is None

            # The origin keeps its record items. Another scenario can drop them, and the read stops at once.
            with pytest.raises(ValueError, match="stays in 'math'"):
                data.update("acme", ["math/r1"], {"scenarios": {"math": None}})
            data.update("acme", ["math/i1", "math/r1"], {"scenarios": {"code": None}})
            assert used_record(data, "acme", "code", "math/r1") is None
            assert used_record(data, "acme", "code", "math/i1") is None


@pytest.fixture
def item_records(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(None, task_files)
    with closing(task_files), closing(data):
        yield ItemRecordStore(data, "acme", "math", data.scenario_generation("acme", "math"))


def plain(record_id: str, *references: str) -> AgentRecord:
    return AgentRecord.create(
        agent_record_id=record_id,
        scenario="math",
        request_type=RequestType.REPORT if references else RequestType.INFERENCE,
        payload={"value": record_id},
        references=references,
        created_at=123.0,
    )


def test_a_scenario_reads_and_retries_its_records_as_record_items(item_records):
    original = plain("first")
    assert item_records.existing_receipt(original) is None
    assert item_records.append_result(original) == AppendResult(original, True)
    retry = replace(original, created_at=456.0)
    assert item_records.append_result(retry) == AppendResult(original, False)
    assert item_records.existing_receipt(retry) == original
    with pytest.raises(RecordConflictError):
        item_records.existing_receipt(replace(original, payload={"value": "changed"}))
    with pytest.raises(RecordConflictError):
        item_records.append(replace(original, payload={"value": "changed"}))
    with pytest.raises(ValueError, match="scenario 'math'"):
        item_records.append(replace(original, scenario="code"))

    calls = [conversation(f"call-{turns}", turns) for turns in range(1, 4)]
    report = plain("report", "first")
    for item in (*calls, report):
        item_records.append(item)
    assert item_records.replay("math") == (original, *calls, report)
    page = item_records.replay_page("math", limit=1)
    sequence = page[0][0]
    assert page[0][1] == original
    assert item_records.replay_page("math", after_sequence=sequence, limit=1)[0][1] == calls[0]
    assert item_records.replay("math", offset=4, limit=1) == (report,)
    assert item_records.count("math") == 5
    assert item_records.count("math", request_type=RequestType.REPORT) == 1
    assert item_records.count("math", after_sequence=sequence) == 4
    assert [stored.item for stored in item_records.audit_page("math", request_type=RequestType.REPORT)] == [report]
    assert item_records.read_for_audit("math", "report").item == report
    assert item_records.read("math", "missing") is None
    assert item_records.read("code", "first") is None and item_records.replay("code") == ()
    assert item_records.last_sequence("math") == item_records.read_for_audit("math", "report").sequence


def test_a_record_that_is_deleted_while_its_artifact_is_read_has_no_entry(item_records, monkeypatch):
    for item in (conversation("call-1", 1), conversation("call-2", 2)):
        item_records.append(item)
    read_many = item_records.read_many

    def after_a_delete(scenario, record_ids):
        item_records.data.delete("acme", "math/call-1")
        return read_many(scenario, record_ids)

    monkeypatch.setattr(item_records, "read_many", after_a_delete)
    assert item_records.artifact_ids("math", ["call-1", "call-2"]) == {"call-2": None}


def test_a_read_of_many_records_gives_what_a_read_of_each_gives(item_records):
    data = item_records.data
    first_call = conversation("call-1", 1)
    report = plain("report", "call-3")
    for item in (first_call, conversation("call-2", 2), conversation("call-3", 3), report):
        item_records.append(item)
    wanted = ["call-3", "missing", "call-1", "report", "call-3"]
    assert item_records.read_many("math", wanted) == {
        record_id: item_records.read("math", record_id) for record_id in ("call-3", "call-1", "report")
    }
    assert item_records.read_many("code", wanted) == {}
    served = replace(conversation("call-4", 4), artifact_id="artifact-1")
    item_records.append(served)
    # A client can store a record whose payload alone names the artifact.
    named = record_item(record("named", RequestType.INFERENCE, artifact_id="artifact-2"))
    assert named.content is not None
    unnamed = {**named.metadata, "origin": {"scenario": "math", "artifact_id": None}}
    data.create("acme", [replace(named, content={**named.content, "artifact_id": None}, metadata=unnamed)])
    wanted += ["call-4", "named"]
    artifacts = {"call-3": None, "call-1": None, "report": None, "call-4": "artifact-1", "named": "artifact-2"}
    assert item_records.artifact_ids("math", wanted) == artifacts
    # The metadata gives what the records give, which a store without metadata reads.
    assert RecordStore.artifact_ids(item_records, "math", wanted) == artifacts
    assert item_records.artifact_ids("code", wanted) == {}
    # Scenario code uses a call and the report: it reads them with the IDs and the references of their origin.
    data.scenario_generation("acme", "code")
    data.update("acme", ["math/call-1", "math/report"], {"scenarios": {"code": "train"}})
    used = used_records_named(data, "acme", "code", ["math/report", "math/call-2", "call-1", "math/call-1"])
    assert used == {
        "math/call-1": replace(first_call, agent_record_id="math/call-1", scenario="code"),
        "math/report": replace(report, agent_record_id="math/report", scenario="code", references=("math/call-3",)),
    }
    assert used_record(data, "acme", "code", "math/call-2") is None
    assert used_records_named(data, "acme", "math", ["math/call-1"]) == {}, "a scenario's own items are no copies"


def test_a_batch_of_records_stores_all_or_none_and_a_repeat_is_a_retry(item_records):
    first, second = plain("first"), plain("second")
    with pytest.raises(RecordConflictError):
        item_records.append_many([first, second, replace(first, payload={"changed": True})])
    assert item_records.count("math") == 0
    assert item_records.append_many([first, second, first]) == (
        AppendResult(first, True),
        AppendResult(second, True),
        AppendResult(first, False),
    )
    assert item_records.append_many([replace(first, created_at=9.0)]) == (AppendResult(first, False),)
    with pytest.raises(RecordConflictError):
        item_records.append_many([plain("third"), replace(first, payload={"changed": True})])
    assert item_records.read("math", "third") is None


def test_an_archive_ends_the_writes_of_the_open_records_and_the_loss_is_the_data_stores(item_records):
    data = item_records.data
    item_records.append(plain("first"))
    assert data.record_retention.prune(0) == 1
    assert item_records.loss("math").record_count == 1
    data.delete_scenario("acme", "math")
    with pytest.raises(ScenarioArchivedError):
        item_records.append(plain("late"))
    assert item_records.replay("math") == ()


def test_the_calls_of_a_runs_session_are_record_items_that_the_scenario_never_reads(item_records):
    data = item_records.data
    session = RunCallStore(data, "acme", "math", "generation", "r1", "s1", artifact_id="a1")
    session.append(CallSummary(0, "/v1/chat/completions", 200, 10.0, 0.5), dict(conversation("unused", 1).payload))
    # The generation of the scenario ends: the next call is written for the new one.
    data.delete_scenario("acme", "math")
    failed = CallSummary(1, "/v1/chat/completions", 502, 11.0, 0.1)
    session.append(failed, dict(conversation("unused", 2).payload))
    assert session.item_id(1) == "math/generation:r1:s1:1"
    kept = data.query("acme", ItemFilter(kind="record", id_prefix="math/generation:r1:s1:"))
    assert [item.item_id for item in kept] == [session.item_id(0), session.item_id(1)]
    assert [item.content["created_at"] for item in kept] == [10.0, 11.0]
    assert kept[1].content["payload"] == conversation("unused", 2).payload
    assert kept[1].metadata["origin"] == {
        "scenario": "math",
        "artifact_id": "a1",
        "source": "generation",
        "run": {"id": "r1", "session": "s1"},
        "call": asdict(failed),
    }
    [bare] = data.read_many("acme", [session.item_id(1)], content=False)
    assert run_call_summary(bare) == failed
    assert data.record_links("acme", [session.item_id(1)])[session.item_id(1)].parent == session.item_id(0)
    assert ItemRecordStore(data, "acme", "math", data.scenario_generation("acme", "math")).replay("math") == ()
    with pytest.raises(ValueError, match=r"origin\.run"):
        RunCallStore(data, "acme", "math", "generation", "r:1", "s1").append(
            CallSummary(0, "/v1/chat/completions", 200, 10.0, 0.5), {"response": None}
        )


def test_run_call_store_falls_back_for_unencodable_bodies(item_records):
    data = item_records.data
    session = RunCallStore(data, "acme", "math", "generation", "r2", "s1", artifact_id="a1")
    payload = {
        "messages": [{"role": "user", "content": "hi\ud83d"}],
        "response": {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok\ud83d"}}]},
    }
    session.append(CallSummary(0, "/v1/chat/completions", 200, 10.0, 0.5), payload)
    stored = data.read("acme", session.item_id(0))
    assert stored is not None and stored.content is not None
    raw_record = stored.content["payload"]["raw_record"]
    assert raw_record["encoding"] == "ascii_json"
    assert r"\ud83d" in raw_record["request_json"]
    assert r"\ud83d" in raw_record["response_json"]
    assert stored.content["payload"]["response"] == {}


@pytest.mark.parametrize("reason", ["stop\ud83d", "st\0op"], ids=["surrogate", "nul"])
def test_run_call_store_sanitizes_invalid_finish_reason_in_fallback_metadata(tmp_path, reason):
    task_files = LocalTaskFileStore(tmp_path / "tasks")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "data", task_files)) as data:
        session = RunCallStore(data, "acme", "math", "generation", "r4", "s1", artifact_id="a1")
        payload = {
            "messages": [{"role": "user", "content": "hi"}],
            "response": {
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": reason}]
            },
        }
        summary = CallSummary(0, "/v1/chat/completions", 200, 10.0, 0.5, finish_reason=reason)
        session.append(summary, payload)
        stored = data.read("acme", session.item_id(0))
        assert stored is not None and stored.content is not None
        assert stored.metadata["origin"]["call"]["finish_reason"] is None
        raw_record = stored.content["payload"]["raw_record"]
        assert raw_record["encoding"] == "ascii_json"
        assert raw_record["response_json"].isascii()
        assert json.loads(raw_record["response_json"])["choices"][0]["finish_reason"] == reason
        assert stored.content["payload"]["response"] == {}


def test_a_session_of_a_run_reads_as_one_trajectory_for_each_conversation(item_records):
    data = item_records.data
    session = RunCallStore(data, "acme", "math", "generation", "r1", "s1")
    other = RunCallStore(data, "acme", "math", "generation", "r1", "s10")

    def call(store: RunCallStore, index: int, turns: int, status: int = 200, **changes) -> None:
        payload = {**conversation("unused", turns).payload, **changes}
        store.append(CallSummary(index, "/v1/chat/completions", status, 10.0 + index, 0.5), payload)

    call(session, 0, 1)
    # A title call has another system prompt, so it is a conversation of its own.
    call(session, 1, 1, messages=[{"role": "system", "content": "You are a title generator."}])
    call(session, 2, 2)
    # A failed call takes no part, and the next call still continues the conversation.
    call(session, 3, 3, status=502)
    call(session, 4, 3)
    call(other, 0, 2)

    assert [item.item_id for item in run_session_calls(data, "acme", "math", "generation", "r1", "s1")] == [
        session.item_id(index) for index in range(5)
    ]
    main, title = run_session_trajectories(data, "acme", "math", "generation", "r1", "s1")
    assert main["extra"]["reef"]["run"] == {
        "source": "generation",
        "id": "r1",
        "session": "s1",
        "conversation": 0,
        "calls": [0, 2, 4],
    }
    assert title["extra"]["reef"]["run"]["calls"] == [1] and title["extra"]["reef"]["run"]["conversation"] == 1
    # The trajectory is that of the three linked calls, as a scenario's own calls give it.
    linked = [
        conversation(f"generation:r1:s1:{index}", turns, scenario="math") for index, turns in ((0, 1), (2, 2), (4, 3))
    ]
    assert main["steps"] == make_trajectory(linked).trajectory["steps"]
    bare = list(run_session_trajectories(data, "acme", "math", "generation", "r1", "s1", include_records=False))
    assert "records" not in bare[0]["extra"]["reef"] and "records" in main["extra"]["reef"]
    # The session ``s1:child`` is another session, though its IDs start with those of ``s1``.
    call(RunCallStore(data, "acme", "math", "generation", "r1", "s1:child"), 0, 4)
    assert len(run_session_calls(data, "acme", "math", "generation", "r1", "s1")) == 5
    assert [
        found["extra"]["reef"]["run"]["calls"]
        for found in run_session_trajectories(data, "acme", "math", "generation", "r1", "s1:child")
    ] == [[0]]

    # Two calls with one request, and a third that names the first as the call it follows.
    branched = RunCallStore(data, "acme", "math", "generation", "r1", "s3")
    call(branched, 0, 1)
    call(branched, 1, 1)
    call(branched, 2, 2, metadata={"parent": "generation:r1:s3:0"})
    runs = [
        found["extra"]["reef"]["run"]["calls"]
        for found in run_session_trajectories(data, "acme", "math", "generation", "r1", "s3")
    ]
    assert [0, 2] in runs
    [only] = run_session_trajectories(data, "acme", "math", "generation", "r1", "s10")
    assert only["extra"]["reef"]["run"]["calls"] == [0]
    assert list(run_session_trajectories(data, "acme", "math", "generation", "r1", "s2")) == []


def test_a_scenarios_records_and_its_trainers_never_read_its_evaluation_calls(item_records):
    data = item_records.data
    own = conversation("call-1", 1)
    item_records.append(own)
    request = dict(conversation("unused", 2).payload)
    response = request.pop("response")
    summary = EvaluationCallSummary(0, 0, 1, 0, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0)
    call = evaluation_call_item("math", "a1", "e1", EvaluationCall(summary, request, response))
    data.create("acme", [call], generation=item_records.generation)
    assert data.read("acme", call.item_id) is not None
    assert item_records.replay("math") == (own,)
    assert item_records.count("math") == 1 and item_records.count("math", request_type=RequestType.INFERENCE) == 1
    assert item_records.read("math", "e1:0:0:1:0") is None
    assert item_records.last_sequence("math") == item_records.read_for_audit("math", "call-1").sequence
    assert item_records.trajectory("math", "e1:0:0:1:0") == ()
    assert item_records.trajectory("math", "call-1") == ("call-1",)
    assert used_record(data, "acme", "code", call.item_id) is None
    assert tuple(data.uses.record_watermarks("acme")) == ("math",)


@pytest.mark.integration
def test_trajectory_query_cost_stays_constant_as_repeated_retention_changes_both_paths(
    item_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlalchemy.event

    chain = [f"call-{i}" for i in range(1, 7)]
    for turns, name in enumerate(chain, start=1):
        item_records.append(conversation(name, turns))
    statements: list[str] = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    def queries_for(name: str) -> int:
        statements.clear()
        assert item_records.trajectory("math", name) == tuple(chain[: chain.index(name) + 1])
        assert not any("content_json" in sql for sql in statements)
        return len(statements)

    engine = item_records.data.database.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", capture)
    try:
        links = item_records.links("math", ["call-6"])
        assert links["call-6"].parent == "call-5"
        assert not any("content_json" in sql for sql in statements)

        single = queries_for("call-2")
        assert queries_for("call-6") == single
        statements.clear()
        assert item_records.trajectories("math", ["call-3", "call-6", "missing"]) == {
            "call-3": tuple(chain[:3]),
            "call-6": tuple(chain),
        }
        assert len(statements) == single
        assert not any("content_json" in sql for sql in statements)

        # Force one ID per query. Losing an ancestor must not add a query per remaining link.
        monkeypatch.setattr(reads, "batches", lambda values: batches(values, 1))
        for removed in ("call-3", "call-5", "call-1"):
            assert item_records.data.delete(item_records.owner, f"math/{removed}")
            chain.remove(removed)
            assert item_records.trajectory("math", removed) == ()
            assert queries_for("call-2") == queries_for("call-4") == queries_for("call-6")
            statements.clear()
            assert item_records.trajectories("math", [removed, "call-6", removed, "call-4"]) == {
                "call-4": tuple(chain[: chain.index("call-4") + 1]),
                "call-6": tuple(chain),
            }
            assert not any("content_json" in sql for sql in statements)
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", capture)


# Fixes: aa1f37cdf
@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.integers(1, 6), st.lists(st.integers(0, 20), min_size=1, max_size=40))
@example(2, [1, 2, 4, 1, 8, 13, 2, 3])
def test_replay_pages_unique_ids_again_after_retention_without_returning_deleted_records(page, ids):
    from pathlib import Path
    from unittest.mock import Mock

    from reef.storage.scenario import record_items

    with (
        TemporaryDirectory() as directory,
        pytest.MonkeyPatch.context() as patch,
        closing(LocalTaskFileStore(Path(directory) / "tasks")) as files,
        closing(SQLiteDataStore(None, files)) as data,
    ):
        records = ItemRecordStore(data, "acme", "math", data.scenario_generation("acme", "math"))
        records.append_many([plain(f"r{i}") for i in range(10)])
        wanted = [f"r{i}" for i in ids]
        expected = {name: records.read("math", name) for name in wanted if int(name[1:]) < 10}
        read = Mock(wraps=data.read_many)
        patch.setattr(data, "read_many", read)
        patch.setattr(record_items, "RECORD_PAGE_SIZE", page)

        def replay(names, kept):
            read.reset_mock()
            assert records.read_many("math", names) == kept
            pages = [call.args[1] for call in read.call_args_list]
            assert all(0 < len(batch) <= page for batch in pages)
            assert [item for batch in pages for item in batch] == [f"math/{name}" for name in dict.fromkeys(names)]

        replay(wanted, expected)
        for name in list(expected)[::2]:
            assert data.delete("acme", f"math/{name}")
            del expected[name]
        replay(list(reversed(wanted)), expected)
