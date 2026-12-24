"""Record items (RFC #1028): each inference and report of a scenario is an item of the scenario's owner."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, replace

import pytest
from tests.support.conversations import conversation

from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.model_calls import CallSummary
from reef.core.trajectory.atif import make_trajectory
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data import item_kinds as item_kinds_module
from reef.storage.data.item_kinds import copied_record
from reef.storage.data.items import ScenarioArchivedError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario import record_items as record_items_module
from reef.storage.scenario.record_items import (
    ItemRecordStore,
    RunCallStore,
    evaluation_call_item,
    record_item,
    run_call_summary,
    run_session_calls,
    run_session_trajectories,
    used_record,
    used_records,
    used_records_named,
)
from reef.storage.scenario.records import AppendResult, RecordConflictError
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.data import reads
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.storage.sql.tables import batches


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
            cursor, records = used_records(data, "acme", "code")
            assert [item.agent_record_id for item in records] == ["math/i1", "math/r1"]
            assert records[1].references == ("math/i1",) and records[1].scenario == "code"
            assert used_records(data, "acme", "code", after_sequence=cursor) == (cursor, ()), "nothing new"
            assert used_record(data, "acme", "code", "math/r1").references == ("math/i1",)
            assert session.records.read("code", "math/r1") is None, "the scenario stores no copy"
            assert [item.item_id for item in data.query("acme", ItemFilter())] == ["math/i1", "math/r1"]

            # A scenario does not read its own items as records of another scenario.
            assert used_records(data, "acme", "math")[1] == ()
            assert used_record(data, "acme", "math", "math/i1") is None

            # The origin keeps its record items. Another scenario can drop them, and the read stops at once.
            with pytest.raises(ValueError, match="stays in 'math'"):
                data.update("acme", ["math/r1"], {"scenarios": {"math": None}})
            data.update("acme", ["math/i1", "math/r1"], {"scenarios": {"code": None}})
            assert used_records(data, "acme", "code")[1] == ()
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
    assert used_records(data, "acme", "code")[1] == () and used_record(data, "acme", "code", call.item_id) is None
    assert tuple(data.uses.record_watermarks("acme")) == ("math",)


@pytest.mark.unit
def test_trajectory_checks_existence_without_reading_record_content(item_records, monkeypatch: pytest.MonkeyPatch):
    data = item_records.data
    item_records.append(conversation("call-1", 1))
    content_flags: list[bool] = []
    read_many = data.read_many

    def spy_read_many(owner: str, item_ids, *, content: bool = True):
        content_flags.append(content)
        return read_many(owner, item_ids, content=content)

    def fail_read(owner: str, item_id: str):
        pytest.fail(f"trajectory() must not call data.read({item_id!r}) with content")

    monkeypatch.setattr(data, "read_many", spy_read_many)
    monkeypatch.setattr(data, "read", fail_read)
    assert item_records.trajectory("math", "call-1") == ("call-1",)
    assert item_records.trajectory("math", "missing") == ()
    assert content_flags == [False, False]


@pytest.mark.unit
def test_append_many_hashes_fresh_record_once_and_skips_empty_read_many(item_records, monkeypatch: pytest.MonkeyPatch):
    data = item_records.data
    record_items_digest = record_items_module.record_digest
    item_kinds_digest = item_kinds_module.record_digest
    conflict_loop_digests = 0
    store_write_digests = 0
    read_many_calls: list[list[str]] = []
    real_read_many = data.read_many

    def spy_conflict_digest(content):
        nonlocal conflict_loop_digests
        conflict_loop_digests += 1
        return record_items_digest(content)

    def spy_store_digest(content):
        nonlocal store_write_digests
        store_write_digests += 1
        return item_kinds_digest(content)

    def spy_read_many(owner: str, item_ids, *, content: bool = True):
        ids = list(item_ids)
        read_many_calls.append(ids)
        return real_read_many(owner, ids, content=content)

    monkeypatch.setattr(record_items_module, "record_digest", spy_conflict_digest)
    monkeypatch.setattr(item_kinds_module, "record_digest", spy_store_digest)
    monkeypatch.setattr(data, "read_many", spy_read_many)

    fresh = plain("fresh")
    assert item_records.append(fresh) == fresh
    assert conflict_loop_digests == 0
    assert store_write_digests == 1
    assert read_many_calls == []

    # Same ID with identical content (different created_at) still passes as a retry without reading back.
    batch_first = plain("batch-item")
    batch_retry = replace(batch_first, created_at=999.0)
    assert item_records.append_many([batch_first, batch_retry]) == (
        AppendResult(batch_first, True),
        AppendResult(batch_first, False),
    )
    assert conflict_loop_digests == 2
    assert store_write_digests == 2
    assert read_many_calls == []

    # Same ID with differing content raises RecordConflictError.
    with pytest.raises(RecordConflictError):
        item_records.append_many([plain("conflict"), replace(plain("conflict"), payload={"value": "other"})])
    assert item_records.read("math", "conflict") is None

    # Retrying an already-stored record calls read_many with that ID.
    read_many_calls.clear()
    assert item_records.append_many([replace(fresh, created_at=456.0)]) == (AppendResult(fresh, False),)
    assert read_many_calls == [["math/fresh"]]


@pytest.mark.unit
def test_append_new_record_hashes_once_and_skips_empty_read_many(item_records, monkeypatch: pytest.MonkeyPatch):
    from reef.storage.scenario import record_items as record_items_module

    digest_calls = 0
    original_digest = record_items_module.record_digest

    def counting_digest(content):
        nonlocal digest_calls
        digest_calls += 1
        return original_digest(content)

    read_many_calls: list[list[str]] = []
    original_read_many = item_records.data.read_many

    def spy_read_many(owner: str, item_ids, *, content: bool = True):
        batch = list(item_ids)
        read_many_calls.append(batch)
        return original_read_many(owner, batch, content=content)

    monkeypatch.setattr(record_items_module, "record_digest", counting_digest)
    monkeypatch.setattr(item_records.data, "read_many", spy_read_many)

    item_records.append(plain("fresh"))
    assert digest_calls == 0
    assert read_many_calls == []
    assert item_records.data.read_many("acme", []) == ()


@pytest.mark.unit
def test_trajectory_reads_use_constant_queries_and_skip_content_json(
    item_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlalchemy.event

    for turns in range(1, 7):
        item_records.append(conversation(f"call-{turns}", turns))
    statements: list[str] = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    engine = item_records.data.engine
    sqlalchemy.event.listen(engine, "before_cursor_execute", capture)
    try:
        statements.clear()
        links = item_records.links("math", ["call-6"])
        assert links["call-6"].parent == "call-5"
        assert not any("content_json" in sql for sql in statements)

        statements.clear()
        one = item_records.trajectory("math", "call-2")
        one_count = len(statements)
        assert one == ("call-1", "call-2")
        assert not any("content_json" in sql for sql in statements)

        statements.clear()
        deep = item_records.trajectory("math", "call-6")
        assert deep == ("call-1", "call-2", "call-3", "call-4", "call-5", "call-6")
        assert len(statements) == one_count
        assert not any("content_json" in sql for sql in statements)

        statements.clear()
        batched = item_records.trajectories("math", ["call-3", "call-6", "missing"])
        assert batched == {
            "call-3": ("call-1", "call-2", "call-3"),
            "call-6": ("call-1", "call-2", "call-3", "call-4", "call-5", "call-6"),
        }
        assert len(statements) == one_count

        # An ancestor that retention removed is left out, and its lookup takes no query of its own.
        monkeypatch.setattr(reads, "batches", lambda values: batches(values, 1))
        assert item_records.data.delete(item_records.owner, "math/call-3")
        statements.clear()
        assert item_records.trajectory("math", "call-2") == ("call-1", "call-2")
        short_count = len(statements)
        statements.clear()
        assert item_records.trajectory("math", "call-6") == ("call-1", "call-2", "call-4", "call-5", "call-6")
        assert len(statements) == short_count
    finally:
        sqlalchemy.event.remove(engine, "before_cursor_execute", capture)
