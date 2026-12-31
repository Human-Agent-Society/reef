"""A scenario's records are record items in the data store (RFC #1028, RFC #1219)."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

from tests.support.trajectory_uploads import dispatcher_for, upload_live

from reef.control.dispatcher import Dispatcher
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.queries import ItemFilter


def report(record_id: str) -> AgentRecord:
    return AgentRecord.create(
        scenario="s", request_type=RequestType.REPORT, payload={"score": 1.0}, agent_record_id=record_id
    )


def record_item_ids(dispatcher: Dispatcher, count: int) -> list[str]:
    """The IDs of the record items of owner ``s``, after ``count`` of them exist."""
    deadline = time.monotonic() + 10
    while len(items := dispatcher.data.store.query("s", ItemFilter(kind="record"))) < count:
        if time.monotonic() > deadline:
            raise AssertionError(f"{len(items)} of {count} record items exist")
        time.sleep(0.02)
    return [item.item_id for item in items]


def test_each_accepted_report_becomes_a_record_item(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    try:
        dispatcher.lifecycle.registry.get_or_create("s")
        dispatcher.records.accept_record(report("r1"))
        dispatcher.records.accept_record(report("r2"))
        assert record_item_ids(dispatcher, 2) == ["s/r1", "s/r2"]
        (item,) = dispatcher.data.store.query("s", ItemFilter(kind="record"), limit=1)
        assert item.scenarios == {"s": "train"}
    finally:
        dispatcher.close()


def test_another_scenario_of_the_owner_reads_an_item_that_names_it_and_stores_no_copy(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    try:
        for scenario in ("s", "t"):
            dispatcher.lifecycle.registry.get_or_create(scenario)
        dispatcher.settings.set_scenario_owner("t", "s")
        dispatcher.records.accept_record(report("r1"))
        record_item_ids(dispatcher, 1)
        dispatcher.data.store.update("s", ["s/r1"], {"scenarios": {"t": "train"}})
        dispatcher.settings.sync_items("s", ["t"])
        with dispatcher.lifecycle.access.locked("t") as current:
            assert current.store.records.read("t", "s/r1") is None, "t stores no copy"
            assert current.used_record("s/r1").payload == {"score": 1.0}

        # Without the use, the read stops.
        dispatcher.data.store.update("s", ["s/r1"], {"scenarios": {"t": None}})
        with dispatcher.lifecycle.access.locked("t") as current:
            assert current.used_record("s/r1") is None
        dispatcher.data.store.update("s", ["s/r1"], {"scenarios": {"t": "train"}})

        # Archiving t releases the item; the record stays an item of its origin.
        dispatcher.lifecycle.delete_scenario("t")
        dispatcher.lifecycle.sweeper.sweep()
        (item,) = dispatcher.data.store.query("s", ItemFilter(kind="record"))
        assert item.scenarios == {"s": "train"}

        # Deleting the origin releases its record items too: no scenario reads them.
        dispatcher.lifecycle.delete_scenario("s")
        dispatcher.lifecycle.sweeper.sweep()
        (item,) = dispatcher.data.store.query("s", ItemFilter(kind="record"))
        assert item.scenarios == {}
        assert dispatcher.data.store.query("s", ItemFilter(scenario="s")) == ()
    finally:
        dispatcher.close()


def evaluation_call(index: int) -> EvaluationCall:
    summary = EvaluationCallSummary(0, 0, 1, index, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0)
    return EvaluationCall(summary, {"messages": []}, {"choices": []})


def test_the_calls_of_an_evaluation_read_the_scenarios_generation_once_and_again_after_its_end(
    tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    try:
        for scenario in ("s", "t"):
            dispatcher.lifecycle.registry.get_or_create(scenario)
        dispatcher.settings.set_scenario_owner("t", "s")
        data = dispatcher.data.store
        reads: list[str] = []
        generation = data.scenario_generation

        def counted(owner: str, scenario: str) -> str:
            reads.append(scenario)
            return generation(owner, scenario)

        monkeypatch.setattr(data, "scenario_generation", counted)
        for index in range(3):
            dispatcher.lifecycle.candidates.add_evaluation_call("t", "e1", "a1", evaluation_call(index))
        assert reads == ["t"]
        assert len(data.query("s", ItemFilter(kind="record"))) == 3
        # The end of the generation refuses the next call once; the call is kept in the new generation.
        data.delete_scenario("s", "t")
        dispatcher.lifecycle.candidates.add_evaluation_call("t", "e1", "a1", evaluation_call(3))
        assert reads == ["t", "t"]
        assert "t/e1:0:0:1:3" in {item.item_id for item in data.query("s", ItemFilter(kind="record"))}
        # A scenario with its default owner can still take another, so each call reads its data again.
        dispatcher.lifecycle.candidates.add_evaluation_call("s", "e2", "a1", evaluation_call(0))
        dispatcher.lifecycle.candidates.add_evaluation_call("s", "e2", "a1", evaluation_call(1))
        assert reads == ["t", "t", "s", "s"]
    finally:
        dispatcher.close()


def test_add_evaluation_call_stores_fallback_for_unencodable_body(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    try:
        dispatcher.lifecycle.registry.get_or_create("s")
        bad = EvaluationCall(
            evaluation_call(0).summary,
            {"messages": [{"role": "user", "content": "hi\ud83d"}]},
            {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok\ud83d"}}]},
        )
        dispatcher.lifecycle.candidates.add_evaluation_call("s", "e1", "a1", bad)
        data = dispatcher.data.store
        [stored] = data.query("s", ItemFilter(kind="record"))
        assert stored.content is not None
        raw_record = stored.content["payload"]["raw_record"]
        assert raw_record["encoding"] == "ascii_json"
        assert r"\ud83d" in raw_record["request_json"]
        assert r"\ud83d" in raw_record["response_json"]
        assert stored.content["payload"]["response"] == {}
    finally:
        dispatcher.close()


def test_add_evaluation_call_sanitizes_surrogate_finish_reason_in_fallback_metadata(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    try:
        dispatcher.lifecycle.registry.get_or_create("s")
        summary = replace(evaluation_call(0).summary, finish_reason="stop\ud83d")
        bad = EvaluationCall(
            summary,
            {"messages": [{"role": "user", "content": "hi"}]},
            {
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop\ud83d"}
                ]
            },
        )
        dispatcher.lifecycle.candidates.add_evaluation_call("s", "e1", "a1", bad)
        data = dispatcher.data.store
        [stored] = data.query("s", ItemFilter(kind="record"))
        assert stored.metadata["origin"]["call"]["finish_reason"] is None
        assert stored.content is not None
        raw_record = stored.content["payload"]["raw_record"]
        assert raw_record["encoding"] == "ascii_json"
        assert r"stop\ud83d" in raw_record["response_json"]
        assert stored.content["payload"]["response"] == {}
    finally:
        dispatcher.close()


def test_add_evaluation_call_sanitizes_nul_finish_reason_in_fallback_metadata(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    try:
        dispatcher.lifecycle.registry.get_or_create("s")
        summary = replace(evaluation_call(0).summary, finish_reason="st\0op")
        bad = EvaluationCall(
            summary,
            {"messages": [{"role": "user", "content": "hi"}]},
            {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "st\0op"}]},
        )
        dispatcher.lifecycle.candidates.add_evaluation_call("s", "e1", "a1", bad)
        data = dispatcher.data.store
        [stored] = data.query("s", ItemFilter(kind="record"))
        assert stored.metadata["origin"]["call"]["finish_reason"] is None
        assert stored.content is not None
        raw_record = stored.content["payload"]["raw_record"]
        assert raw_record["encoding"] == "ascii_json"
        assert json.loads(raw_record["response_json"])["choices"][0]["finish_reason"] == "st\0op"
        assert stored.content["payload"]["response"] == {}
    finally:
        dispatcher.close()
