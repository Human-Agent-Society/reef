"""Control checks a report before it stores it."""

from __future__ import annotations

import pytest
from tests.support.coordination import memory_coordination

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def _dispatcher() -> Dispatcher:
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    ).start()


def _report_record(agent_record_id: str, payload: dict) -> AgentRecord:
    return AgentRecord.create(
        scenario="workload",
        request_type=RequestType.REPORT,
        agent_record_id=agent_record_id,
        payload=payload,
    )


def test_a_refused_report_is_not_stored_and_its_id_stays_free(dispatcher_stack) -> None:
    dispatcher = dispatcher_stack.enter_context(_dispatcher())
    for scenario_name, record_id, request_type in (
        ("other", "foreign", RequestType.INFERENCE),
        ("workload", "report-source", RequestType.REPORT),
    ):
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario=scenario_name, request_type=request_type, agent_record_id=record_id, payload={}
            )
        )
    scenario = dispatcher.lifecycle.registry.get_or_create("workload")
    # The source goes to the store directly: the check reads the store, not what the trainer read.
    scenario.records.append(
        AgentRecord.create(
            scenario="workload", request_type=RequestType.INFERENCE, agent_record_id="source", payload={}
        )
    )
    for payload, message in (
        ({"references": ["missing"]}, "reference"),
        ({"references": ["foreign"]}, "reference"),
        ({"references": ["report-source"]}, "reference"),
        ({"references": ["source", "source"]}, "reference"),
        ({"metadata": {"training": {"eligible": True}}}, "eligible"),
        ({"metadata": {"training": {"eligible": False}}}, "eligible"),
        ({"score": True}, "score must be a number"),
        ({"score": "0.5"}, "score must be a number"),
    ):
        with pytest.raises(ReportValidationError, match=message):
            dispatcher.records.accept_record(_report_record("feedback", {"score": 1.0, **payload}))
        assert scenario.records.read_for_audit("workload", "feedback") is None, payload
    # A scenario without a report schema takes a report without a score.
    stored = dispatcher.records.accept_record(
        _report_record("feedback", {"feedback": "no score at all", "references": ["source"]})
    )
    assert (stored.agent_record_id, stored.references) == ("feedback", ("source",))
