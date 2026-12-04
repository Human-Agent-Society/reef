"""The decision interface's values: each event and decision reads back from its JSON, and each refuses bad values."""

from __future__ import annotations

import json

import pytest
from tests.support.trajectories import recorded_trajectory

from reef.core.activation import MadeArtifact
from reef.core.evaluation import PolicyEvaluation, PolicyHarness, PolicyModel, RolloutScore, RolloutScores
from reef.core.job_data import JobOutcome
from reef.core.records_types import AgentRecord, RequestType
from reef.core.training_request import TrainingRequest
from reef.recipe.interface import (
    Activate,
    ArtifactEvaluated,
    ArtifactMade,
    CallFinished,
    CallModel,
    GenerateTasks,
    JobEnded,
    JobPlan,
    JobPlanEntry,
    KeepInactive,
    LogMetrics,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    PutState,
    RecordArrived,
    SamplePatch,
    SampleSet,
    ServedChanged,
    SkipRecords,
    StartJob,
    TeacherFromSample,
    TimePassed,
    TrainingRequested,
    decision_from_json,
    event_from_json,
)
from reef.samples.staleness import ServedArtifacts

RECORD = AgentRecord.create(
    scenario="demo",
    request_type=RequestType.REPORT,
    payload={"score": 1.0},
    agent_record_id="report-1",
    created_at=12.5,
    references=("call-1",),
    artifact_id="artifact-1",
)
EVALUATION = PolicyEvaluation(
    PolicyHarness("terminus-2"),
    PolicyModel("demo"),
    RolloutScores((("task", (RolloutScore.scored(1.0), RolloutScore.failed())),)),
)
PLAN = JobPlan(
    (
        JobPlanEntry("sample-1", group="g", patch=SamplePatch({"reward": 0.5}, ("call-1",))),
        JobPlanEntry(
            "sample-2",
            patch=SamplePatch(teacher=TeacherFromSample("sample-1", ({"role": "user", "content": "again"},))),
        ),
    )
)
EVENTS = [
    RecordArrived(RECORD),
    RecordArrived(RECORD, replay=True),
    TimePassed(100.0),
    ServedChanged(ServedArtifacts(("artifact-1", "artifact-2"), frozenset({"artifact-3"}), 4)),
    JobEnded("job-1", JobOutcome("job-1", "slime", "finished", {"loss": 0.5})),
    ArtifactMade("artifact-2", MadeArtifact("harness", frozenset({"skill"}))),
    ArtifactEvaluated("artifact-2", EVALUATION),
    TrainingRequested(TrainingRequest("make it shorter", "session-1", "artifact-1", id="request-1")),
    CallFinished("call-9", result={"choices": []}),
    CallFinished("call-9", error="the model refused the request"),
]
DECISIONS = [
    MakeSamples(("call-1", "report-1"), (SampleSet("report-1", (recorded_trajectory("call-1", {}, 1.0),)),)),
    MakeSamples(("report-2",), (SampleSet("report-2", ()),), stale=True),
    MakeNamedSample("task-7", recorded_trajectory("call-1", {}, 0.0)),
    SkipRecords(("report-3",), "no score"),
    MarkStale(("sample-1",)),
    StartJob(PLAN, {"objective": "sft"}, request_id="request-1"),
    Activate("artifact-2"),
    KeepInactive("artifact-2"),
    CallModel("call-9", "judge", {"messages": [{"role": "user", "content": "rate it"}]}),
    GenerateTasks("call-10", {"round": 1}),
    PutState("rounds", {"done": 3}),
    LogMetrics("coral", {"reward_min": 0.0, "siblings": 4}),
]


@pytest.mark.unit
@pytest.mark.parametrize("event", EVENTS, ids=lambda event: event.kind)
def test_an_event_reads_back_from_its_json(event):
    assert event_from_json(json.loads(json.dumps(event.to_json()))) == event


@pytest.mark.unit
@pytest.mark.parametrize("decision", DECISIONS, ids=lambda decision: decision.kind)
def test_a_decision_reads_back_from_its_json(decision):
    assert decision_from_json(json.loads(json.dumps(decision.to_json()))) == decision


@pytest.mark.unit
def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown recipe event kind"):
        event_from_json({"kind": "nothing"})
    with pytest.raises(ValueError, match="unknown recipe decision kind"):
        decision_from_json({"kind": "nothing"})


@pytest.mark.unit
def test_a_job_plan_names_each_sample_once_and_its_teachers_among_them():
    with pytest.raises(ValueError, match="at least one sample"):
        JobPlan(())
    with pytest.raises(ValueError, match="names each sample once"):
        JobPlan((JobPlanEntry("sample-1"), JobPlanEntry("sample-1")))
    with pytest.raises(ValueError, match="which the job plan does not hold"):
        JobPlan((JobPlanEntry("sample-1", patch=SamplePatch(teacher=TeacherFromSample("sample-9"))),))
    with pytest.raises(ValueError, match="sets the teacher once"):
        SamplePatch({"teacher": {}}, teacher=TeacherFromSample())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: MakeSamples((), (SampleSet("a", ()),)), "record_ids is a non-empty tuple"),
        (lambda: MakeSamples(("a", "a"), (SampleSet("a", ()),)), "distinct"),
        (lambda: MakeSamples(("a",), ()), "the IDs of sets is a non-empty tuple"),
        (lambda: SkipRecords(("a",), ""), "reason is a non-empty string"),
        (lambda: CallFinished("call-1"), "a result or an error"),
        (lambda: CallFinished("call-1", result={}, error="no"), "a result or an error"),
        (lambda: LogMetrics("coral", {"x": float("nan")}), "finite number"),
        (lambda: TimePassed(float("inf")), "finite number of seconds"),
    ],
)
def test_a_value_refuses_what_its_definition_excludes(build, message):
    with pytest.raises(ValueError, match=message):
        build()
