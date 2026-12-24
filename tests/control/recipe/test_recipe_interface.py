"""The decision interface's values: each event and decision reads back from its JSON, and each refuses bad values."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
from tests.support.trajectories import recorded_trajectory

from reef.control.recipe.activation import ScenarioActivation
from reef.control.recipe.interface.algorithm import RecipeFacts, RecipeProgress, SampleSummary
from reef.control.recipe.interface.decisions import (
    Activate,
    CallModel,
    GenerateTasks,
    KeepInactive,
    LogMetrics,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    ProcessTrajectories,
    PutState,
    RequestSamples,
    RequestTraining,
    SampleSet,
    SaveTaskResults,
    SkipRecords,
    StartEvaluation,
    StartJob,
    StorePublishedTasks,
    WithdrawSamples,
    WriteTaskDocuments,
    decision_from_json,
)
from reef.control.recipe.interface.events import (
    ArtifactEvaluated,
    ArtifactMade,
    CallFinished,
    CommandGiven,
    JobEnded,
    JobSlotFree,
    RecordArrived,
    RecordsConsumed,
    SampleServiceStarted,
    SamplesMade,
    ServedChanged,
    TimePassed,
    TrainingModeChanged,
    TrainingRequested,
    event_from_json,
)
from reef.control.recipe.interface.plan import JobPlan, JobPlanEntry, SamplePatch
from reef.control.recipe.rounds.training import round_request_id
from reef.core.activation import MadeArtifact
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.index import RecordLink
from reef.core.work.samples import MadeSet, SetToMake
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobOutcome
from reef.samples.generated_tasks.results import TaskRolloutResult
from reef.samples.generated_tasks.settings import GenerationSettings
from reef.samples.generated_tasks.training import TaskToStore
from reef.samples.staleness import ServedArtifacts
from reef.storage.data.tasks import StoredTask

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
        JobPlanEntry("sample-2", patch=SamplePatch(trajectory={"schema_version": "ATIF-v1.4", "steps": []})),
    ),
    left_out=("sample-3",),
)
EVENTS = [
    RecordArrived(RECORD),
    RecordArrived(RECORD, replay=True),
    RecordArrived(RECORD, link=RecordLink("call-0", 3)),
    RecordArrived(RECORD, link=RecordLink(None, 0)),
    TimePassed(100.0),
    TrainingModeChanged("manual"),
    SampleServiceStarted(),
    ServedChanged(ServedArtifacts(("artifact-1", "artifact-2"), frozenset({"artifact-3"}), 4)),
    JobEnded("job-1", JobOutcome("job-1", "slime", "finished", {"loss": 0.5})),
    JobEnded("job-2", JobOutcome("job-2", "slime", "finished"), request_id="request-1", artifact_id="artifact-3"),
    JobEnded(
        "job-3", JobOutcome("job-3", "slime", "finished"), request_id="recipe:0::step:1", recipe_call_id="step:1"
    ),
    ArtifactMade("artifact-2", MadeArtifact("harness", frozenset({"skill"}))),
    ArtifactEvaluated("artifact-2", EVALUATION),
    ArtifactEvaluated("artifact-3", EVALUATION, 0.5),
    ArtifactMade("artifact-4", MadeArtifact("weights"), "request-1"),
    ArtifactEvaluated("artifact-4", EVALUATION, 0.5, "request-1"),
    ArtifactEvaluated("artifact-5", EVALUATION, 0.5, source_uri="s3://bucket/tree"),
    TrainingRequested(TrainingRequest("make it shorter", "session-1", "artifact-1", id="request-1")),
    RecordsConsumed(("report-3", "call-4")),
    JobSlotFree("scenario:data:3", 8),
    JobSlotFree("scenario:data:4", None),
    SamplesMade(
        (SetToMake("report-1", "report", ("call-1", "report-1")), SetToMake("call-2", "record", ("call-2",))),
        (MadeSet("report-1", "ready", (recorded_trajectory("call-1", {}, 1.0),)), MadeSet("call-2", "missing")),
    ),
    CallFinished("call-10", error="cancelled", request_id="request-1"),
    CallFinished("call-9", result={"choices": []}),
    CallFinished("call-9", error="the model refused the request"),
    CommandGiven("stop"),
    CommandGiven("retry", {"restart": True}),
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
    RequestSamples((SetToMake("call-3", "trajectory", ("call-2", "call-3"), "call-4"),)),
    GenerateTasks("call-10", {"round": 1}),
    ProcessTrajectories("call-13", {"evaluation_id": "e1", "steps": [{"operator": "score"}]}),
    RequestTraining("call-12", {"text": "round 1", "sets": [{"name": "round-1"}], "train_from": "artifact-1"}),
    StartEvaluation("call-11", {"artifact_id": "artifact-2", "harness": {"name": "terminus-2"}}),
    SaveTaskResults(
        (
            TaskRolloutResult("task-a", (1.0, 0.0)),
            TaskRolloutResult("task-b", error="no sandbox", infrastructure_failure=True),
        )
    ),
    StorePublishedTasks(
        (
            TaskToStore(3, StoredTask("task-a", "train", "a" * 64)),
            TaskToStore(3, StoredTask("task-a", "train", "a" * 64), 2),
        )
    ),
    WriteTaskDocuments((("use/task-a/job-1", '{"rewards": []}'), ("review/0", "{}"))),
    WithdrawSamples(("tasks.generated-tasks.task-b@1",)),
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
def test_a_job_plan_names_each_sample_once_and_a_patch_replaces_a_trajectory_alone():
    with pytest.raises(ValueError, match="names each sample once"):
        JobPlan((JobPlanEntry("sample-1"), JobPlanEntry("sample-1")))
    with pytest.raises(ValueError, match="no sample of an entry"):
        JobPlan((JobPlanEntry("sample-1"),), left_out=("sample-1",))
    with pytest.raises(ValueError, match="sets nothing else in it"):
        SamplePatch({"reward": 1.0}, trajectory={"steps": []})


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
        (lambda: JobEnded("j", JobOutcome("j", "slime", "finished"), recipe_call_id=""), "recipe_call_id"),
        (lambda: JobEnded("j", JobOutcome("j", "slime", "finished"), recipe_call_id="c"), "requires a request_id"),
        (lambda: LogMetrics("coral", {"x": float("nan")}), "finite number"),
        (lambda: TimePassed(float("inf")), "finite number of seconds"),
        (lambda: TrainingModeChanged("nightly"), "training_mode is auto or manual"),
        (lambda: RequestSamples(()), "the IDs of sets is a non-empty tuple"),
        (lambda: SaveTaskResults(()), "the task names of results"),
        (lambda: TaskToStore(0, StoredTask("task-a", "eval", "a" * 64)), "not a train task"),
        (lambda: StorePublishedTasks((TaskToStore(0, StoredTask("task-a", "train", "a" * 64)),) * 2), "distinct"),
        (lambda: WriteTaskDocuments((("", "x"),)), "the keys of documents"),
        (lambda: WithdrawSamples(()), "sample_ids"),
        (lambda: SamplesMade((SetToMake("a", "record", ("a",)),), ()), "each with what the service made"),
        (lambda: SamplesMade((SetToMake("a", "record", ("a",)),), (MadeSet("b", "missing"),)), "names the set's ID"),
    ],
)
def test_a_value_refuses_what_its_definition_excludes(build, message):
    with pytest.raises(ValueError, match=message):
        build()


GENERATION = GenerationSettings(
    generator={"module": "tests.support:Generator", "config": {"k": 1}},
    description="math tasks",
    generation_attempts=2,
    generation_failure_limit=3,
    generation_deadline_seconds=math.inf,
    eval_fraction=0.25,
    split_seed=7,
    validation_concurrency=1,
)


FACTS = RecipeFacts(
    training_modes=frozenset({"auto", "manual"}),
    request_types=frozenset({RequestType.INFERENCE, RequestType.REPORT}),
    accepts_trajectories=True,
    accepts_imported_tasks=False,
    reads_requests=False,
    buffer_size=4,
    job_samples=2,
    max_job_samples=None,
    builds_job_data_in_batches=False,
    model_call_concurrency=0,
    samples_class="reef.plugins.samples:Samples",
    generation=None,
    jobs_class="reef.plugins.samples:NoJobData",
    task_jobs_only=False,
)


@pytest.mark.unit
def test_recipe_facts_read_back_from_their_json_and_refuse_what_their_definition_excludes():
    assert RecipeFacts.from_json(json.loads(json.dumps(FACTS.to_json()))) == FACTS
    generating = replace(FACTS, generation=GENERATION)
    assert RecipeFacts.from_json(json.loads(json.dumps(generating.to_json()))) == generating
    commanded = replace(FACTS, commands=frozenset({"retry", "stop"}))
    assert RecipeFacts.from_json(json.loads(json.dumps(commanded.to_json()))) == commanded
    with pytest.raises(ValueError, match="commands is a set of non-empty strings"):
        replace(FACTS, commands=frozenset({""}))
    for change, message in (
        ({"training_modes": frozenset()}, "training_modes is a non-empty subset"),
        ({"training_modes": frozenset({"nightly"})}, "training_modes is a non-empty subset"),
        ({"request_types": frozenset()}, "request_types is a non-empty set"),
        ({"reads_requests": 1}, "reads_requests is a bool"),
        ({"buffer_size": 0}, "buffer_size is a positive integer or None"),
        ({"job_samples": True}, "job_samples is a positive integer or None"),
        ({"model_call_concurrency": -1}, "model_call_concurrency is a non-negative integer"),
        ({"samples_class": "Samples"}, "samples_class is a package.module:ClassName"),
        ({"jobs_class": "Jobs"}, "jobs_class is a package.module:ClassName"),
        ({"task_jobs_only": 1}, "task_jobs_only is a bool"),
        ({"generation": {}}, "generation is GenerationSettings or None"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(FACTS, **change)


@pytest.mark.unit
def test_recipe_progress_reads_back_from_its_json_and_refuses_what_its_definition_excludes():
    progress = RecipeProgress(2.5, True, {"waiting": 3, "rate": 0.5})
    assert RecipeProgress.from_json(json.loads(json.dumps(progress.to_json()))) == progress
    assert RecipeProgress(None, False, {}).to_json() == {
        "due_in_seconds": None,
        "background_work": False,
        "metrics": {},
    }
    for arguments, message in (
        ((-1.0, False, {}), "due_in_seconds is a non-negative finite number or None"),
        ((float("inf"), False, {}), "due_in_seconds is a non-negative finite number or None"),
        ((None, 1, {}), "background_work is a bool"),
        ((None, False, {"waiting": True}), "metrics maps names to numbers"),
    ):
        with pytest.raises(ValueError, match=message):
            RecipeProgress(*arguments)


@pytest.mark.unit
def test_a_sample_summary_reads_back_from_its_json_and_refuses_an_unknown_origin():
    summary = SampleSummary("upload-1", "trajectory", "g", "upload")
    assert SampleSummary.from_json(json.loads(json.dumps(summary.to_json()))) == summary
    with pytest.raises(ValueError, match="origin is recipe, upload or imported"):
        SampleSummary("s", "task", None, "elsewhere")


@pytest.mark.unit
def test_a_plan_writes_the_job_data_of_the_stored_samples_with_their_groups_and_patches():
    first = recorded_trajectory("call-1", {}, 1.0)
    second = recorded_trajectory("call-2", {}, 0.0)
    plan = JobPlan(
        (
            JobPlanEntry("b", patch=SamplePatch({"reward": 0.5}, ("call-9",))),
            JobPlanEntry("a", group="job-group"),
        )
    )
    data = plan.job_data({"a": first, "b": second}, {"a": None, "b": "stored-group"}, "demo:data:1")
    assert data.data_id == "demo:data:1"
    assert data.samples[0].metadata["reward"] == 0.5
    assert data.samples[0].source_agent_record_ids == ("call-9",)
    assert data.samples[0].group_id == "stored-group"
    assert data.samples[1] == replace(first, group_id="job-group")


@pytest.mark.unit
def test_the_scenario_activation_answers_each_artifact_event_as_its_rule_decides():
    made = ArtifactMade("s:commit:3", MadeArtifact("weights"))
    assert ScenarioActivation(AlwaysActivate()).handle(made) == Activate("s:commit:3")
    assert ScenarioActivation(NeverActivate()).handle(made) == KeepInactive("s:commit:3")
    evaluated = ScenarioActivation(EvaluatedActivation(0.6))
    assert evaluated.reads_scores() and evaluated.handle(made) == KeepInactive("s:commit:3")
    # The evaluated activation reads the mean by the request's weighting, not the plain mean of the rollouts (1.0).
    assert evaluated.handle(ArtifactEvaluated("a1", EVALUATION, 0.5)) == KeepInactive("a1")
    assert evaluated.handle(ArtifactEvaluated("a1", EVALUATION, 0.7)) == Activate("a1")
    assert evaluated.handle(ArtifactEvaluated("a1", EVALUATION, None)) == KeepInactive("a1")
    # One of the two rollouts of EVALUATION has a score: a required share of 0.5 activates, and a higher one does not.
    event = ArtifactEvaluated("a1", EVALUATION, 0.7)
    assert ScenarioActivation(EvaluatedActivation(0.6, 0.5)).handle(event) == Activate("a1")
    assert ScenarioActivation(EvaluatedActivation(0.6, 0.75)).handle(event) == KeepInactive("a1")
    # The rule has no say in what a recipe round trained; it decides on the artifact of any other request.
    for request_id, decision in ((round_request_id("0" * 32, "job"), KeepInactive), ("request-1", Activate)):
        assert ScenarioActivation(AlwaysActivate()).handle(replace(made, request_id=request_id)) == decision(
            "s:commit:3"
        )
        assert evaluated.handle(replace(event, request_id=request_id)) == decision("a1")
    with pytest.raises(ValueError, match="mean_score is a finite number or None"):
        ArtifactEvaluated("a1", EVALUATION, float("nan"))


@pytest.mark.unit
def test_an_evaluation_request_of_a_recipe_names_no_start_id() -> None:
    with pytest.raises(ValueError, match="names no start_id"):
        StartEvaluation("call-1", {"artifact_id": "artifact-1", "start_id": "mine"})
    with pytest.raises(ValueError, match="call_id"):
        StartEvaluation("", {"artifact_id": "artifact-1"})
