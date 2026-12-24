"""The decision interface's values: each event and decision reads back from its JSON, and each refuses bad values."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from reef.control.recipe.interface.algorithm import RecipeFacts, RecipeProgress, SampleSummary
from reef.control.recipe.interface.decisions import (
    LogMetrics,
    MakeSamples,
    RequestSamples,
    SampleSet,
    SaveTaskResults,
    SkipRecords,
    StartEvaluation,
    StorePublishedTasks,
    WithdrawSamples,
    WriteTaskDocuments,
)
from reef.control.recipe.interface.events import CallFinished, JobEnded, SamplesMade, TimePassed, TrainingModeChanged
from reef.core.work.samples import MadeSet, SetToMake
from reef.protocol.records import RequestType
from reef.protocol.training.job_data import JobOutcome
from reef.samples.generated_tasks.settings import GenerationSettings
from reef.samples.generated_tasks.training import TaskToStore
from reef.storage.data.tasks import StoredTask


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
    for summary in (
        SampleSummary("upload-1", "trajectory", "g", "upload"),
        SampleSummary("upload-1", "trajectory", "g", "upload", digest="ab" * 32),
    ):
        assert SampleSummary.from_json(json.loads(json.dumps(summary.to_json()))) == summary
    with pytest.raises(ValueError, match="digest is a non-empty string or None"):
        SampleSummary("s", "task", None, "imported", digest="")
    with pytest.raises(ValueError, match="origin is recipe, upload or imported"):
        SampleSummary("s", "task", None, "elsewhere")


@pytest.mark.unit
def test_an_evaluation_request_of_a_recipe_names_no_start_id() -> None:
    with pytest.raises(ValueError, match="names no start_id"):
        StartEvaluation("call-1", {"artifact_id": "artifact-1", "start_id": "mine"})
    with pytest.raises(ValueError, match="call_id"):
        StartEvaluation("", {"artifact_id": "artifact-1"})
