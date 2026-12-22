"""``FinishedRunSamples``: one unscored trace sample of each recorded model call that ends a run, and none of a
call in the middle of a run."""

from __future__ import annotations

from pathlib import Path

from tests.support.harness_jobs import PI_SEED
from tests.support.records import recorded_call

from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.trajectory.atif import make_trajectory, source_record_id
from reef.harness.adapters import get_adapter
from reef.samples.context import PipelineContext
from reef.train.harness_backend.methods.reasoning_bank.algorithm import ReasoningBank
from reef.train.harness_backend.workspace import Workspace


def test_each_call_that_ends_a_run_is_one_sample_and_one_job_as_the_method_reads_a_run(tmp_path: Path) -> None:
    calls = [
        recorded_call("i1", "fix the parser", calls_tool=True),
        recorded_call("i2", "fix the parser"),
        recorded_call("i3", None),
        recorded_call("i4", "sum the column"),
    ]
    stages = PipelineSettings.from_setting(
        {"samples": {"module": "reef.samples.traces:FinishedRunSamples"}},
        spec=HarnessEvolutionRecipe.pipeline_spec(),
        environ={},
    )
    processor = TrainingPipeline.of(stages, PipelineContext("s"))
    for call in calls:
        processor.push(call)
    # A call that ends with a tool call, and a call without a user prompt, make no sample. Each run is one job.
    made = []
    while processor.ready(1):
        data = processor.build_job_data(1)
        made.append([source_record_id(sample) for sample in data.samples])
        processor.job_data.acknowledge(data.data_id)
    assert made == [["i2"], ["i4"]]
    # The built-in reasoning_bank reads the same calls as runs when a job holds every call, as with
    # InferenceSamples.
    workspace = Workspace.create(
        tmp_path / "step",
        history_dir=tmp_path / "history",
        step=1,
        tree=PI_SEED,
        descriptor=get_adapter("pi"),
        tasks=(),
        repeats=0,
        task_directories=False,
        samples=[make_trajectory((call,)) for call in calls],
    )
    runs = ReasoningBank.from_config({}).runs_of(workspace.traces())
    assert [trace.record for trace in runs] == ["i2", "i4"]
