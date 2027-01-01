"""CPU contract tests for the Slime training component: one Slime rollout per job, on the component's own workers.

The actor and critic groups are fakes that record what they train and write
the checkpoint directories Slime's writers write, so no GPU, Ray worker or
Megatron import takes part. The component reads the module-level Ray import
of its batch processor, so the suite needs Ray installed.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import types
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support.chat_templates import CharTemplate
from tests.support.grouped_pg import PG_FAMILY, PgAlgorithm
from tests.support.job_data import job_data_ref
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.slime_component import (
    FakeTrainGroup,
    RecordingBatchProcessor,
    checkpoint_storage,
    finished,
    install_slime_parser_stubs,
)
from tests.support.slime_stack import Stack, batch_for, parameters, worker_args
from tests.support.trajectories import policy_trajectory

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import DirectoryFiles
from reef.core.snapshot import RootSource
from reef.core.trajectory.atif import trajectory_reward
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat
from reef.execution.executor import base
from reef.execution.executor.base import ExecutorFuture
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData, trajectories
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError, ScenarioRoot
from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState
from reef.train.local_jobs import CHECKPOINTS_FILE
from reef.train.objectives import TrainingSignal, next_steps
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    START_STATE,
    SlimeRound,
    SlimeStart,
    published_start,
    write_published_start,
    write_rollout_start,
)
from reef.train.slime_backend.jobs import DRIVER_ERROR_FILE, ROLLOUT_FILE, continued_rollout_id
from reef.train.slime_backend.objectives.base import SlimeAlgorithm, TrainResult
from reef.train.slime_backend.objectives.distill import algorithm as distill_algorithm
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.opd.algorithm import OpdSettings
from reef.train.slime_backend.objectives.sft import SftAlgorithm
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters import startup
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.batches import TrainingBatchProcessor, check_step_counts, rank_step_counts
from reef.train.slime_backend.reef_adapters.preflight import PYTORCH_ALLOCATOR_ENVS, SLIME_EXPANDABLE_SEGMENTS_ENV
from reef.train.slime_backend.reef_adapters.slime_arguments import (
    configure_reef_loss_args as configure_reef_loss_args_real,
)
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    CheckpointStorage,
    RetentionSettings,
    _allocated_bytes,
    checkpoint_record_path,
    retention_options,
    write_hf_export_marker,
)
from reef.train.slime_backend.rollout_group import SERVING_FILE, serving_config_digest, serving_session_args
from reef.train.slime_backend.runner import SlimeJobRunner, start_slime_runner
from reef.train.slime_backend.settings import SlimeSettings, settings_from_json, settings_to_json

#: A policy algorithm over the suite's ``pg`` family, named by dotted reference like a cookbook method's.
REWARD_OBJECTIVE = "tests.slime_backend.test_slime_component:RewardObjective"
#: The algorithm of the critic-only family below, by dotted reference.
CRITIC_WARMUP_OBJECTIVE = "tests.slime_backend.test_slime_component:CriticWarmupObjective"
#: The chunked family's algorithm, by dotted reference.
CHUNKED_OBJECTIVE = "tests.slime_backend.test_slime_component:ChunkedObjective"
WARMUP = LearningRateSchedule("warmup", 1e-4, warmup_steps=4)


class RewardObjective(PgAlgorithm):
    """Every sample's reward as its advantage, over Slime's policy loss."""

    name = "test-reward-pg"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        advantages = tuple(trajectory_reward(item) for item in trajectories(batch))
        return TrainingSignal("train", {"steps": next_steps(state)}, {}, advantages)


class SkipObjective(SftAlgorithm):
    """Skips every job's data; the data of a job whose ID starts with ``count`` adds one to ``skips``. Its loss family
    is its base's, ``sft``."""

    name = "test-skip"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        if batch.data_id.startswith("count"):
            return TrainingSignal("skip", {"skips": int(state.get("skips", 0)) + 1}, {"skipped": 1})
        return TrainingSignal("skip", dict(state), {"skipped": 1})


#: The skipping algorithm, by dotted reference.
SKIP_OBJECTIVE = "tests.slime_backend.test_slime_component:SkipObjective"


class CriticWarmupFamily(SlimeAlgorithm):
    """A supervised family trained as a critic-only warmup step: the actor never steps."""

    loss_family = "test-critic-warmup"
    loss_type = "sft_loss"
    advantages = "forbidden"

    def validate_specific_args(self, args, source):
        pass

    def train(self, rollout_id, rollout_data_refs, *, actor_group, critic_group, resolve):
        return TrainResult([], actor_trained=False)


class CriticWarmupObjective(CriticWarmupFamily):
    """``CriticWarmupFamily`` under its family's name, with a state that counts the jobs and no metrics."""

    name = "test-critic-warmup"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        return TrainingSignal("train", {"steps": next_steps(state)}, {})


class ChunkedFamily(SlimeAlgorithm):
    """A supervised test family that changes prompt lengths before batch admission.

    ``build_rollout_data`` takes policy samples for one save chunk. It raises
    ``ValueError`` unless ``external_step_sizes == [3]`` and
    ``rollout_ids == [0, 1, 2]``. It returns the policy rollout data and
    prepends token 0 to each row whose reward is greater than 1.
    """

    loss_family = "test-chunked-sft"
    loss_type = "sft_loss"
    advantages = "forbidden"

    def validate_specific_args(self, args, source):
        """Accept the base algorithm's validated arguments."""

    def build_rollout_data(self, payload: Mapping[str, Any], samples: Sequence) -> dict:
        if payload["external_step_sizes"] != [3] or payload["rollout_ids"] != [0, 1, 2]:
            raise ValueError("expected one rebased training chunk")
        data = super().build_rollout_data(payload, samples)
        data["tokens"] = [
            [0, *tokens] if reward > 1 else tokens
            for tokens, reward in zip(data["tokens"], data["rewards"], strict=True)
        ]
        return data


class ChunkedObjective(ChunkedFamily):
    """``ChunkedFamily`` under its family's name, with a state that counts the jobs and no metrics."""

    name = "test-chunked-sft"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        return TrainingSignal("train", {"steps": next_steps(state)}, {})


def submitted_data(data: JobData) -> dict[str, Any]:
    """The data of a job file that ``LocalJobComponent.submit`` wrote: the job data reference with its local path and
    the local paths of its tasks."""
    ref = job_data_ref(data)
    return {**ref.to_dict(), "path": str(ref.path), "task_paths": [str(path) for path in ref.task_paths]}


@pytest.fixture
def stacks():
    """Build stacks and close their components after the test."""
    built: list[Stack] = []

    def build(tmp_path: Path, **options: Any) -> Stack:
        stack = Stack(tmp_path, **options)
        built.append(stack)
        return stack

    yield build
    for stack in built:
        stack.component.close()


# -- One job, one rollout, one checkpoint


@pytest.mark.unit
def test_a_job_trains_one_rollout_and_saves_it_as_the_start_of_the_next_job(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    assert stack.component.facts.name == "slime"

    first = stack.run("sft", step=0)

    assert (first.state, first.metrics["rollout_id"]) == ("finished", 0)
    (checkpoint,) = first.checkpoints
    start = tmp_path / "reef-starts" / "rollout_0"
    # The checkpoint, after the job's two optimizer steps, is the job's start directory; Reef publishes the
    # rollout's Hugging Face export.
    assert (checkpoint.step, checkpoint.path, checkpoint.artifact_path) == (2, str(start), str(tmp_path / "hf" / "0"))
    assert checkpoint.metrics["train/loss"] == 0.5
    assert SlimeStart.read(start) == SlimeStart(0, "sft", {"steps": 1}, None)
    assert json.loads((start / START_STATE).read_text())["rollout_id"] == 0
    assert stack.group.train_calls == [(0, ["packed"])]
    assert stack.group.saved == [(0, True)]
    assert stack.processor.calls[0]["rollout_ids"] == [0, 1]
    # Submitting the same job again does nothing.
    stack.component.submit(
        TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0)),
            parameters("sft"),
            scenario="s",
        )
    )
    assert stack.component.status("job-0") == first

    second = stack.run("sft", step=1)

    assert second.checkpoints[0].path == str(tmp_path / "reef-starts" / "rollout_1")
    # The objective's state continues from the start the job named.
    assert SlimeStart.read(Path(second.checkpoints[0].path)).algorithm_state == {"steps": 2}
    assert [rollout_id for rollout_id, _ in stack.group.train_calls] == [0, 1]


@pytest.mark.integration
@pytest.mark.parametrize("interval", [1, 3, 4, 20])
def test_checkpoint_slices_do_not_copy_the_trained_prefix(tmp_path, stacks, monkeypatch, interval) -> None:
    class StepSizes(list):
        copied = 0

        def __getitem__(self, index):
            result = super().__getitem__(index)
            if isinstance(index, slice):
                self.copied += len(result)
            return result

    sizes = StepSizes()
    prepare = slime_runner.prepare_slime_job

    def track_sizes(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        sizes.extend(prepared.payload["external_step_sizes"])
        return replace(prepared, payload={**prepared.payload, "external_step_sizes": sizes})

    monkeypatch.setattr(slime_runner, "prepare_slime_job", track_sizes)
    stack = stacks(tmp_path, global_batch_size=2)
    stack.component.submit(
        TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0, rewards=(1.0,) * 5)),
            {**parameters("sft"), "save_interval": interval, "scheduling": {"epochs": 3}},
            scenario="s",
        )
    )
    status = finished(stack.component, "job-0")
    assert status.state == "finished", status.error
    expected = [2, 2, 1] * 3
    assert sizes == expected
    assert [call["external_step_sizes"] for call in stack.processor.calls] == [
        expected[i : i + interval] for i in range(0, len(expected), interval)
    ]
    # Allow one copy of the plan and one of each emitted step, regardless of the number of saves.
    assert sizes.copied <= 2 * len(sizes)
    steps = [*range(interval, len(sizes), interval), len(sizes)]
    assert [checkpoint.step for checkpoint in status.checkpoints] == steps
    assert stack.group.saved == [(index, True) for index in range(len(steps))]
    assert [rollout for rollout, _ in stack.group.train_calls] == list(range(len(steps)))
    assert stack.component.loaded_rollout_id == status.metrics["rollout_id"] == len(steps) - 1
    for index, checkpoint in enumerate(status.checkpoints):
        start = tmp_path / "reef-starts" / f"rollout_{index}"
        assert checkpoint.path == str(start)
        # The objective can commit its next state only once all input has trained.
        expected_start = (
            SlimeStart(index, "sft", {"steps": 1}, None)
            if index == len(steps) - 1
            else SlimeStart(index, None, {}, None)
        )
        assert SlimeStart.read(start) == expected_start


@pytest.mark.unit
@pytest.mark.parametrize(
    ("failing_stage", "failure", "trained_steps"),
    [
        ("train", RuntimeError("workers crashed"), 1),
        ("train", JobFailedWithMetricsError("hook failed", {"custom_metric": 7}), 1),
        # The second step trained, and its save failed.
        ("save", RuntimeError("save failed"), 2),
    ],
)
def test_a_failure_after_a_step_reports_the_steps_that_trained(
    tmp_path, stacks, monkeypatch, failing_stage, failure, trained_steps
) -> None:
    stack = stacks(tmp_path)
    train_and_save, save_model = stack.component.train_and_save, stack.group.save_model

    def fail_in_second_step(job, directory, rollout, payload):
        if rollout.step == 2:
            raise failure
        return train_and_save(job, directory, rollout, payload)

    def fail_in_second_save(rollout_id: int, force_sync: bool = False) -> None:
        if rollout_id == 1:
            raise failure
        save_model(rollout_id, force_sync=force_sync)

    if failing_stage == "train":
        monkeypatch.setattr(stack.component, "train_and_save", fail_in_second_step)
    else:
        monkeypatch.setattr(stack.group, "save_model", fail_in_second_save)
    job = TrainingJob(
        "job-0",
        "slime",
        stack.component.base_start,
        job_data_ref(batch_for(0)),
        {**parameters("sft"), "save_interval": 1},
        scenario="s",
    )
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    with pytest.raises(type(failure), match=str(failure)) as caught:
        stack.component.run(job, directory)
    assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == [1]
    if isinstance(caught.value, JobFailedWithMetricsError):
        assert caught.value.metrics == {"custom_metric": 7, "trained_steps": trained_steps}
    else:
        assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": trained_steps}}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("layout", "message"),
    [
        ({"dp_size": 0}, "positive dp_size"),
        ({"dp_size": 1, "vpp_size": 0}, "positive vpp_size"),
        ({"dp_size": 1, "vpp_size": 2}, "positive microbatch_group_size_per_vp_stage"),
        (
            {"dp_size": 1, "vpp_size": 2, "microbatch_group_size_per_vp_stage": 0},
            "positive microbatch_group_size_per_vp_stage",
        ),
    ],
)
def test_the_batch_processor_rejects_an_invalid_pipeline_layout(layout, message):
    args = SlimeArguments(use_dynamic_batch_size=False, micro_batch_size=1, reef_rollout_tensor_dtypes={})
    with pytest.raises(ValueError, match=message):
        TrainingBatchProcessor(args, layout)
    # A single row fits after repairing the rank count and collapsing virtual stages.
    repaired = TrainingBatchProcessor(
        args, {**layout, "dp_size": 1, "vpp_size": 1, "microbatch_group_size_per_vp_stage": 1}
    )
    repaired.check_external_steps({"rollout_ids": [0], "external_step_sizes": [1]}, 0)


@pytest.mark.property
def test_the_fixed_batch_minimum_includes_virtual_pipeline_alignment():
    for ranks, width, group in product((1, 2, 3), (1, 2, 4), (1, 2, 3)):
        processor = TrainingBatchProcessor(
            SlimeArguments(use_dynamic_batch_size=False, micro_batch_size=width, reef_rollout_tensor_dtypes={}),
            {"dp_size": ranks, "vpp_size": 2, "microbatch_group_size_per_vp_stage": group},
        )
        # Independently count fixed-size chunks, allowing a short last chunk.
        for rows in range(1, 2 * ranks * width * group + 2):
            batches = len(range(0, rows, width))
            data = {"rollout_ids": list(range(rows)), "external_step_sizes": [rows]}
            if batches % (ranks * group) == 0:
                processor.check_external_steps(data, 0)
            else:
                message = (
                    f"needs at least {(ranks * group - 1) * width + 1} rows"
                    if batches < ranks * group
                    else f"{rows} rows in {batches} microbatches"
                )
                with pytest.raises(ValueError, match=message):
                    processor.check_external_steps(data, 0)


@pytest.mark.unit
@given(ranks=st.integers(2, 8), half=st.integers(1, 32), step_offset=st.integers(0, 16))
@example(ranks=2, half=2, step_offset=0)
@hypothesis_settings(max_examples=16, deadline=None)
def test_dynamic_admission_detects_alignment_after_native_packing(ranks: int, half: int, step_offset: int) -> None:
    pytest.importorskip("slime.utils.dp_schedule")
    budget = 2 * half
    processor = TrainingBatchProcessor(
        SlimeArguments(
            max_tokens_per_gpu=budget,
            balance_by_flops=False,
            balance_data=False,
            reef_rollout_tensor_dtypes={},
        ),
        {"dp_size": ranks},
    )
    # All but the last two rows occupy a full bin. An extra token forces the second
    # step to use one more bin than ranks, leaving too few rows for an aligned group.
    sizes = [2 * ranks, ranks + 1]
    tokens = [[0] * budget for _ in range(sum(sizes) - 2)] + [[0] * half, [0] * (half + 1)]
    data = {"rollout_ids": list(range(sum(sizes))), "external_step_sizes": sizes, "tokens": tokens}
    with pytest.raises(ValueError, match=f"optimizer step {step_offset + 2} has {ranks + 1} rows"):
        processor.check_external_steps(data, 0, step_offset=step_offset)
    tokens[-1].pop()
    processor.check_external_steps(data, 0, step_offset=step_offset)


@pytest.mark.unit
@pytest.mark.parametrize("last_reward", [1.0, 2.0])
def test_admission_checks_the_custom_family_projection_of_each_save_chunk(tmp_path, stacks, last_reward) -> None:
    pytest.importorskip("slime.utils.dp_schedule")
    stack = stacks(tmp_path, loss_family=CHUNKED_OBJECTIVE, global_batch_size=3)
    stack.processor.args.max_tokens_per_gpu = 6
    stack.processor.args.balance_by_flops = False
    stack.processor.args.balance_data = False
    stack.processor.train_parallel_config.update(dp_size=2, cp_size=1, microbatch_group_size_per_vp_stage=1)
    data = batch_for(0, rewards=(1.0, 1.0, 1.0, last_reward, last_reward, last_reward))
    stack.component.submit(
        TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(data),
            {**parameters(CHUNKED_OBJECTIVE), "save_interval": 1},
            scenario="s",
        )
    )
    status = finished(stack.component, "job-0")
    if last_reward == 1.0:
        assert status.state == "finished", status.error
        assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2]
    else:
        assert status.state == "failed"
        assert "optimizer step 2 has 3 rows" in status.error
        assert not stack.group.train_calls
        assert not status.checkpoints


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dp_size", "remainder", "step_sizes"), [(8, "partial", []), (1, "partial", [16, 1]), (8, "drop", [16])]
)
def test_a_partial_step_must_fit_the_worker_layout(tmp_path, stacks, dp_size, remainder, step_sizes) -> None:
    stack = stacks(tmp_path, global_batch_size=16)
    stack.processor.train_parallel_config["dp_size"] = dp_size
    data = batch_for(0, rewards=(1.0,) * 17)
    stack.component.submit(
        TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(data),
            {**parameters("sft"), "save_interval": 1, "scheduling": {"remainder": remainder}},
            scenario="s",
        )
    )
    status = finished(stack.component, "job-0")
    if step_sizes:
        assert status.state == "finished", status.error
        assert [call["external_step_sizes"] for call in stack.processor.calls] == [[size] for size in step_sizes]
        assert len(status.checkpoints) == len(step_sizes)
    else:
        assert status.state == "failed"
        assert "optimizer step 2 has 1 rows" in status.error
        assert "8 data-parallel ranks needs at least 8 rows" in status.error
        assert not stack.group.train_calls
        assert not status.checkpoints


@pytest.mark.unit
def test_each_rollout_of_a_job_records_the_schedule_progress_up_to_it(tmp_path, stacks) -> None:
    stack = stacks(tmp_path, rank_metrics=[{"_reef_optimizer_updates": 1}])
    stack.component.submit(
        TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0)),
            {**parameters("sft", WARMUP), "save_interval": 1},
            scenario="s",
        )
    )
    status = finished(stack.component, "job-0")

    progress = [SlimeStart.read(Path(checkpoint.path)).schedule_state for checkpoint in status.checkpoints]
    assert progress == [LearningRateScheduleState(WARMUP, 1), LearningRateScheduleState(WARMUP, 2)]


@pytest.mark.unit
@pytest.mark.parametrize("saved", [False, True])
def test_a_finite_reward_mean_survives_an_interrupted_sft_save(tmp_path, stacks, saved) -> None:
    jobs = tmp_path / "reef-jobs" / "job-0"
    write_json(
        jobs / "job.json",
        {
            "scenario": "s",
            "start": str(tmp_path / "reef-starts" / "base"),
            "data": submitted_data(batch_for(0, rewards=(1e308, 1e308))),
            "parameters": parameters("sft"),
        },
    )
    write_json(jobs / ROLLOUT_FILE, {"rollout_id": 0, "step": 2})
    if saved:
        (tmp_path / "hf" / "0").mkdir(parents=True)
        (tmp_path / "megatron" / "iter_0000000").mkdir(parents=True)
    stack = stacks(tmp_path, start_rollout_id=int(saved))
    status = finished(stack.component, "job-0")
    assert status.state == "finished", status.error
    assert len(stack.group.train_calls) == int(not saved)
    assert read_json(stack.storage._record_path(0))["reward"] == 1e308


@pytest.mark.unit
def test_a_restarted_job_continues_after_its_last_saved_rollout(tmp_path, stacks) -> None:
    jobs = tmp_path / "reef-jobs" / "job-0"
    job_parameters = {**parameters("sft"), "save_interval": 1}
    write_json(
        jobs / "job.json",
        {
            "scenario": "s",
            "start": str(tmp_path / "reef-starts" / "base"),
            "data": submitted_data(batch_for(0)),
            "parameters": job_parameters,
        },
    )
    # The job saved and recorded its first rollout before the restart; the restarted workers loaded it.
    first = tmp_path / "reef-starts" / "rollout_0"
    SlimeStart(0, None, {}, None).write(first)
    (tmp_path / "hf" / "0").mkdir(parents=True)
    (tmp_path / "megatron" / "iter_0000000").mkdir(parents=True)
    storage = checkpoint_storage(tmp_path)
    storage.complete("job-0", 0, reward=None)
    write_json(jobs / ROLLOUT_FILE, {"rollout_id": 0, "step": 1})
    write_json(
        jobs / "checkpoints.json",
        {
            "checkpoints": [
                {
                    "step": 1,
                    "path": str(first),
                    "artifact_path": str(tmp_path / "hf" / "0"),
                    "metrics": {},
                    "changed_kinds": [],
                }
            ]
        },
    )

    stack = stacks(tmp_path, start_rollout_id=1, storage=storage)
    status = finished(stack.component, "job-0")

    assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2]
    assert [rollout_id for rollout_id, _ in stack.group.train_calls] == [1]
    assert status.checkpoints[1].path == str(tmp_path / "reef-starts" / "rollout_1")
    assert SlimeStart.read(Path(status.checkpoints[1].path)) == SlimeStart(1, "sft", {"steps": 1}, None)


@pytest.mark.unit
def test_a_packed_job_trains_global_batch_size_packs_per_step(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    scheduling = {"packing_length": 2 * len(trajectories(batch_for(0))[0].training["tokens"])}
    job = TrainingJob(
        "job-0",
        "slime",
        stack.component.base_start,
        job_data_ref(batch_for(0)),
        {**parameters("sft"), "scheduling": scheduling},
        scenario="s",
    )
    stack.component.submit(job)
    status = finished(stack.component, "job-0")

    # The two samples fill one pack, so --global-batch-size 1 trains them in one step.
    assert status.state == "finished" and status.checkpoints[0].step == 1
    assert stack.processor.calls[0]["external_step_sizes"] == [2]


@pytest.mark.unit
def test_a_job_starts_only_from_the_weights_the_workers_hold(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    with pytest.raises(ValueError, match="is not a snapshot that a Slime component published"):
        stack.component.import_start(tmp_path)
    for start, refusal in (
        (tmp_path / "other", "the workers train only from the checkpoints of their own save root"),
        (tmp_path / "reef-starts" / "other", "other is not a Slime start"),
    ):
        job = TrainingJob(
            "elsewhere", "slime", str(start), job_data_ref(batch_for(0)), parameters("sft"), scenario="s"
        )
        with pytest.raises(ValueError, match=refusal):
            stack.component.submit(job)
    other = tmp_path / "reef-starts" / "rollout_5"
    SlimeStart(5, None, {}, None).write(other)
    job = TrainingJob("elsewhere", "slime", str(other), job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
    with pytest.raises(
        ValueError, match="hold the startup weights; they cannot train a job that starts from rollout 5"
    ):
        stack.component.submit(job)
    stack.run("sft", step=0)
    # After a job, the workers hold its rollout: a job from any other start is refused.
    job = TrainingJob("other", "slime", str(other), job_data_ref(batch_for(1)), parameters("sft"), scenario="s")
    with pytest.raises(ValueError, match="hold rollout 0"):
        stack.component.submit(job)
    # A start without a rollout names the startup weights, which the workers no longer hold.
    job = TrainingJob(
        "again",
        "slime",
        stack.component.base_start,
        job_data_ref(batch_for(1)),
        parameters("sft"),
        scenario="s",
    )
    with pytest.raises(ValueError, match="hold rollout 0; they cannot train a job that starts from the startup"):
        stack.component.submit(job)
    with pytest.raises(KeyError):
        stack.component.status("other")
    assert len(stack.group.train_calls) == 1


@pytest.mark.unit
def test_a_published_snapshot_starts_a_job_at_the_rollout_it_came_from(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    status = stack.run("sft", step=0)
    (checkpoint,) = status.checkpoints
    artifact = Path(checkpoint.artifact_path)

    # The snapshot notes the start it came from, which the next job continues.
    stack.component.facts.check_import_start(artifact)
    assert stack.component.import_start(artifact) == checkpoint.path
    # A snapshot of another save root names a start that this save root does not hold.
    elsewhere = tmp_path / "elsewhere" / "reef-starts" / "rollout_0"
    SlimeStart(0, None, {}, None).write(elsewhere)
    write_published_start(artifact, elsewhere)
    job = TrainingJob(
        "from-elsewhere",
        "slime",
        stack.component.import_start(artifact),
        job_data_ref(batch_for(1)),
        parameters("sft"),
        scenario="s",
    )
    with pytest.raises(ValueError, match="the workers train only from the checkpoints of their own save root"):
        stack.component.submit(job)
    (artifact / PUBLISHED_START).unlink()
    with pytest.raises(ValueError, match="is not a snapshot that a Slime component published"):
        stack.component.import_start(artifact)


@pytest.mark.unit
def test_a_job_that_continues_an_earlier_rollout_saves_after_the_latest_one(tmp_path, stacks) -> None:
    # The workers loaded rollout 2 (they report start rollout 3), but the save root already saved rollout 6.
    (tmp_path / "megatron").mkdir()
    (tmp_path / "megatron" / "latest_checkpointed_iteration.txt").write_text("6")
    stack = stacks(tmp_path, start_rollout_id=3)
    assert (stack.component.loaded_rollout_id, stack.component.next_rollout_id) == (2, 7)
    SlimeStart(2, None, {}, None).write(Path(stack.start))

    status = stack.run("sft", step=3)

    assert status.state == "finished" and status.metrics["rollout_id"] == 7
    assert status.checkpoints[0].path == str(tmp_path / "reef-starts" / "rollout_7")


@pytest.mark.unit
def test_a_jobs_driver_continues_its_start_then_its_own_rollouts(tmp_path) -> None:
    megatron = tmp_path / "megatron"
    megatron.mkdir()
    start = tmp_path / "reef-starts" / "rollout_4"
    SlimeStart(4, None, {}, None).write(start)
    job = TrainingJob("job", "slime", str(start), job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
    directory = tmp_path / "reef-jobs" / "job"
    # A job that has not run yet continues its start, also before its directory exists.
    assert continued_rollout_id(job, directory, megatron) == 4
    # A job that saved rollout 9 continues it after a restart.
    saved = tmp_path / "reef-starts" / "rollout_9"
    SlimeStart(9, None, {}, None).write(saved)
    entry = {"step": 1, "path": str(saved), "artifact_path": str(saved), "metrics": {}}
    write_json(directory / CHECKPOINTS_FILE, {"checkpoints": [entry]})
    assert continued_rollout_id(job, directory, megatron) == 9
    # Megatron saved rollout 10 before the restart, but the job had not recorded it.
    write_json(directory / ROLLOUT_FILE, {"rollout_id": 10, "step": 2})
    (megatron / "latest_checkpointed_iteration.txt").write_text("10")
    assert continued_rollout_id(job, directory, megatron) == 10
    # A rollout that Megatron did not finish saving is not continued.
    (megatron / "latest_checkpointed_iteration.txt").write_text("9")
    assert continued_rollout_id(job, directory, megatron) == 9


@pytest.mark.unit
def test_restarted_workers_continue_from_the_checkpoint_they_loaded_and_refuse_the_startup_weights(
    tmp_path, stacks
) -> None:
    # The workers restarted at rollout 3, so they loaded the checkpoint of rollout 2.
    stack = stacks(tmp_path, start_rollout_id=3)
    assert stack.component.loaded_rollout_id == 2
    other = tmp_path / "reef-starts" / "rollout_5"
    SlimeStart(5, None, {}, None).write(other)
    for start in (str(other), stack.component.base_start):
        job = TrainingJob("other", "slime", start, job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
        with pytest.raises(ValueError, match="hold rollout 2"):
            stack.component.submit(job)

    assert stack.start == str(tmp_path / "reef-starts" / "rollout_2")
    SlimeStart(2, None, {}, None).write(Path(stack.start))
    status = stack.run("sft", step=3)

    assert status.state == "finished" and status.metrics["rollout_id"] == 3
    assert status.checkpoints[0].path == str(tmp_path / "reef-starts" / "rollout_3")
    assert stack.component.loaded_rollout_id == 3


@pytest.mark.unit
@pytest.mark.parametrize(
    ("start_rollout_id", "no_load_optim", "reported"),
    # Slime sets --no-load-optim also for the startup weights, which have no optimizer state to lose.
    [(3, True, 1), (3, False, None), (0, True, None)],
)
def test_the_first_job_after_a_load_without_the_optimizer_state_reports_that_adam_restarted(
    tmp_path, stacks, start_rollout_id, no_load_optim, reported
) -> None:
    stack = stacks(tmp_path, start_rollout_id=start_rollout_id, no_load_optim=no_load_optim)
    SlimeStart(2, None, {}, None).write(tmp_path / "reef-starts" / "rollout_2")

    first, second = stack.run("sft", step=0), stack.run("sft", step=1)

    assert first.state == "finished" and first.metrics.get("optimizer_restarted") == reported
    # The next job on the same workers continues the first one's optimizer state.
    assert second.state == "finished" and "optimizer_restarted" not in second.metrics


@pytest.mark.unit
@pytest.mark.parametrize("override", ["no_load_optim", "finetune"])
def test_an_actors_override_that_restarts_adam_is_reported(tmp_path, stacks, override) -> None:
    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    role_config = tmp_path / "megatron.yaml"
    # Slime reads the file as YAML, which JSON is.
    role_config.write_text(
        json.dumps({"megatron": [{"name": "actor", "role": "actor", "overrides": {override: True}}]})
    )
    # The job's own arguments load the optimizer state of rollout 2.
    stack = stacks(tmp_path, start_rollout_id=3, no_load_optim=False, megatron_config_path=str(role_config))
    SlimeStart(2, None, {}, None).write(tmp_path / "reef-starts" / "rollout_2")

    status = stack.run("sft", step=0)

    assert status.state == "finished" and status.metrics["optimizer_restarted"] == 1


@pytest.mark.unit
@pytest.mark.parametrize("error", [RuntimeError("a worker died"), TimeoutError("a worker did not answer")])
def test_the_next_job_on_the_same_workers_needs_all_of_them_and_a_new_run_of_the_algorithm(
    tmp_path, stacks, error
) -> None:
    stack = stacks(tmp_path, critic=True, loss_family="sao")
    stack.group.check_health = stack.critic.check_health = lambda: None
    bound = stack.component.algorithm

    stack.component.prepare_next_job()

    assert type(stack.component.algorithm) is type(bound) and stack.component.algorithm is not bound

    def lost_worker() -> None:
        raise error

    for group in (stack.group, stack.critic):
        group.check_health = lost_worker
        with pytest.raises(type(error), match=str(error)):
            stack.component.prepare_next_job()
        group.check_health = lambda: None


@pytest.mark.unit
@pytest.mark.parametrize("failure", [None, "bind", "close"])
def test_the_algorithm_of_each_job_is_closed_once(tmp_path, stacks, monkeypatch, failure) -> None:
    bound: list[SftAlgorithm] = []

    class ClientFamily(SftAlgorithm):
        """Each bound object owns a client, as with a teacher engine."""

        closes = 0

        def bind(self, config=None, *, critic_steps_per_actor=None, critic_only_steps=0):
            if failure == "bind" and bound:
                raise RuntimeError("failed bind")
            bound.append(ClientFamily())
            return bound[-1]

        def close(self):
            self.closes += 1
            if failure == "close" and self is bound[0]:
                raise RuntimeError("failed close")

    monkeypatch.setattr(slime_runner, "resolve_loss_family", lambda name: ClientFamily())
    stack = stacks(tmp_path)
    stack.group.check_health = lambda: None
    if failure is None:
        stack.component.prepare_next_job()
        assert [algorithm.closes for algorithm in bound] == [1, 0] and stack.component.algorithm is bound[1]
    else:
        with pytest.raises(RuntimeError, match=f"failed {failure}"):
            stack.component.prepare_next_job()

    # The driver closes the runner after its last job, and after an error above. It then has no other error.
    stack.component.close()
    assert [algorithm.closes for algorithm in bound] == ([1] if failure == "bind" else [1, 1])


@pytest.mark.unit
def test_an_algorithm_that_all_jobs_share_stays_open_until_the_runner_closes(tmp_path, stacks, monkeypatch) -> None:
    closed: list[SlimeAlgorithm] = []

    class SharedFamily(SftAlgorithm):
        def close(self):
            closed.append(self)

    shared = SharedFamily()
    monkeypatch.setattr(slime_runner, "resolve_loss_family", lambda name: shared)
    stack = stacks(tmp_path)
    stack.group.check_health = lambda: None
    for _ in range(2):
        stack.component.prepare_next_job()
        assert stack.component.algorithm is shared and not closed
    stack.component.close()
    assert closed == [shared]


@pytest.mark.unit
def test_the_next_job_replaces_the_client_of_the_teacher_engine(tmp_path, stacks) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": 8}))
    stack = stacks(tmp_path, loss_family="opd")
    stack.group.check_health = lambda: None
    stack.component.loss_family_config = OpdSettings(
        teacher_url="http://teacher:30001", teacher_model_path=str(tmp_path)
    )
    clients = []
    for _ in range(2):
        stack.component.prepare_next_job()
        clients.append(stack.component.algorithm.teacher.client)
    assert [client.is_closed for client in clients] == [True, False]
    stack.component.close()
    assert clients[1].is_closed


@pytest.mark.unit
def test_a_queued_job_whose_start_the_workers_left_fails_when_it_runs(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    # Both jobs named the startup weights when they were submitted; the first one moved the workers on.
    stack.run("sft", step=0)
    late = TrainingJob(
        "late",
        "slime",
        stack.component.base_start,
        job_data_ref(batch_for(1)),
        parameters("sft"),
        scenario="s",
    )
    with pytest.raises(ValueError, match="hold rollout 0; they cannot train a job that starts from the startup"):
        stack.component.run(late, tmp_path / "late")
    assert len(stack.group.train_calls) == 1


@pytest.mark.unit
def test_the_default_start_is_a_base_root_and_the_base_start_names_the_startup_weights(tmp_path, stacks) -> None:
    model = tmp_path / "model"
    model.mkdir()
    stack = stacks(tmp_path, hf_checkpoint=str(model))
    inputs = {"model": str(model.resolve())}
    default = stack.component.facts.default_start()
    # The root holds the base file alone: no copy of the model and no weight file.
    assert (dict(default.files), dict(default.inputs)) == ({BASE_FILE: BaseRoot(inputs).to_text()}, inputs)
    root_dir = tmp_path / "root"
    root_dir.mkdir()
    default.write(root_dir)
    stack.component.facts.check_artifact(DirectoryFiles(root_dir))
    root = ScenarioRoot(Artifact.local(root_dir), RootSource("default", inputs=default.inputs))
    # The workers make the startup weights from the model, so a job from the base root starts at the base start.
    assert stack.component.root_start(root) == stack.component.base_start
    assert SlimeStart.read(Path(stack.component.base_start)) == SlimeStart(None, None, {}, None)
    # The first job of a trainer starts from the startup weights, which the workers hold.
    stack.component.submit(
        TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0)),
            parameters("sft"),
            scenario="s",
        )
    )
    assert finished(stack.component, "job-0").state == "finished"


@pytest.mark.unit
def test_a_trainer_starts_from_the_startup_weights_only_for_a_root_of_the_configured_inputs(tmp_path, stacks) -> None:
    """Slime's workers load ``hf_checkpoint`` and cannot load a snapshot, so a driver's workers train a scenario only
    when its root came from the default start of their inputs and model; the refusal names both."""
    model = tmp_path / "model"
    model.mkdir()
    stack = stacks(tmp_path, hf_checkpoint=str(model))
    configured = {"model": str(model.resolve())}
    root = ScenarioRoot(Artifact.local(model), RootSource("default", inputs=configured))
    assert stack.component.root_start(root) == stack.component.base_start
    changed = ScenarioRoot(Artifact.local(model), RootSource("default", inputs={"model": "/models/other"}))
    with pytest.raises(
        ValueError, match=r"train the model '.*model' only, but .* came from the model '/models/other'"
    ):
        stack.component.root_start(changed)
    item = ScenarioRoot(Artifact.local(model), RootSource("item", item="upload-1", uri="file:///upload/", version=""))
    with pytest.raises(ValueError, match="came from the item 'upload-1'"):
        stack.component.root_start(item)


@pytest.mark.unit
def test_a_job_of_another_objective_starts_with_an_empty_objective_state(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    stack.run("sft", step=0)
    stack.component.close()
    # The next job's driver starts workers of its own loss family, which continue the saved rollout.
    warmup = stacks(tmp_path, loss_family=CRITIC_WARMUP_OBJECTIVE, start_rollout_id=1)
    second = warmup.run(CRITIC_WARMUP_OBJECTIVE, step=1)
    state = SlimeStart.read(Path(second.checkpoints[0].path))
    assert (state.objective, state.algorithm_state) == (CRITIC_WARMUP_OBJECTIVE, {"steps": 1})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("job_parameters", "message"),
    [
        (
            {**parameters("sft"), "learning_rate": 1e-5},
            r"accept no parameters \['learning_rate'\]",
        ),
        ({"scheduling": {}}, "needs the objective parameter"),
        ({"method": "sft"}, r"accept no parameters \['method'\]"),
        ({**parameters("sft"), "scheduling": None}, "scheduling parameter must be an object"),
        ({**parameters(REWARD_OBJECTIVE), "scheduling": {"epochs": 2}}, "does not support 2 epochs"),
        ({**parameters("sft"), "save_interval": 0}, "save_interval must be a positive int"),
        ({**parameters("sft"), "save_interval": True}, "save_interval must be a positive int"),
        # A job of tasks, on a component without rollout engines.
        ({**parameters("sft"), "harbor": {}}, "no rollout engines"),
        # A job of trajectories takes no harbor parameter.
        ({**parameters("sft"), "harbor": {}}, "only to a job of tasks"),
        ({**parameters("sft"), "rollout": {"rollouts_per_task": 2}}, r"accept no parameters \['rollout'\]"),
    ],
)
def test_a_job_slime_cannot_run_is_refused_and_records_nothing(tmp_path, stacks, job_parameters, message) -> None:
    stack = stacks(tmp_path)
    (tmp_path / "task").mkdir()
    data = JobData("tasks", (TaskSample(tmp_path / "task"),)) if "rollout engines" in message else batch_for(0)
    with pytest.raises(ValueError, match=message):
        stack.component.submit(
            TrainingJob("job-0", "slime", stack.component.base_start, job_data_ref(data), job_parameters, scenario="s")
        )
    with pytest.raises(KeyError):
        stack.component.status("job-0")
    assert stack.group.train_calls == []


@pytest.mark.unit
def test_a_lora_artifact_holds_the_adapter_where_serving_loads_it(tmp_path, stacks) -> None:
    stack = stacks(tmp_path, lora=True)

    status = stack.run("sft", step=0)

    (checkpoint,) = status.checkpoints
    artifact_dir = Path(checkpoint.path) / "release"
    assert checkpoint.artifact_path == str(artifact_dir)
    assert (artifact_dir / ADAPTER_DIR / "adapter_config.json").is_file()
    assert (artifact_dir / ADAPTER_DIR / "adapter_model.safetensors").read_text() == "adapter-0"
    # Beside the adapter, the snapshot notes the start it came from, so a job can train from it.
    assert {path.name for path in artifact_dir.iterdir()} == {ADAPTER_DIR, PUBLISHED_START}
    assert published_start(artifact_dir) == checkpoint.path


@pytest.mark.unit
def test_the_artifact_format_names_full_weights_or_the_lora_adapter_in_the_engines_module_names(
    tmp_path, stacks
) -> None:
    assert stacks(tmp_path / "full").component.facts.artifact_format == ArtifactFormat("full")
    lora = stacks(
        tmp_path / "lora", lora=True, megatron_lora_rank=8, megatron_lora_alpha=8, megatron_lora_target_modules=None
    )
    assert lora.component.facts.artifact_format == ArtifactFormat(
        "adapter", 8, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    )
    attention = stacks(
        tmp_path / "attention",
        lora=True,
        megatron_lora_rank=4,
        megatron_lora_alpha=4,
        megatron_lora_target_modules=["linear_qkv"],
    )
    assert attention.component.facts.artifact_format == ArtifactFormat("adapter", 4, ("q_proj", "k_proj", "v_proj"))


@pytest.mark.unit
def test_a_symlinked_checkpoint_fails_the_job(tmp_path, stacks, monkeypatch) -> None:
    stack = stacks(tmp_path)
    target = tmp_path / "checkpoint-target"
    target.mkdir()

    def save_model(rollout_id, force_sync=False):
        Path(stack.args.save_hf.format(rollout_id=rollout_id)).parent.mkdir(parents=True, exist_ok=True)
        Path(stack.args.save_hf.format(rollout_id=rollout_id)).symlink_to(target, target_is_directory=True)

    monkeypatch.setattr(stack.group, "save_model", save_model)

    status = stack.run("sft", step=0)

    assert status.state == "failed" and "missing or unsafe" in status.error
    assert status.checkpoints == ()


@pytest.mark.unit
@pytest.mark.parametrize("failing", [None, "save", "record"])
def test_an_opsd_job_trains_a_rollout_only_after_the_last_one_is_saved_and_recorded(
    tmp_path, stacks, monkeypatch, failing
) -> None:
    stack = stacks(tmp_path, loss_family="opsd")
    calls = {
        "train": (stack.group, "async_train"),
        "save": (stack.group, "save_model"),
        "record": (stack.component, "save_checkpoint"),
    }
    made: list[str] = []

    def watched(name, call):
        def run_call(*arguments, **options):
            made.append(name)
            if name == failing:
                raise RuntimeError(f"{name} failed")
            return call(*arguments, **options)

        return run_call

    for name, (owner, attribute) in calls.items():
        monkeypatch.setattr(owner, attribute, watched(name, getattr(owner, attribute)))
    stack.component.submit(
        TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0, rewards=(1.0, 1.0, 1.0))),
            {**parameters("opsd"), "save_interval": 1},
            scenario="s",
        )
    )
    status = finished(stack.component, "job-0")

    # The interval counts optimizer steps. The three steps are separate rollouts, and each one has a checkpoint.
    step_sizes = [call["external_step_sizes"] for call in stack.processor.calls]
    if failing is None:
        assert status.state == "finished", status.error
        assert made == ["train", "save", "record"] * 3
        assert step_sizes == [[1], [1], [1]]
        assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2, 3]
    else:
        assert status.state == "failed" and f"{failing} failed" in status.error
        assert made == ["train", "save", "record"][: 2 if failing == "save" else 3]
        assert step_sizes == [[1]] and status.checkpoints == ()


@pytest.mark.unit
@pytest.mark.parametrize("interval", [None, 2])
def test_opsd_rejects_worker_calls_with_multiple_steps_before_training(tmp_path, stacks, interval):
    stack = stacks(tmp_path, loss_family="opsd")
    stack.component.submit(
        TrainingJob(
            "multistep",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0, rewards=(1.0, 1.0, 1.0))),
            {**parameters("opsd"), "save_interval": interval},
            scenario="s",
        )
    )
    status = finished(stack.component, "multistep")
    assert status.state == "failed" and "save_interval=1" in status.error
    assert not stack.processor.calls and not status.checkpoints


@pytest.mark.unit
def test_opsd_has_no_job_whose_rollouts_can_stay_unsaved(tmp_path, stacks) -> None:
    # Only Slime's own loop trains a rollout after one without a checkpoint. It runs dataset jobs and task jobs.
    stack = stacks(tmp_path, loss_family="opsd", rollout_group=SimpleNamespace(close=lambda: None))
    (tmp_path / "task").mkdir()
    for data, own_loop in (
        (JobData("dataset"), {"dataset": {"path": "/data/a.jsonl"}}),
        (JobData("tasks", (TaskSample(tmp_path / "task"),)), {"harbor": {}}),
    ):
        job = TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(data),
            {**parameters("opsd"), **own_loop, "save_interval": 2},
            scenario="s",
        )
        with pytest.raises(ValueError, match="needs the 'slime' loss family"):
            stack.component.check_job(job)


@pytest.mark.unit
@pytest.mark.parametrize(
    "progress",
    ["before_save", "after_save", "after_start", "recorded", "foreign_owner", "wrong_rollout", "unsafe_start"],
)
def test_a_restarted_component_resumes_its_unfinished_job_without_training_a_saved_rollout(
    tmp_path, stacks, progress
) -> None:
    jobs = tmp_path / "reef-jobs" / "job-0"
    data = batch_for(0)
    write_json(
        jobs / "job.json",
        {
            "scenario": "s",
            "start": str(tmp_path / "reef-starts" / "base"),
            "data": submitted_data(data),
            "parameters": parameters("sft", WARMUP),
        },
    )
    # The job started training rollout 0 before the restart.
    write_json(jobs / ROLLOUT_FILE, {"rollout_id": 0, "step": 2})
    start_rollout_id = 0
    if progress != "before_save":
        # Megatron saved the rollout, which the restarted workers loaded again.
        (tmp_path / "hf" / "0").mkdir(parents=True)
        (tmp_path / "megatron" / "iter_0000000").mkdir(parents=True)
        start_rollout_id = 1
    saved_start = tmp_path / "reef-starts" / "rollout_0"
    storage = checkpoint_storage(tmp_path)
    if progress not in ("before_save", "after_save"):
        storage.complete("another-job" if progress == "foreign_owner" else "job-0", 0, reward=1.0)
        target = tmp_path / "unrelated" if progress == "unsafe_start" else saved_start
        rollout_id = 1 if progress == "wrong_rollout" else 0
        SlimeStart(rollout_id, "sft", {"steps": 1}, LearningRateScheduleState(WARMUP, 1)).write(target)
        if progress == "unsafe_start":
            saved_start.parent.mkdir()
            saved_start.symlink_to(target, target_is_directory=True)
    if progress == "recorded":
        write_json(
            jobs / "checkpoints.json",
            {
                "checkpoints": [
                    {
                        "step": 2,
                        "path": str(saved_start),
                        "artifact_path": str(tmp_path / "hf" / "0"),
                        "metrics": {},
                        "changed_kinds": [],
                    }
                ]
            },
        )

    stack = stacks(
        tmp_path, storage=storage, start_rollout_id=start_rollout_id, rank_metrics=[{"_reef_optimizer_updates": 1}]
    )
    status = finished(stack.component, "job-0")

    errors = {"foreign_owner": "wrong owner", "wrong_rollout": "wrong rollout", "unsafe_start": "unsafe"}
    if progress in errors:
        assert status.state == "failed" and errors[progress] in status.error
        assert status.checkpoints == ()
        assert stack.group.train_calls == []
        # The workers hold the trained rollout, also when its start record is wrong, unless another job owns it.
        trained_steps = 0 if progress == "foreign_owner" else 2
        assert read_json(jobs / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": trained_steps}}
        return
    assert status.state == "finished"
    (checkpoint,) = status.checkpoints
    if progress == "before_save":
        # Nothing was saved: the job trains its rollout again.
        assert stack.group.train_calls == [(0, ["packed"])]
        assert stack.worker_switch(0)["learning_rate_schedule_state"]["completed_steps"] == 0
        assert checkpoint.path == str(tmp_path / "reef-starts" / "rollout_0")
    elif progress in ("after_save", "after_start"):
        assert stack.group.train_calls == []
        assert (status.metrics["rollout_id"], status.metrics["resumed"]) == (0, 1)
        assert checkpoint.path == str(tmp_path / "reef-starts" / "rollout_0")
        assert SlimeStart.read(Path(checkpoint.path)).algorithm_state == {"steps": 1}
        # The storage records the rollout, so the next admission does not see unowned assets.
        stored = json.loads(stack.storage._record_path(0).read_text())
        assert (stored["job_id"], stored["reward"]) == ("job-0", 1.0)
    else:
        assert stack.group.train_calls == []
        assert checkpoint.path == str(saved_start)

    # An interrupted save has only its legacy estimate. A normal checkpoint records the actual update count.
    expected_steps = 2 if progress == "after_save" else 1
    assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(WARMUP, expected_steps)


@pytest.mark.unit
def test_a_skipped_job_saves_no_checkpoint_and_the_next_job_continues_the_start(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    for step, data_id in ((0, "plain"), (1, "count-1")):
        status = stack.run(SKIP_OBJECTIVE, step=step, batch=JobData(data_id, batch_for(step).samples))
        # A skip trains nothing and saves nothing, whatever state the objective proposed.
        assert (status.state, status.checkpoints, status.metrics) == (
            "finished",
            (),
            {"skipped": 1, "trained_steps": 0},
        )
    assert (stack.group.train_calls, stack.group.saved) == ([], [])


# -- Loss families and learning-rate schedules


@pytest.mark.unit
def test_the_workers_of_a_runner_train_only_their_own_loss_family(tmp_path, stacks) -> None:
    supervised = stacks(tmp_path)
    trained = supervised.run("sft", step=0)
    assert trained.state == "finished" and trained.metrics["trained_steps"] == trained.checkpoints[-1].step
    job = TrainingJob(
        "job-1", "slime", supervised.start, job_data_ref(batch_for(1)), parameters(REWARD_OBJECTIVE), scenario="s"
    )
    with pytest.raises(ValueError, match="these Slime workers train the loss family 'sft', not 'pg'"):
        supervised.component.submit(job)
    supervised.component.close()
    # The next job's driver starts workers of the job's family, which continue the saved rollout.
    policy = stacks(tmp_path, loss_family=PG_FAMILY, start_rollout_id=1)
    assert policy.run(REWARD_OBJECTIVE, step=1).state == "finished"
    # Each job trained with its own family, and no job carried a worker switch.
    calls = [*supervised.processor.calls, *policy.processor.calls]
    assert ["advantages" in data for data in calls] == [False, True]
    assert [supervised.worker_switch(0), policy.worker_switch(0)] == [None, None]


@pytest.mark.unit
def test_a_jobs_objective_resolves_by_its_reference_and_accepts_the_jobs_schedule(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    pg = SLIME_ALGORITHMS["pg"]
    assert stack.component.job_parameters({"objective": pg}).objective == pg
    assert stack.component.job_parameters({"objective": "sao", "scheduling": {"epochs": 2}}).objective == "sao"
    with pytest.raises(ValueError, match="'tttd' does not support 2 epochs per job"):
        stack.component.job_parameters({"objective": "tttd", "scheduling": {"epochs": 2}})
    # A class's loss family name is no name that the component knows: a job names the class by its reference.
    with pytest.raises(ValueError, match="unknown Slime objective 'pg'"):
        stack.component.job_parameters({"objective": "pg"})
    with pytest.raises(ValueError, match="unknown Slime objective 'nothing'"):
        stack.component.job_parameters({"objective": "nothing"})


@pytest.mark.unit
@pytest.mark.parametrize("first_updates", [0, 1, 2])
def test_a_schedule_advances_by_optimizer_steps_and_continues_after_a_restart(tmp_path, stacks, first_updates) -> None:
    stack = stacks(tmp_path, rank_metrics=[{"_reef_optimizer_updates": first_updates}])
    first = stack.run("sft", step=0, schedule=WARMUP)
    worker_switch = stack.worker_switch(0)
    assert worker_switch is not None
    assert worker_switch["learning_rate_schedule_state"] == LearningRateScheduleState(WARMUP, 0).to_dict()
    (checkpoint,) = first.checkpoints
    assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(WARMUP, first_updates)
    if first_updates:
        assert checkpoint.metrics["learning_rate"] == pytest.approx(2.5e-5 * (first_updates - 1))
        assert checkpoint.metrics["learning_rate_schedule"] == {"name": "warmup", "completed_steps": first_updates}
    else:
        assert "learning_rate" not in checkpoint.metrics
    stack.group.rank_metrics = [{"_reef_optimizer_updates": 2}]
    second = stack.run("sft", step=1, schedule=WARMUP)
    # With zero updates the workers retain the same schedule state.
    switch = stack.worker_switch(1)
    if first_updates:
        assert switch["learning_rate_schedule_state"]["completed_steps"] == first_updates
    else:
        assert switch is None
    assert SlimeStart.read(Path(second.checkpoints[0].path)).schedule_state == LearningRateScheduleState(
        WARMUP, first_updates + 2
    )
    stack.component.close()

    restarted = stacks(tmp_path, start_rollout_id=2, rank_metrics=[{"_reef_optimizer_updates": 2}])
    assert restarted.start == second.checkpoints[0].path
    restarted.run("sft", step=2, schedule=WARMUP)
    assert restarted.worker_switch(0)["learning_rate_schedule_state"]["completed_steps"] == first_updates + 2
    # A job that selects no schedule keeps the active one.
    restarted.run("sft", step=3)
    assert restarted.worker_switch(1)["learning_rate_schedule_state"]["completed_steps"] == first_updates + 4


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rank_counts", "accepted"), [((1, 1), True), ((2, 1), False), ((1, None), False), ((1,), False)]
)
def test_schedule_progress_requires_one_matching_update_count_per_actor_rank(tmp_path, stacks, rank_counts, accepted):
    stack = stacks(tmp_path)
    stack.group.world_size = 2
    stack.group.rank_metrics = [{} if count is None else {"_reef_optimizer_updates": count} for count in rank_counts]
    status = stack.run("sft", step=0, schedule=WARMUP)
    if accepted:
        assert status.state == "finished"
        (checkpoint,) = status.checkpoints
        assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(WARMUP, 1)
        assert "_reef_optimizer_updates" not in checkpoint.metrics
    else:
        assert status.state == "failed" and "Actor ranks did not agree" in status.error
        assert status.checkpoints == ()
        assert stack.group.saved == []


@pytest.mark.unit
def test_a_schedule_with_decoupled_lr_fails_the_job_before_training(tmp_path, stacks) -> None:
    stack = stacks(tmp_path, decoupled_lr=1e-5)
    status = stack.run("sft", step=0, schedule=WARMUP)
    assert status.state == "failed" and "decoupled-lr" in status.error
    assert stack.group.train_calls == []
    assert status.checkpoints == ()


@pytest.mark.unit
def test_a_critic_only_step_leaves_the_actor_schedule_where_it_was(tmp_path, stacks) -> None:
    stack = stacks(tmp_path, loss_family=CRITIC_WARMUP_OBJECTIVE)
    first = stack.run(CRITIC_WARMUP_OBJECTIVE, step=0, schedule=WARMUP)
    assert "learning_rate" not in first.checkpoints[0].metrics
    assert SlimeStart.read(Path(first.checkpoints[0].path)).schedule_state == LearningRateScheduleState(WARMUP, 0)
    # The actor never fetched the job's data, so the next job carries the worker switch again.
    stack.run(CRITIC_WARMUP_OBJECTIVE, step=1, schedule=WARMUP)
    assert stack.worker_switch(1) == stack.worker_switch(0)


@pytest.mark.unit
def test_a_jobs_family_brings_its_loss_type_and_options_onto_a_copy_of_the_deployments_arguments(tmp_path) -> None:
    # Slime's parse of the deployment's options, which name no loss family.
    deployment = worker_args(
        tmp_path,
        loss_family=None,
        loss_type="policy_loss",
        compute_advantages_and_returns=True,
        kl_coef=0.1,
        offload_train=False,
        custom_critic_args_hook_path=None,
    )
    tttd_family = resolve_loss_family("tttd")
    tttd, _ = startup.loss_family_arguments(deployment, tttd_family, ["--lr=1e-06"])
    assert (tttd.loss_family, tttd.loss_type) == ("tttd", "custom_loss")
    assert tttd.loss_family_ref == "reef.train.slime_backend.objectives.tttd.algorithm:TttdAlgorithm"
    # The family's checks run on its arguments: TTTD needs a positive --kl-coef.
    with pytest.raises(RuntimeError, match="positive finite --kl-coef"):
        startup.loss_family_arguments(
            worker_args(tmp_path, loss_family=None, kl_coef=0.0, compute_advantages_and_returns=True),
            tttd_family,
            [],
        )
    # A loss type that the deployment writes stays, and must agree with the family's.
    with pytest.raises(RuntimeError, match="requires --loss-type custom_loss"):
        startup.loss_family_arguments(deployment, tttd_family, ["--loss-type=policy_loss"])
    # The family's options come from its own flags.
    sao, sao_options = startup.loss_family_arguments(
        worker_args(tmp_path, loss_family=None, **vars(sao_backend_args(loss_type="sft_loss"))),
        resolve_loss_family(SLIME_ALGORITHMS["sao"]),
        ["--sao-lambda-alpha=2.0", "--lr=1e-06"],
    )
    assert (sao.loss_type, sao.sao_lambda_alpha, sao_options.lambda_alpha) == ("policy_loss", 2.0, 2.0)
    # The deployment's arguments stay as Slime parsed them.
    assert (deployment.loss_family, deployment.loss_type) == (None, "policy_loss")


# -- Worker results, metrics and the rows' versions


@pytest.mark.unit
def test_worker_results_wait_for_the_configured_timeout_and_metrics_come_from_every_rank(
    tmp_path, stacks, monkeypatch
) -> None:
    waits = []

    class TrainingResult(ExecutorFuture):
        def result(self, timeout=None):
            waits.append(timeout)
            return {"loss": 0.1}

    # Slime logs a train step on the last pipeline stage, not on rank 0.
    stack = stacks(
        tmp_path,
        train_timeout_s=43200.0,
        rank_metrics=[
            {"train/step": 0, "perf/step_time": 1.5},
            {"train/step": 0, "train/loss": 1.25, "train/grad_norm": 2.0},
        ],
    )
    stack.group.train_result = [TrainingResult()]
    monkeypatch.setattr(base, "monotonic", lambda: 100.0)

    metrics = stack.run("sft", step=0).checkpoints[0].metrics

    assert waits == [43200.0]
    assert (metrics["loss"], metrics["train/loss"], metrics["train/grad_norm"]) == (0.1, 1.25, 2.0)
    assert metrics["perf/step_time"] == 1.5


@pytest.mark.unit
def test_the_workers_receive_each_rows_producing_artifact(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    unknown = policy_trajectory("unknown", (10, 20, 21, 22), (1, 1, 1), (-0.1, -0.2, -0.3), 1.0)
    batch = JobData("mixed", (*batch_for(0).samples, unknown))
    stack.run("sft", step=0, batch=batch)
    (data,) = stack.processor.calls
    # Training metadata, not a check: the artifact that produced each sample, or None when it is unknown.
    assert data["producing_artifact_ids"] == ["artifact-0", "artifact-1", None]


@pytest.mark.unit
def test_a_recorded_trajectory_renders_with_the_models_chat_template(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    stack.component.template = CharTemplate()
    steps = [{"step_id": 1, "source": "user", "message": "q"}, {"step_id": 2, "source": "agent", "message": "ab"}]
    recorded = TrajectorySample(
        {"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": steps, "extra": {"reef": {"reward": 1.0}}}
    )
    stack.run("sft", step=0, batch=JobData("recorded", (*batch_for(0).samples[:1], recorded)))
    (data,) = stack.processor.calls
    # user q | assistant ab in CharTemplate; the actor computes the log-probabilities, so the row ships none.
    assert data["tokens"][1] == [2, 213, 9, 197, 198] and data["loss_masks"][1] == [1, 1]


@pytest.mark.unit
def test_sft_fails_when_every_trajectory_exceeds_its_render_limit(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    stack.component.template = CharTemplate()
    steps = [{"step_id": 1, "source": "user", "message": "q"}, {"step_id": 2, "source": "agent", "message": "ab"}]
    sample = TrajectorySample(
        {"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": steps, "extra": {"reef": {"max_tokens": 1}}}
    )
    status = stack.run("sft", step=0, batch=JobData("too-long", (sample,)))
    assert status.state == "failed"
    assert "none of the 1 trajectories can train: the rendered trajectory is longer than its max_tokens, 1 (1)" in (
        status.error
    )
    assert not status.checkpoints and not stack.group.train_calls


@pytest.mark.unit
def test_sft_trains_a_demonstration_that_records_no_reward(tmp_path, stacks) -> None:
    stack = stacks(tmp_path)
    stack.component.template = CharTemplate()
    steps = [{"step_id": 1, "source": "user", "message": "q"}, {"step_id": 2, "source": "agent", "message": "ab"}]
    demonstration = TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": steps})
    # A trajectory from records holds a null reward when no one reported one.
    recorded = TrajectorySample(
        {"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": steps, "extra": {"reef": {"reward": None}}}
    )
    stack.run("sft", step=0, batch=JobData("uploaded", (*batch_for(0).samples[:1], demonstration, recorded)))
    (data,) = stack.processor.calls
    # sft_loss reads no reward, so each row carries 0.
    assert data["tokens"][1] == [2, 213, 9, 197, 198] and data["rewards"][1:3] == [0.0, 0.0]


# -- Checkpoint storage


@pytest.mark.unit
def test_checkpoint_storage_records_each_rollout_and_refuses_a_job_it_cannot_hold(tmp_path, stacks) -> None:
    root = tmp_path / "checkpoints"
    megatron_root = root / "megatron"
    source_hf, source_megatron = tmp_path / "source-hf", tmp_path / "source-megatron"
    source_hf.mkdir()
    (source_hf / "model.safetensors").write_text("weights-0")
    (source_megatron / "iter_0000000").mkdir(parents=True)
    (source_megatron / "iter_0000000" / "state").write_text("megatron")
    (source_megatron / "latest_checkpointed_iteration.txt").write_text("0")
    hf_bytes = _allocated_bytes(source_hf)
    pair_bytes = max(hf_bytes + _allocated_bytes(source_megatron / "iter_0000000"), 8 * hf_bytes)
    template = str(root / "hf" / "{rollout_id}")
    storage = CheckpointStorage(
        RetentionSettings(max_storage_bytes=pair_bytes, min_free_space_bytes=0),
        hf_template=template,
        megatron_root=megatron_root,
        source_hf=source_hf,
        source_megatron=source_megatron,
    )
    stack = stacks(tmp_path, save_hf=template, storage=storage)

    first = stack.run("sft", step=0, batch=batch_for(0, rewards=(1.0, 0.0)))

    assert first.state == "finished"
    stored = json.loads(storage._record_path(0).read_text())
    assert "publication" not in stored and "publication_result" not in stored
    assert (stored["rollout_id"], stored["job_id"], stored["reward"]) == (0, "job-0", pytest.approx(0.5))
    # The next job's start is protected, so the cap leaves no room for another pair.
    blocked = stack.run("sft", step=1)
    assert blocked.state == "failed" and "checkpoint storage is full" in blocked.error
    assert len(stack.group.train_calls) == len(stack.group.saved) == 1


# -- Closing


@pytest.mark.unit
def test_a_critic_group_needs_the_storages_critic_root(tmp_path) -> None:
    for critic, critic_root in ((FakeTrainGroup(None), None), (None, tmp_path / "megatron-critic")):
        with pytest.raises(ValueError, match="critic root: give both or neither"):
            SlimeJobRunner(
                worker_args(tmp_path),
                FakeTrainGroup(str(tmp_path / "hf" / "{rollout_id}")),
                critic,
                batch_processor=RecordingBatchProcessor(),
                storage=checkpoint_storage(tmp_path, critic_root=critic_root),
                lora=False,
                loss_family="sft",
            )


@pytest.mark.unit
def test_closing_releases_the_critic_then_the_actor_then_the_resources(tmp_path) -> None:
    events: list[str] = []

    class Resources:
        def close(self):
            events.append("resources")

    actor = FakeTrainGroup(str(tmp_path / "hf" / "{rollout_id}"))
    critic = FakeTrainGroup(None, release_error=RuntimeError("critic unavailable"))
    actor.events = critic.events = events
    component = SlimeJobRunner(
        worker_args(tmp_path),
        actor,
        critic,
        batch_processor=RecordingBatchProcessor(),
        storage=checkpoint_storage(tmp_path, critic_root=tmp_path / "megatron-critic"),
        lora=False,
        loss_family="sft",
        resources=Resources(),
    )
    with pytest.raises(RuntimeError, match="critic unavailable"):
        component.close()
    component.close()
    assert events == ["release", "release", "resources"]
    with pytest.raises(RuntimeError, match="closed"):
        component.submit(
            TrainingJob(
                "late",
                "slime",
                component.base_start,
                job_data_ref(batch_for(0)),
                parameters("sft"),
                scenario="s",
            )
        )


# -- Building the component


@pytest.fixture
def build_calls(tmp_path, monkeypatch):
    """Replace Slime's parser, the Ray resources and the workers; record what ``start_slime_runner`` gives them."""
    calls: dict[str, Any] = {"events": []}
    # Slime's parse of the deployment's options, which name no loss family.
    args = worker_args(
        tmp_path,
        loss_family=None,
        loss_type="policy_loss",
        num_rollout=1,
        debug_train_only=False,
        debug_rollout_only=False,
        colocate=False,
        offload_rollout=False,
        rollout_num_gpus=0,
        actor_num_nodes=1,
        actor_num_gpus_per_node=2,
        reef_executor_backend="ray",
        custom_megatron_init_path=None,
        custom_critic_args_hook_path=None,
        megatron_lora_rank=0,
        use_critic=True,
        # A ppo critic: Slime offloads the trainer and turns off the CPU copy of its buffers.
        offload_train=True,
        disable_grad_buffers_cpu_backup=True,
        disable_param_buffers_cpu_backup=True,
        train_env_vars={},
        use_wandb=False,
        wandb_key=None,
        megatron_to_hf_mode="raw",
        no_save_optim=False,
        release_train=False,
        load=str(tmp_path / "megatron"),
        save=str(tmp_path / "megatron"),
        no_load_optim=False,
    )

    def parse(arguments):
        calls["arguments"] = list(arguments)
        return args

    class Resources:
        def __init__(self, received, **options):
            # The job's loss family applies to a copy of the deployment's arguments.
            calls["job_args"] = received
            calls["resources"] = options
            self.placement_groups = {"actor": "training-bundles", "critic": "training-bundles", "rollout": None}

        def start(self):
            calls["events"].append("start")

        def adopt(self, placement_groups):
            calls["events"].append(f"adopt:{placement_groups['actor']}")
            self.placement_groups = placement_groups

        def close(self):
            calls["events"].append("close")

    worker_class = type("ReefMegatronTrainRayActor", (), {})

    def create_groups(received, placement_groups, *, actor_cls, train_timeout_s):
        assert received is calls["job_args"] and actor_cls is worker_class
        calls["timeout"] = train_timeout_s
        calls["placement_groups"] = placement_groups
        if calls.get("group_error"):
            raise RuntimeError("workers failed to start")
        calls["groups"] = (FakeTrainGroup(args.save_hf), FakeTrainGroup(None))
        return calls["groups"]

    def storage(received, retention, check_capacity=True, jobs_root=None, reconcile=False):
        calls["retention"] = retention
        return checkpoint_storage(tmp_path, critic_root=tmp_path / "megatron-critic")

    from reef.train.slime_backend.reef_adapters import slime_arguments

    monkeypatch.setattr(startup, "parse_slime_args", parse)
    monkeypatch.setattr(
        startup,
        "configure_executors",
        lambda received, execution, arguments: calls.update(execution=execution),
    )
    monkeypatch.setattr(startup, "slime_executor_class", lambda backend: None)
    monkeypatch.setattr(slime_runner, "SlimeDeploymentResources", Resources)
    calls["resources_class"] = Resources
    monkeypatch.setattr(slime_runner, "create_train_groups", create_groups)
    monkeypatch.setattr(slime_component, "prepare_checkpoint_storage", storage)
    monkeypatch.setattr(slime_runner, "prepare_checkpoint_storage", storage)
    monkeypatch.setattr(slime_arguments, "configure_reef_loss_args", lambda received: None)
    # The worker class loads torch, Megatron and Slime's Ray actor; the fake groups never start it.
    worker_module = types.ModuleType("reef.train.slime_backend.reef_adapters.megatron.train_actor")
    worker_module.ReefMegatronTrainRayActor = worker_class  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    monkeypatch.setenv("PYTHONPATH", "/repo")
    for name in (
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "NCCL_NVLS_ENABLE",
        *startup.TASK_ENVIRONMENT_CREDENTIALS,
        *startup.TASK_ENVIRONMENT_ENDPOINTS,
        *PYTORCH_ALLOCATOR_ENVS,
        SLIME_EXPANDABLE_SEGMENTS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    calls["args"] = args
    return calls


def first_job(tmp_path: Path, rollout_id: int | None = None, objective: str = "sft") -> tuple[TrainingJob, Path]:
    """A job of ``objective`` in the save root ``tmp_path`` (``worker_args``) that continues rollout ``rollout_id``,
    or the startup weights, and its directory."""
    start = tmp_path / "reef-starts" / ("base" if rollout_id is None else f"rollout_{rollout_id}")
    SlimeStart(rollout_id, None, {}, None).write(start)
    job = TrainingJob("job-0", "slime", str(start), job_data_ref(batch_for(0)), parameters(objective), scenario="s")
    return job, tmp_path / "reef-jobs" / "job-0"


def settings(*arguments: str, **changes: Any) -> SlimeSettings:
    """The deployment's Slime settings, with ``arguments`` after the retention options and ``--seq-length``."""
    return SlimeSettings(
        arguments=(
            "--reef-checkpoint-policy=best_reward",
            "--reef-checkpoint-max-storage=100GiB",
            "--seq-length=4096",
            *arguments,
        ),
        execution={"execution": {"training": "ray"}},
        ray_address="ray://head:10001",
        namespace="test",
        train_timeout_s=43200.0,
        **changes,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"teacher_options": {"teacher-checkpoint": "/t"}}, "teacher_options holds only"),
        ({"ray_address": ""}, "ray_address must be a non-empty string"),
        ({"execution": {"serving": {}}}, "only the execution and executors sections"),
        ({"train_timeout_s": 0.0}, "train_timeout_s must be positive"),
    ],
)
def test_slime_settings_refuse_values_the_component_cannot_start_from(overrides, message) -> None:
    record = json.loads(json.dumps(settings_to_json(settings())))
    assert settings_from_json(record) == settings()
    with pytest.raises(ValueError, match=message):
        settings_from_json({**record, **overrides})


@pytest.mark.integration
def test_a_slime_start_checks_its_values(tmp_path) -> None:
    start = SlimeStart(0, "sft", {"steps": 1}, None)
    start.write(tmp_path)
    restored = SlimeStart.read(tmp_path)
    assert restored == start
    assert restored.state_for("sft") == {"steps": 1}
    assert restored.state_for("sao") == {}
    for rollout_id in (-1, True):
        with pytest.raises(ValueError, match="rollout_id must be a non-negative int"):
            SlimeStart(rollout_id, None, {}, None)
    with pytest.raises(TypeError, match="algorithm_state must be a mapping"):
        SlimeStart(0, None, [], None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="objective of a non-empty state, and only of one"):
        SlimeStart(0, None, {"steps": 1}, None)
    with pytest.raises(ValueError, match="objective of a non-empty state, and only of one"):
        SlimeStart(0, "sft", {}, None)
    with pytest.raises(ValueError, match="algorithm_state must encode as JSON"):
        SlimeStart(0, "sft", {"steps": float("nan")}, None)
    with pytest.raises(TypeError, match="schedule_state must be a LearningRateScheduleState"):
        SlimeStart(0, None, {}, {"completed_steps": 1})  # type: ignore[arg-type]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ({"rollout_id": -1}, ValueError, "rollout_id must be a non-negative int"),
        ({"step": True}, ValueError, "step must be a positive int"),
        ({"step": 0}, ValueError, "step must be a positive int"),
        ({"next_schedule": LearningRateScheduleState(WARMUP, 1)}, ValueError, "before and after the rollout"),
        ({"objective": None, "algorithm_state": {"steps": 1}}, ValueError, "objective of a non-empty state"),
    ],
)
def test_a_slime_rollout_checks_its_values(tmp_path, values, error, message) -> None:
    rollout = {
        "rollout_id": 0,
        "step": 1,
        "schedule_state": None,
        "next_schedule": None,
        "objective": "sft",
        "algorithm_state": {"steps": 1},
    }
    model = tmp_path / "hf"
    model.mkdir()
    starts = tmp_path / "starts"
    with pytest.raises(error, match=message):
        write_rollout_start(starts, model, SlimeRound(**{**rollout, **values}), None, lora=False)
    assert not starts.exists() and not (model / PUBLISHED_START).exists()
    start, artifact = write_rollout_start(starts, model, SlimeRound(**rollout), None, lora=False)
    assert published_start(artifact) == str(start)
    assert SlimeStart.read(start) == SlimeStart(0, "sft", {"steps": 1}, None)


@pytest.mark.property
def test_distributed_step_counts_match_the_unpacked_samples_for_every_mask() -> None:
    # Two ranks use different numbers of microbatches and reorder their local rows.
    for tokens in product((0, 1, 3), repeat=6):
        left = rank_step_counts(tokens[:3], [[2], [0], [1]], [2, 1])
        right = rank_step_counts(tokens[3:], [[1, 0], [2]], [1, 1])
        counts = [a + b for a, b in zip(left, right, strict=True)]
        steps = ([tokens[i] for i in (0, 2, 3, 4)], [tokens[i] for i in (1, 5)])
        assert counts == [value for rows in steps for value in (len(rows), rows.count(0), sum(rows))]
        empty = next((i for i, rows in enumerate(steps) if not any(rows)), None)
        if empty is None:
            check_step_counts(counts, [2, 1])
        else:
            with pytest.raises(
                RuntimeError,
                match=f"optimizer step {empty} of the rollout trains nothing: it has {2 - empty} rollouts",
            ):
                check_step_counts(counts, [2, 1])


@pytest.mark.integration
def test_the_component_starts_its_workers_on_the_training_gpus_without_rollout_engines(tmp_path, build_calls) -> None:
    def publish(job_id, checkpoint):
        pytest.fail("no checkpoint during setup")

    component = start_slime_runner(settings(), *first_job(tmp_path), publish_checkpoint=publish)
    try:
        # Reef's retention options never reach Slime's parser.
        assert build_calls["arguments"] == ["--seq-length=4096"]
        assert build_calls["retention"] == RetentionSettings(policy="best_reward", max_storage_bytes=100 * 1024**3)
        assert build_calls["resources"] == {
            "ray_address": "ray://head:10001",
            "namespace": "test",
            "runtime_env": {
                "env_vars": {"CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": "0", "PYTHONPATH": "/repo"}
            },
            "place": True,
        }
        # The deployment's execution sections select the training executor.
        assert build_calls["execution"] == {"execution": {"training": "ray"}}
        assert build_calls["timeout"] == 43200.0
        # The workers train the loss family of the job's objective.
        assert component.args is build_calls["job_args"]
        assert (component.algorithm.loss_family, component.args.loss_type) == ("sft", "sft_loss")
        assert component.publish_checkpoint is publish
        assert component.train_timeout_s == 43200.0
        assert build_calls["events"] == ["start"]
    finally:
        component.close()
    assert build_calls["events"] == ["start", "close"]

    # Refuse a full-weight publisher before allocating a second pool for a LoRA job.
    build_calls["args"].megatron_lora_rank = 8
    with pytest.raises(ValueError, match="requires full weights"):
        start_slime_runner(settings(), *first_job(tmp_path), publish_checkpoint=publish)
    assert build_calls["events"] == ["start", "close"]


@pytest.mark.unit
def test_the_rollout_group_starts_before_the_workers_and_they_train_on_its_gpus(
    tmp_path, build_calls, monkeypatch
) -> None:
    events = build_calls["events"]

    class RolloutGroup:
        manager = "manager"
        placements = {"actor": "session-bundles", "critic": None, "rollout": "session-bundles"}

        @classmethod
        def start(cls, args, lease, *, serving_file=None):
            events.append(f"rollout-start:{lease}")
            return cls()

        def close(self):
            events.append("rollout-close")

    def record(args, root):
        # The component's save root records the session: the job's directory is in its jobs.
        assert root == tmp_path
        return "session-lease"

    monkeypatch.setattr(slime_runner, "SlimeRolloutGroup", RolloutGroup)
    monkeypatch.setattr(slime_runner, "serving_record", record)
    # The arguments give Slime's rollout engines GPUs.
    build_calls["args"].rollout_num_gpus = 2
    component = start_slime_runner(settings(), *first_job(tmp_path), serving=True)
    try:
        # The session holds the GPUs: the driver places nothing and trains on the session's placements.
        assert build_calls["resources"]["place"] is False
        assert events == ["start", "rollout-start:session-lease", "adopt:session-bundles"]
        assert build_calls["placement_groups"] == RolloutGroup.placements
        # The engines load Reef's SGLang plugin, which opens the weight-update session Slime's transfer needs.
        assert build_calls["resources"]["runtime_env"]["env_vars"]["SGLANG_REEF_PLUGIN"] == "1"
        assert build_calls["groups"][0].events == ["set_rollout_manager:manager"]
        assert isinstance(component.rollout_group, RolloutGroup)
    finally:
        component.close()
    # The workers release first; the driver then detaches from the session and closes its Ray session.
    assert events[-2:] == ["rollout-close", "close"]
    build_calls["group_error"] = True
    events.clear()
    with pytest.raises(RuntimeError, match="workers failed to start"):
        start_slime_runner(settings(), *first_job(tmp_path), serving=True)
    assert events == ["start", "rollout-start:session-lease", "adopt:session-bundles", "rollout-close", "close"]

    def failed_detach(group):
        raise RuntimeError("could not detach")

    monkeypatch.setattr(RolloutGroup, "close", failed_detach)
    events.clear()
    with pytest.raises(RuntimeError, match="could not detach") as raised:
        start_slime_runner(settings(), *first_job(tmp_path), serving=True)
    assert "workers failed to start" in str(raised.value.__context__) and events[-1] == "close"


@pytest.mark.integration
@pytest.mark.parametrize("reason", ["scenario", "legacy", "interrupted", "configuration", "owner"])
def test_a_scenario_s_serving_session_replaces_the_session_of_another_scenario(tmp_path, monkeypatch, reason) -> None:
    running: set[str] = set()
    disposed: list[str] = []
    retired: list[str] = []
    monkeypatch.setattr(slime_runner, "serving_session", lambda args: f"rollout:{args.save}")
    monkeypatch.setattr(slime_runner, "serving_exists", lambda session: session in running)
    monkeypatch.setattr(slime_runner, "dispose_serving", lambda session, timeout_s: disposed.append(session))
    monkeypatch.setattr(slime_runner, "retire_lease", lambda lease, processes: retired.append(lease))
    monkeypatch.setattr(slime_runner, "serving_config_digest", lambda _args: "digest-fixed")
    math, code = SimpleNamespace(save="/roots/math/megatron"), SimpleNamespace(save="/roots/code/megatron")
    lease = slime_runner.serving_record(math, tmp_path)
    running.add("rollout:/roots/math/megatron")
    # The scenario's own session that still runs keeps its lease.
    assert slime_runner.serving_record(math, tmp_path) == lease and disposed == []
    record = read_json(tmp_path / SERVING_FILE)
    if reason == "legacy":
        del record["config_digest"]
    elif reason == "interrupted":
        record["needs_dispose"] = True
    elif reason == "configuration":
        record["config_digest"] = "obsolete"
    elif reason == "owner":
        running.clear()
    write_json(tmp_path / SERVING_FILE, record)
    next_args = code if reason == "scenario" else math
    other = slime_runner.serving_record(next_args, tmp_path)
    running.add(f"rollout:{next_args.save}")
    assert slime_runner.serving_record(next_args, tmp_path) == other
    assert other != lease and (disposed, retired) == (["rollout:/roots/math/megatron"], [lease])
    assert read_json(tmp_path / SERVING_FILE) == {
        "session": f"rollout:{next_args.save}",
        "lease": other,
        "config_digest": "digest-fixed",
    }


@pytest.mark.unit
@pytest.mark.parametrize("recorded", ["rollout:own", "rollout:other"])
def test_a_new_session_waits_for_the_processes_of_a_recorded_one_whose_owner_ended(
    tmp_path, monkeypatch, recorded
) -> None:
    record = {"session": recorded, "lease": "0" * 32, "config_digest": "digest-fixed"}
    write_json(tmp_path / SERVING_FILE, record)
    retired: list[str] = []

    def retire(lease, nodes):
        # No new lease hides the old one before its processes ended.
        assert read_json(tmp_path / SERVING_FILE) == record
        retired.append(lease)
        if len(retired) == 1:
            raise TimeoutError("a process did not end")

    monkeypatch.setattr(slime_runner, "serving_session", lambda args: "rollout:own")
    monkeypatch.setattr(slime_runner, "serving_exists", lambda session: False)
    monkeypatch.setattr(slime_runner, "dispose_serving", lambda session, timeout_s: None)
    monkeypatch.setattr(slime_runner, "retire_lease", retire)
    monkeypatch.setattr(slime_runner, "serving_config_digest", lambda _args: "digest-fixed")
    with pytest.raises(TimeoutError):
        slime_runner.serving_record(SimpleNamespace(), tmp_path)
    assert read_json(tmp_path / SERVING_FILE) == record
    lease = slime_runner.serving_record(SimpleNamespace(), tmp_path)
    assert lease != record["lease"] and retired == [record["lease"]] * 2
    assert read_json(tmp_path / SERVING_FILE) == {
        "session": "rollout:own",
        "lease": lease,
        "config_digest": "digest-fixed",
    }


@pytest.mark.unit
def test_a_job_without_the_serving_session_places_itself_and_starts_no_engines(
    tmp_path, build_calls, monkeypatch
) -> None:
    monkeypatch.setattr(slime_runner, "SlimeRolloutGroup", None)
    build_calls["args"].rollout_num_gpus = 2
    component = start_slime_runner(settings(), *first_job(tmp_path))
    try:
        assert build_calls["resources"]["place"] is True and component.rollout_group is None
        assert "SGLANG_REEF_PLUGIN" not in build_calls["resources"]["runtime_env"]["env_vars"]
    finally:
        component.close()


@pytest.mark.unit
def test_a_failed_worker_start_closes_the_resources(tmp_path, build_calls) -> None:
    build_calls["group_error"] = True
    with pytest.raises(RuntimeError, match="workers failed to start"):
        start_slime_runner(settings(), *first_job(tmp_path))
    assert build_calls["events"] == ["start", "close"]


@pytest.mark.unit
# SIGTERM raises SystemExit in the driver.
@pytest.mark.parametrize("error", [RuntimeError("a node does not answer"), SystemExit(15)])
def test_a_failed_worker_start_reports_that_its_release_failed(tmp_path, build_calls, monkeypatch, error):
    def fail_to_close(resources):
        raise error

    build_calls["group_error"] = True
    monkeypatch.setattr(build_calls["resources_class"], "close", fail_to_close)
    with pytest.raises(type(error)) as raised:
        start_slime_runner(settings(), *first_job(tmp_path))
    assert raised.value is error and "workers failed to start" in str(error.__context__)

    workers = slime_runner.SlimeWorkers()
    with pytest.raises(RuntimeError, match="workers failed to start"):
        workers.start(settings(), *first_job(tmp_path))
    with pytest.raises(type(error)):
        workers.close()
    # A second call confirms nothing.
    workers.close()
    assert not workers.is_released


@pytest.mark.unit
@pytest.mark.parametrize("release_error", [None, RuntimeError("the workers did not end")])
@pytest.mark.parametrize("error", [RuntimeError("the client did not close"), SystemExit(15)])
def test_the_report_of_a_release_does_not_depend_on_the_algorithms_close(
    tmp_path, build_calls, monkeypatch, caplog, error, release_error
):
    def fail_to_close():
        raise error

    workers = slime_runner.SlimeWorkers()
    runner = workers.start(settings(), *first_job(tmp_path))
    monkeypatch.setattr(runner.algorithm, "close", fail_to_close)
    actor, critic = build_calls["groups"]
    critic.release_error = release_error

    is_interrupted = isinstance(error, SystemExit)
    raised = release_error or (error if is_interrupted else None)
    if raised is None:
        workers.close()
    else:
        with pytest.raises(type(raised), match=str(raised)):
            workers.close()

    # Each release ran, also after an interruption. Only a call that completed confirms the release.
    assert (actor.events[-1], critic.events[-1], build_calls["events"][-1]) == ("release", "release", "close")
    assert workers.is_released is (raised is None)
    assert ("the client did not close" in caplog.text) is not is_interrupted


@pytest.mark.unit
@pytest.mark.parametrize("interrupted", ["reservation of the GPUs", "start of the workers", "return of the runner"])
def test_the_workers_release_what_an_interrupted_start_took(tmp_path, build_calls, monkeypatch, interrupted):
    target, name = {
        "reservation of the GPUs": (build_calls["resources_class"], "start"),
        "start of the workers": (slime_runner, "create_train_groups"),
        "return of the runner": (slime_runner.SlimeWorkers, "start"),
    }[interrupted]
    complete = getattr(target, name)

    def interrupt(*arguments, **options):
        complete(*arguments, **options)
        # SIGTERM raises SystemExit in the driver before the caller gets the result.
        raise SystemExit(15)

    monkeypatch.setattr(target, name, interrupt)
    workers = slime_runner.SlimeWorkers()
    assert workers.is_released
    with pytest.raises(SystemExit):
        workers.start(settings(), *first_job(tmp_path))
    assert not workers.is_released and build_calls["events"] == ["start"]
    workers.close()
    workers.close()
    assert workers.is_released and build_calls["events"] == ["start", "close"]


@pytest.mark.unit
@pytest.mark.parametrize("start", ["serve", "job"])
@pytest.mark.parametrize(
    ("environ", "train_env_vars", "refused"),
    [
        (
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            {},
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in the environment",
        ),
        ({"SLIME_ENABLE_EXPANDABLE_SEGMENTS": "1"}, {}, "SLIME_ENABLE_EXPANDABLE_SEGMENTS=1 in the environment"),
        # Slime's --train-env-vars reach only the workers.
        (
            {},
            {"PYTORCH_ALLOC_CONF": "expandable_segments:True"},
            "PYTORCH_ALLOC_CONF=expandable_segments:True in --train-env-vars",
        ),
    ],
)
def test_an_offloaded_trainer_with_expandable_segments_is_refused_before_ray_starts(
    build_calls, tmp_path, monkeypatch, start, environ, train_env_vars, refused
) -> None:
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    build_calls["args"].train_env_vars = train_env_vars
    with pytest.raises(ValueError, match=re.escape(f"cannot use expandable segments ({refused})")):
        if start == "serve":
            slime_component.SlimeTrainingComponent(settings())
        else:
            start_slime_runner(settings(), *first_job(tmp_path))
    assert build_calls["events"] == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("offload_train", "cpu_copy", "train_env_vars"),
    [
        # The workers stay on the GPU, as in the AutoEnvScaling example.
        (False, False, {}),
        # Reef's --use-critic offloads a grpo trainer with the CPU copy of its buffers.
        (True, True, {}),
        # The workers get --train-env-vars' allocator settings instead of the service's.
        (True, False, {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}),
    ],
)
def test_a_start_keeps_expandable_segments_that_cannot_zero_the_weights(
    tmp_path, build_calls, monkeypatch, offload_train, cpu_copy, train_env_vars
) -> None:
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = build_calls["args"]
    args.offload_train = offload_train
    args.disable_grad_buffers_cpu_backup = args.disable_param_buffers_cpu_backup = not cpu_copy
    args.train_env_vars = train_env_vars
    start_slime_runner(settings(), *first_job(tmp_path)).close()
    assert build_calls["events"] == ["start", "close"]


@pytest.mark.unit
def test_a_job_whose_objective_names_no_algorithm_is_refused_before_slime_parses(tmp_path, build_calls) -> None:
    with pytest.raises(ValueError, match="unknown Slime objective 'nothing'"):
        start_slime_runner(settings(), *first_job(tmp_path, objective="nothing"))
    assert "arguments" not in build_calls


@pytest.mark.unit
def test_consecutive_jobs_of_two_loss_families_each_start_workers_of_their_own_family(tmp_path, build_calls) -> None:
    supervised = start_slime_runner(settings(), *first_job(tmp_path))
    supervised.close()
    policy = start_slime_runner(settings(), *first_job(tmp_path, objective=REWARD_OBJECTIVE))
    policy.close()
    # Each driver's workers start with the arguments of the job's family: no runner switches its workers.
    assert (supervised.algorithm.loss_family, supervised.args.loss_family, supervised.args.loss_type) == (
        "sft",
        "sft",
        "sft_loss",
    )
    assert (policy.algorithm.loss_family, policy.args.loss_family, policy.args.loss_type) == (
        "pg",
        "pg",
        "policy_loss",
    )
    # The workers, a new process, import the family by the reference of the job's algorithm class.
    assert policy.args.loss_family_ref == REWARD_OBJECTIVE
    assert supervised.args.loss_family_ref == "reef.train.slime_backend.objectives.sft:SftAlgorithm"
    assert build_calls["job_args"] is policy.args
    # The deployment's arguments name no family.
    assert build_calls["args"].loss_family is None


@pytest.mark.unit
def test_a_driver_gives_the_algorithms_options_the_prefix_of_the_jobs_family(tmp_path, build_calls) -> None:
    for name, value in vars(sao_backend_args(loss_type="policy_loss")).items():
        setattr(build_calls["args"], name, value)
    # training.options can also set a flag of the family; the job's parameters give the algorithm's options.
    job, directory = first_job(tmp_path, objective=SLIME_ALGORITHMS["sao"])
    job = replace(job, parameters={**job.parameters, "algorithm_options": {"lambda_alpha": 2.0}})
    runner = start_slime_runner(settings("--sao-length-adaptive-lambda"), job, directory)
    runner.close()
    assert (runner.args.loss_family, runner.args.sao_lambda_alpha, runner.args.sao_length_adaptive_lambda) == (
        "sao",
        2.0,
        True,
    )
    # Reef's retention options and the family's flags never reach Slime's parser.
    assert build_calls["arguments"] == ["--seq-length=4096"]


@pytest.mark.unit
def test_a_driver_parses_the_jobs_options_after_the_deployments_arguments(tmp_path, build_calls) -> None:
    job, directory = first_job(tmp_path, objective=REWARD_OBJECTIVE)
    job = replace(job, parameters={**job.parameters, "options": {"global-batch-size": 8, "lr": "1e-05"}})
    start_slime_runner(settings(), job, directory).close()
    assert build_calls["arguments"] == ["--seq-length=4096", "--global-batch-size=8", "--lr=1e-05"]
    # The deployment's arguments and the job's options set each flag once.
    with pytest.raises(ValueError, match=r"the job's options and training\.options both set lr"):
        start_slime_runner(settings("--lr=1e-06"), job, directory)


@pytest.mark.unit
def test_a_driver_gives_the_teacher_engines_options_the_prefix_of_the_jobs_family(monkeypatch, build_calls) -> None:
    received: list[tuple[str, list[str]]] = []

    def apply(args, family, arguments):
        received.append((family, arguments))
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", apply)
    teacher = {"teacher-url": "http://teacher:30001", "teacher-model-path": "/models/teacher", "teacher-timeout": 60.0}
    opd = resolve_loss_family(SLIME_ALGORITHMS["opd"])

    def opd_parameters(**algorithm_options: object) -> SlimeJobParameters:
        return SlimeJobParameters.from_parameters(
            {"objective": SLIME_ALGORITHMS["opd"], "algorithm_options": algorithm_options}
        )

    argument_module.job_slime_arguments(settings(teacher_options=teacher), opd, opd_parameters())
    [(family, arguments)] = received
    assert family is opd
    assert arguments[-3:] == [
        "--opd-teacher-url=http://teacher:30001",
        "--opd-teacher-model-path=/models/teacher",
        "--opd-teacher-timeout=60.0",
    ]
    # The teacher section replaces the family's own teacher options.
    with pytest.raises(ValueError, match=r"remove them from training\.options"):
        argument_module.job_slime_arguments(
            settings("--opd-teacher-checkpoint=/models/other", teacher_options=teacher), opd, opd_parameters()
        )
    # The teacher section also replaces the job's own teacher options.
    with pytest.raises(ValueError, match=r"remove them from the job's algorithm_options"):
        argument_module.job_slime_arguments(
            settings(teacher_options=teacher), opd, opd_parameters(**{"teacher-checkpoint": "/models/other"})
        )


def checked_component(tmp_path: Path, deployment: SlimeSettings) -> slime_component.SlimeTrainingComponent:
    """The component of ``deployment``, whose options name the model of ``worker_args``."""
    model = f"--hf-checkpoint={tmp_path / 'model'}"
    return slime_component.SlimeTrainingComponent(replace(deployment, arguments=(*deployment.arguments, model)))


@pytest.mark.unit
def test_a_job_whose_family_needs_the_critic_is_refused_when_the_deployment_starts_none(tmp_path, build_calls) -> None:
    for name, value in vars(sao_backend_args(loss_type="policy_loss")).items():
        setattr(build_calls["args"], name, value)
    build_calls["args"].use_critic = False
    component = checked_component(tmp_path, settings())
    try:
        sao = TrainingJob(
            "job-0",
            "slime",
            component.base_start,
            job_data_ref(batch_for(0)),
            parameters(SLIME_ALGORITHMS["sao"]),
            scenario="s",
        )
        with pytest.raises(ValueError, match=r"'sao' of the job's objective cannot run .* requires a value model"):
            component.check_job(sao)
        # A family that needs no critic runs with the same arguments.
        component.check_job(replace(sao, parameters=parameters("sft")))
    finally:
        component.close()
    build_calls["args"].use_critic = True
    component = checked_component(tmp_path, settings())
    try:
        component.check_job(sao)
    finally:
        component.close()


@pytest.mark.unit
def test_the_component_checks_each_job_with_the_jobs_own_options(tmp_path, build_calls) -> None:
    component = checked_component(tmp_path, settings())
    try:
        # The startup parse holds stand-ins for the flags that Slime requires and each job sets.
        assert build_calls["arguments"][:2] == list(argument_module.STARTUP_JOB_ARGUMENTS)
        job = TrainingJob(
            "job-0",
            "slime",
            component.base_start,
            job_data_ref(batch_for(0)),
            {**parameters("sft"), "options": {"global-batch-size": 2, "num-rollout": 10}},
            scenario="s",
        )
        component.check_job(job)
        assert build_calls["arguments"][-3:] == ["--rollout-num-gpus=0", "--global-batch-size=2", "--num-rollout=10"]
        assert "--rollout-batch-size=1" not in build_calls["arguments"]
        # A job whose options Slime refuses fails its check, before a driver starts.

        def refuse(arguments):
            raise ValueError("Slime's parser refused the arguments: --rollout-batch-size is required")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(startup, "parse_slime_args", refuse)
            with pytest.raises(ValueError, match="--rollout-batch-size is required"):
                component.check_job(replace(job, parameters={**job.parameters, "options": {"lr": "1e-5"}}))
    finally:
        component.close()


@pytest.mark.unit
def test_the_check_of_a_deployment_without_a_model_names_a_stand_in_reference_model(tmp_path, build_calls) -> None:
    """Slime refuses a KL term whose reference model is no directory; each job's driver names the scenario's model."""
    build_calls["args"].hf_checkpoint = None
    component = slime_component.SlimeTrainingComponent(settings())
    stand_in = f"--ref-load={component.root}"
    try:
        job = TrainingJob(
            "job-0",
            "slime",
            component.base_start,
            job_data_ref(batch_for(0)),
            {**parameters("sft"), "options": {"kl-coef": "0.1"}},
            scenario="s",
        )
        component.check_job(job)
        assert stand_in in build_calls["arguments"]
    finally:
        component.close()
    # A deployment that names its reference model keeps it.
    component = slime_component.SlimeTrainingComponent(settings("--ref-load=/models/reference"))
    try:
        component.check_job(job)
        assert stand_in not in build_calls["arguments"]
        assert "--ref-load=/models/reference" in build_calls["arguments"]
    finally:
        component.close()
    # With a deployment model, the check has no stand-in: the model is the reference model.
    build_calls["args"].hf_checkpoint = str(tmp_path / "model")
    component = checked_component(tmp_path, settings())
    try:
        component.check_job(job)
        assert not any(argument.startswith("--ref-load=") for argument in build_calls["arguments"][:-3])
    finally:
        component.close()


@pytest.mark.unit
def test_a_job_whose_family_flag_both_sections_set_is_refused(tmp_path, build_calls) -> None:
    for name, value in vars(sao_backend_args(loss_type="policy_loss")).items():
        setattr(build_calls["args"], name, value)
    component = checked_component(tmp_path, settings("--sao-lambda-alpha=0.1"))
    options = {"algorithm_options": {"lambda-alpha": 0.5}}
    try:
        sao = TrainingJob(
            "job-0",
            "slime",
            component.base_start,
            job_data_ref(batch_for(0)),
            {**parameters(SLIME_ALGORITHMS["sao"]), **options},
            scenario="s",
        )
        with pytest.raises(ValueError, match=r"both set sao-lambda-alpha; keep it in algorithm_options"):
            component.check_job(sao)
        # Without options, the job runs with the same deployment.
        component.check_job(replace(sao, parameters=parameters(SLIME_ALGORITHMS["sao"])))
        # The supervised family's flag is --sft-lambda-alpha, which training.options does not set.
        component.check_job(replace(sao, parameters={**parameters("sft"), **options}))
    finally:
        component.close()


@pytest.mark.unit
def test_a_deployment_without_a_model_checks_the_teacher_tokenizer_against_each_job_s_model(
    monkeypatch, tmp_path, build_calls
) -> None:
    opd = resolve_loss_family(SLIME_ALGORITHMS["opd"])
    args = build_calls["args"]
    vars(args).update(
        loss_type=opd.loss_type, use_critic=False, rollout_temperature=1.0, calculate_per_token_loss=False
    )

    def parse(arguments):
        # Slime's parse keeps the last --hf-checkpoint, and none for a deployment that names no model.
        models = [argument.split("=", 1)[1] for argument in arguments if argument.startswith("--hf-checkpoint=")]
        args.hf_checkpoint = models[-1] if models else None
        return args

    checked: list[str] = []

    def check_tokenizer(student_path: str, teacher_path: str) -> None:
        checked.append(student_path)
        if student_path != str(tmp_path / "student"):
            raise ValueError("a distillation teacher engine must use the student's token-to-ID vocabulary")

    monkeypatch.setattr(startup, "parse_slime_args", parse)
    monkeypatch.setattr(distill_algorithm, "validate_teacher_tokenizer", check_tokenizer)
    teacher = {"teacher-url": "http://teacher:30001", "teacher-model-path": "/models/teacher", "teacher-timeout": 60.0}
    component = slime_component.SlimeTrainingComponent(settings(teacher_options=teacher))
    try:
        job = TrainingJob(
            "job-0",
            "slime",
            component.base_start,
            job_data_ref(batch_for(0)),
            {"objective": SLIME_ALGORITHMS["opd"]},
            scenario="s",
        )
        # The check has no model: it leaves the tokenizer to each job's driver.
        component.check_job(job)
        assert checked == []
        # Each job's driver parses with its scenario's model, and refuses a teacher of another vocabulary.
        parameters = SlimeJobParameters.from_parameters(job.parameters)
        root = slime_component.scenario_save_root(component.root, job.scenario)
        argument_module.job_slime_arguments(component.save_root_settings(root, tmp_path / "student"), opd, parameters)
        with pytest.raises(ValueError, match="token-to-ID vocabulary"):
            argument_module.job_slime_arguments(
                component.save_root_settings(root, tmp_path / "other"), opd, parameters
            )
        assert checked == [str(tmp_path / "student"), str(tmp_path / "other")]
    finally:
        component.close()


@pytest.mark.property
def test_workers_only_inherit_the_allowed_environment_and_projection_is_idempotent() -> None:
    defaults = {"CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": "0"}
    overridden = {"CUDA_DEVICE_MAX_CONNECTIONS": "8", "NCCL_NVLS_ENABLE": "1"}
    credentials = {"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "secret", "E2B_API_KEY": "agentenv-key"}
    endpoints = {
        "E2B_API_URL": "https://api.agentenv.example",
        "E2B_SANDBOX_URL": "https://sandbox.agentenv.example",
        "E2B_DOMAIN": "agentenv.example",
        "REEF_TASK_IMAGES": "/run/task-images/images.json",
    }
    assert startup.job_runtime_env({}) == {"env_vars": defaults}
    # Empty credentials disappear, while an explicitly empty endpoint must override a worker's old one.
    for name, value in {**endpoints, **credentials, "PYTHONPATH": "/repo:/opt/sglang/python"}.items():
        for replacement, gpu in product(("", value), ({}, overridden)):
            source = {name: replacement, "OTHER": "x", **gpu}
            expected = {**defaults, **gpu}
            if replacement or name in endpoints:
                expected[name] = replacement
            runtime = startup.job_runtime_env(source)
            assert runtime == {"env_vars": expected}
            assert startup.job_runtime_env(runtime["env_vars"]) == runtime
    # Self-hosted API credentials must travel together with their routing settings.
    assert startup.job_runtime_env({**credentials, **endpoints, "PYTHONPATH": "  "}) == {
        "env_vars": {**defaults, **credentials, **endpoints}
    }


@pytest.mark.property
def test_retention_options_are_parsed_with_units() -> None:
    passthrough = ["--loss-type", "sft_loss"]
    for radix, binary in ((1000, ""), (1024, "i")):
        for power, prefix in enumerate("KMGT", 1):
            unit = prefix + binary + "B"
            retention, remaining = retention_options(
                [
                    f"--reef-checkpoint-min-free-space=10{unit}",
                    *passthrough,
                    "--reef-checkpoint-max-storage",
                    f"23 {unit.lower()}",
                ]
            )
            assert retention == RetentionSettings(
                min_free_space_bytes=10 * radix**power, max_storage_bytes=23 * radix**power
            )
            assert remaining == passthrough
    for size in ("100", "0GB", "1.5GiB", "-1B", "2PiB"):
        with pytest.raises(SystemExit):
            retention_options([f"--reef-checkpoint-max-storage={size}"])


@pytest.mark.property
def test_slime_rejects_its_legacy_raw_wandb_flags() -> None:
    for enabled, key in product((False, True), (None, "", "secret")):
        args = SimpleNamespace(use_wandb=enabled, wandb_key=key)
        if not (key or enabled):
            startup.validate_tracking_args(args)
            continue
        with pytest.raises(RuntimeError, match="WANDB_API_KEY" if key else r"observability\.wandb") as error:
            startup.validate_tracking_args(args)
        assert "secret" not in str(error.value)


@pytest.mark.integration
def test_the_component_stamps_a_dotted_family_reference_for_the_workers() -> None:
    dotted = SimpleNamespace(loss_family="toy")
    startup.stamp_loss_family_reference(dotted, "toy_pkg.family:ToyAlgorithm")
    assert dotted.loss_family_ref == "toy_pkg.family:ToyAlgorithm"

    builtin = SimpleNamespace(loss_family="sft")
    startup.stamp_loss_family_reference(builtin, "sft")
    assert builtin.loss_family_ref == "reef.train.slime_backend.objectives.sft:SftAlgorithm"
    assert resolve_loss_family(builtin.loss_family_ref) is resolve_loss_family(builtin.loss_family)

    # Another name gets no reference: the driver stamps the reference of the job's algorithm class.
    unreferenced = SimpleNamespace(loss_family="toy")
    startup.stamp_loss_family_reference(unreferenced, "toy")
    assert vars(unreferenced) == {"loss_family": "toy"}


@pytest.mark.property
@pytest.mark.parametrize("mode", ["bridge", "raw"])
def test_bridge_resolution_and_scheduler_progress_follow_the_selected_actor(tmp_path, mode):
    for config, tracker, iteration, reference in product((False, True), repeat=4):
        base = tmp_path / f"case-{int(config)}{int(tracker)}{int(iteration)}{int(reference)}"
        actor = base / ("iter_0000007" if iteration else "actor")
        actor.mkdir(parents=True)
        if config:
            (actor / "config.json").write_text('{"model_type":"qwen3"}')
        if tracker:
            (actor / "latest_checkpointed_iteration.txt").write_text("7")
        ref = str(base / "reference") if reference else None
        args = start_args(
            base, megatron_to_hf_mode=mode, load=str(actor), hf_checkpoint=str(actor), ref_load=ref, start_rollout_id=4
        )
        fallback = mode == "bridge" and not (tracker or config)
        for _ in range(2):
            startup.use_megatron_bridge_first_start_load(args)
            assert args.ref_load == ref
            assert args.load == (ref if fallback and reference else str(actor))
            assert args.start_rollout_id == (0 if fallback else 4)
        startup.set_startup_schedule(args, None)
        if config and not (tracker or iteration):
            startup.set_startup_schedule(args, 49)
            assert args.reef_startup_scheduler_samples == 49
        else:
            with pytest.raises(ValueError, match="startup schedule"):
                startup.set_startup_schedule(args, 0)
            assert args.reef_startup_scheduler_samples is None


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["bridge", "raw"])
def test_reject_a_reference_substituted_for_an_explicit_actor_before_workers_start(tmp_path, build_calls, mode):
    job, directory = first_job(tmp_path)
    actor = tmp_path / "actor"
    actor.mkdir()
    (actor / "config.json").write_text('{"model_type": "unsupported"}')
    args = build_calls["args"]
    args.megatron_to_hf_mode = mode
    args.hf_checkpoint = str(actor)
    args.load = args.ref_load = str(tmp_path / "reference")
    with pytest.raises(ValueError, match="explicit actor"):
        start_slime_runner(
            settings(f"--load={actor}", f"--hf-checkpoint={actor}", f"--ref-load={args.ref_load}"), job, directory
        )
    assert "start" not in build_calls["events"]


@pytest.mark.integration
def test_bridge_mode_startup_of_a_deployment_that_names_no_model_keeps_its_load(tmp_path: Path) -> None:
    """Each job's driver adds the --hf-checkpoint of its scenario's model; the startup parse has none."""
    args = SimpleNamespace(
        megatron_to_hf_mode="bridge", load=str(tmp_path), ref_load=None, hf_checkpoint=None, start_rollout_id=None
    )
    startup.use_megatron_bridge_first_start_load(args)
    assert (args.load, args.start_rollout_id) == (str(tmp_path), None)

    first = start_args(tmp_path / "empty", load="/models/test", override_opt_param_scheduler=False)
    startup.load_start_checkpoint(first, None, None)
    assert first.override_opt_param_scheduler is False
    assert not getattr(first, "reef_auto_override_opt_param_scheduler", False)


def start_args(tmp_path: Path, **overrides: object) -> SimpleNamespace:
    """The arguments that ``load_start_checkpoint`` reads and sets, for the save root ``tmp_path / "megatron"``."""
    values: dict[str, object] = {
        "save": str(tmp_path / "megatron"),
        "load": str(tmp_path / "megatron"),
        "no_load_optim": False,
        "no_load_rng": False,
        "finetune": False,
        "ckpt_step": None,
        "reef_load_optimizer_state": None,
    }
    return SimpleNamespace(**{**values, **overrides})


def saved_rollout(
    tmp_path: Path, rollout_id: int, record: dict[str, bool] | None, *, latest: int | None = None
) -> None:
    """Save rollout ``rollout_id``'s Megatron checkpoint, with a record of ``record`` unless that is None."""
    megatron = tmp_path / "megatron"
    (megatron / f"iter_{rollout_id:07d}").mkdir(parents=True)
    (megatron / "latest_checkpointed_iteration.txt").write_text(str(rollout_id if latest is None else latest))
    if record is not None:
        stored = {"version": 1, "status": "COMPLETE", "job_id": "job", "rollout_id": rollout_id, "bytes": 1}
        write_json(checkpoint_record_path(tmp_path, rollout_id), {**stored, "reward": None, **record})


@pytest.mark.property
@pytest.mark.parametrize("recorded", [None, False, True])
def test_requested_optimizer_restore_matches_the_selected_checkpoint_record(tmp_path, caplog, recorded):
    # The latest rollout deliberately records the opposite decision.
    saved_rollout(tmp_path, 30, {"has_optimizer_state": not recorded})
    saved_rollout(tmp_path, 23, {} if recorded is None else {"has_optimizer_state": recorded}, latest=30)
    for requested in (True, False, None):
        args = start_args(tmp_path, load=str(tmp_path / "elsewhere"))
        caplog.clear()
        if requested and not recorded:
            message = "states that it holds none" if recorded is False else "does not say that it holds one"
            with pytest.raises(ValueError, match=message):
                startup.check_start_checkpoint(args, 23, requested)
            assert args.ckpt_step is None
            continue
        loaded = recorded is True and requested is not False
        with caplog.at_level(logging.WARNING, logger=startup.__name__):
            startup.load_start_checkpoint(args, 23, requested)
        assert (args.load, args.ckpt_step, args.no_load_optim) == (str(tmp_path / "megatron"), 23, not loaded)
        assert [entry.levelno for entry in caplog.records] == ([] if loaded else [logging.WARNING])


@pytest.mark.property
@hypothesis_settings(max_examples=36, deadline=None)
@given(st.integers(0, 1000), st.booleans(), st.sampled_from([True, False, None]), st.booleans(), st.booleans())
@example(5, True, None, False, False)
@example(5, True, None, True, False)
@example(5, True, None, False, True)
@example(5, True, True, False, False)
@example(5, True, False, False, False)
@example(5, False, None, False, False)
def test_job_options_control_scheduler_override_opt_out(step, saved, requested, disabled, keep):
    from reef.train.slime_backend.reef_adapters.train_groups import resolve_default_scheduler_override

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)

        def fake_prepare(arguments: list[str], *, execution: object) -> tuple[SimpleNamespace, object]:
            parsed = start_args(
                tmp_path,
                override_opt_param_scheduler="--override-opt-param-scheduler" in arguments,
                use_checkpoint_opt_param_scheduler="--use-checkpoint-opt-param-scheduler" in arguments,
                reef_auto_override_opt_param_scheduler=False,
                reef_override_opt_param_scheduler_disabled=False,
            )
            return parsed, None

        monkeypatch.setattr(argument_module, "prepare_slime_arguments", fake_prepare)
        monkeypatch.setattr(argument_module, "loss_family_arguments", lambda args, family, arguments: (args, None))
        saved_rollout(tmp_path, step, {"has_optimizer_state": saved})
        options = {}
        if disabled:
            options["override-opt-param-scheduler"] = False
        if keep:
            options["use-checkpoint-opt-param-scheduler"] = True
        parameters = SlimeJobParameters.from_parameters({"objective": REWARD_OBJECTIVE, "options": options})
        args, _, _ = argument_module.job_slime_arguments(settings(), resolve_loss_family(REWARD_OBJECTIVE), parameters)
        assert args.reef_override_opt_param_scheduler_disabled is disabled
        assert args.use_checkpoint_opt_param_scheduler is keep
        if requested and not saved:
            with pytest.raises(ValueError, match="states that it holds none"):
                startup.load_start_checkpoint(args, step, requested)
            assert args.ckpt_step is None
            return
        startup.load_start_checkpoint(args, step, requested)
        auto = saved and requested is not False and not disabled
        assert args.reef_auto_override_opt_param_scheduler is auto
        assert args.override_opt_param_scheduler is False
        resolved = resolve_default_scheduler_override(args, base_args=args)
        assert resolved.override_opt_param_scheduler is (auto and not keep)
        assert args.override_opt_param_scheduler is False
        assert not (resolved.override_opt_param_scheduler and resolved.use_checkpoint_opt_param_scheduler)


@pytest.mark.unit
def test_a_job_cannot_continue_a_rollout_whose_checkpoint_retention_deleted(tmp_path: Path, build_calls) -> None:
    storage = checkpoint_storage(tmp_path)
    actor = FakeTrainGroup(storage.hf_template, megatron_root=storage.megatron_root)
    # Keep one previously saved pair in addition to the space reserved for the next save.
    reservation = storage.validate_capacity()["reservation_bytes"]
    storage.config = replace(storage.config, max_storage_bytes=reservation + 2)
    for rollout_id in (3, 6, 9):
        with storage.admit(rollout_id=rollout_id) as plan:
            assert not plan["blocked"], plan["reasons"]
            actor.save_model(rollout_id)
            storage.complete(f"job-{rollout_id}", rollout_id, reward=None)
    assert not any(path.exists() for path in storage.pair_paths(3))
    with pytest.raises(ValueError, match="checkpoint retention deleted it"):
        start_slime_runner(settings(), *first_job(tmp_path, 3))
    assert "start" not in build_calls["events"]

    # The surviving older checkpoint is still a legal start and cannot overwrite the latest.
    runner = start_slime_runner(settings(), *first_job(tmp_path, 6))
    try:
        assert runner.loaded_rollout_id == 6
        assert runner.next_rollout_id == 10
    finally:
        runner.close()


@pytest.mark.unit
def test_the_startup_weights_load_only_on_a_first_start(tmp_path: Path, stacks) -> None:
    # Before any checkpoint, Slime's own parse already chose what the workers load.
    first = start_args(tmp_path, load="/models/test")
    startup.load_start_checkpoint(first, None, None)
    assert first == start_args(tmp_path, load="/models/test")
    with pytest.raises(ValueError, match="the startup weights hold no optimizer state"):
        startup.check_start_checkpoint(start_args(tmp_path), None, True)
    stack = stacks(tmp_path)
    status = stack.run("sft", step=0)
    assert status.state == "finished", status.error
    with pytest.raises(ValueError, match="only before the first saved rollout"):
        startup.load_start_checkpoint(first, None, None)
    assert first == start_args(tmp_path, load="/models/test")
    (checkpoint,) = status.checkpoints
    rollout = SlimeStart.read(Path(checkpoint.path)).rollout_id
    startup.load_start_checkpoint(first, rollout, True)
    assert (first.ckpt_step, first.start_rollout_id, first.no_load_optim) == (0, 1, False)


@pytest.mark.unit
def test_the_next_driver_loads_the_optimizer_state_only_when_its_checkpoint_holds_it(build_calls, tmp_path) -> None:
    # A run saved weights only (--no-save-optim), then dropped the flag: its next driver loads no optimizer state,
    # and the driver after the first checkpoint with one loads it again.
    actor = FakeTrainGroup(str(tmp_path / "hf" / "{rollout_id}"), megatron_root=tmp_path / "megatron")
    for rollout_id, saves_optimizer in ((0, False), (1, True)):
        storage = checkpoint_storage(tmp_path, saves_optimizer=saves_optimizer)
        with storage.admit(rollout_id=rollout_id):
            actor.save_model(rollout_id)
            storage.complete(f"job-{rollout_id}", rollout_id, reward=None)
        runner = start_slime_runner(settings(), *first_job(tmp_path, rollout_id))
        runner.close()
        assert runner.args.no_load_optim is not saves_optimizer


@pytest.mark.unit
@pytest.mark.parametrize("rollout_id", [0, 2])
def test_a_job_that_continues_a_saved_rollout_trains_on_the_rollout_its_driver_loaded(
    build_calls, tmp_path, rollout_id
) -> None:
    # The driver of a job in a scenario's save root gets a --load that holds no checkpoint, so Slime's parse sees a
    # first start, as for the scenario's first job.
    vars(build_calls["args"]).update(start_rollout_id=0, finetune=True, no_load_rng=True, ckpt_step=None)
    actor = FakeTrainGroup(str(tmp_path / "hf" / "{rollout_id}"), megatron_root=tmp_path / "megatron")
    storage = checkpoint_storage(tmp_path)
    for saved in (0, 2):
        with storage.admit(rollout_id=saved):
            actor.save_model(saved)
            storage.complete(f"job-{saved}", saved, reward=None)
    job, directory = first_job(tmp_path, rollout_id)
    runner = start_slime_runner(settings(), job, directory)
    runner.close()
    # The workers resume the rollout, with its optimizer state, and the runner holds that rollout.
    args = runner.args
    assert (args.ckpt_step, args.start_rollout_id, args.finetune, args.no_load_rng, args.no_load_optim) == (
        rollout_id,
        rollout_id + 1,
        False,
        False,
        False,
    )
    assert runner.loaded_rollout_id == rollout_id
    runner.check_start(job, SlimeJobParameters.from_parameters(job.parameters))
    # The job saves after the latest rollout, so it overwrites none.
    assert runner.next_rollout_id == 3


# -- The loss family's checks of the workers' arguments, which the component runs before the workers start


def sao_backend_args(**overrides) -> SimpleNamespace:
    values = {
        "loss_type": "policy_loss",
        "use_rollout_logprobs": False,
        "custom_advantage_function_path": "reef.train.slime_backend.objectives.sao.worker.sao_advantages",
        "custom_pg_loss_function_path": "reef.train.slime_backend.objectives.sao.worker.sao_loss",
        "use_critic": True,
        "eps_clip": 0.3,
        "eps_clip_high": 5.0,
        "critic_steps_per_actor": 2,
        "num_critic_only_steps": 0,
        "sao_length_adaptive_lambda": True,
        "sao_lambda_alpha": 1.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.unit
@pytest.mark.parametrize("updates", [0, 1, 2])
def test_recover_confirmed_updates_when_the_native_save_precedes_its_record(tmp_path, stacks, monkeypatch, updates):
    stack = stacks(tmp_path, rank_metrics=[{"_reef_optimizer_updates": updates}])
    job = TrainingJob(
        "job-0",
        "slime",
        stack.component.base_start,
        job_data_ref(batch_for(0)),
        parameters("sft", WARMUP),
        scenario="s",
    )
    directory = stack.component.job_directory(job.job_id)
    directory.mkdir(parents=True)

    def interrupt(*args, **kwargs):
        raise RuntimeError("stop after native save")

    with monkeypatch.context() as patch:
        patch.setattr(stack.storage, "complete", interrupt)
        with pytest.raises(RuntimeError, match="stop after native save"):
            stack.component.run(job, directory)
    assert stack.group.saved == [(0, True)]
    stack.component.close()

    restarted = stacks(tmp_path, start_rollout_id=1)
    plan = restarted.storage.validate_capacity()
    assert not plan["blocked"], plan["reasons"]
    metrics = restarted.component.run(job, directory)
    assert metrics["resumed"] == 1
    assert restarted.group.train_calls == []
    (checkpoint,) = restarted.component.saved(directory)
    assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(WARMUP, updates)


@contextmanager
def trajectory_runner(**options):
    with TemporaryDirectory() as root:
        stack = Stack(Path(root).resolve(), **options)
        try:
            yield stack
        finally:
            stack.component.close()


def trajectory_job(stack: Stack, rows: int, offset: object, interval: int) -> TrainingJob:
    return TrainingJob(
        "job-0",
        "slime",
        stack.start,
        job_data_ref(batch_for(0, rewards=(1.0,) * rows)),
        {
            **parameters("sft"),
            "resume_step": offset,
            "save_interval": interval,
            "scheduling": {"remainder": "partial"},
        },
        scenario="s",
    )


@pytest.mark.unit
@hypothesis_settings(max_examples=10, deadline=None)
@given(rows=st.integers(1, 9), batch=st.integers(1, 4), offset=st.integers(0, 6))
@example(rows=2, batch=1, offset=0)
@example(rows=7, batch=3, offset=1)
@example(rows=2, batch=1, offset=2)
@example(rows=2, batch=1, offset=3)
def test_trajectory_input_offset_keeps_the_original_horizon(rows: int, batch: int, offset: int):
    # Partition the original input before skipping. A final short batch still counts as one step.
    artifacts = [f"artifact-{i}" for i in range(rows)]
    batches = [artifacts[i : i + batch] for i in range(0, rows, batch)]
    with trajectory_runner(global_batch_size=batch) as stack:
        job = trajectory_job(stack, rows, offset, 1)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        if offset > len(batches):
            with pytest.raises(ValueError, match=f"resume_step {offset} exceeds the plan of {len(batches)} batches"):
                stack.component.run(job, directory)
            assert not stack.group.train_calls and not stack.group.saved
            return
        metrics = stack.component.run(job, directory)
        assert metrics["trained_steps"] == len(batches)
        assert [item.step for item in stack.component.saved(directory)] == list(range(offset + 1, len(batches) + 1))
        assert [call["producing_artifact_ids"] for call in stack.processor.calls] == batches[offset:]
        assert [call["external_step_sizes"] for call in stack.processor.calls] == [
            [len(part)] for part in batches[offset:]
        ]
        assert len(stack.group.saved) == len(batches) - offset


@pytest.mark.unit
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    invalid=st.one_of(
        st.booleans(),
        st.integers(max_value=-1),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=8),
        st.none(),
        st.just([]),
        st.just({}),
    )
)
@example(invalid=True)
@example(invalid=False)
@example(invalid=1.0)
@example(invalid="1")
@example(invalid=-1)
@example(invalid=None)
def test_input_offset_requires_a_nonnegative_integer(invalid):
    with trajectory_runner() as stack:
        job = trajectory_job(stack, 2, invalid, 1)
        with pytest.raises(ValueError, match="resume_step must be a nonnegative integer"):
            stack.component.submit(job)
        with pytest.raises(KeyError):
            stack.component.status(job.job_id)
        assert not stack.group.train_calls
        # Admission failures must leave the job ID reusable for the corrected request.
        stack.component.submit(replace(job, parameters={**job.parameters, "resume_step": 1}))
        status = finished(stack.component, job.job_id)
        assert status.state == "finished", status.error
        assert [item.step for item in status.checkpoints] == [2]
        assert [call["producing_artifact_ids"] for call in stack.processor.calls] == [["artifact-1"]]


@pytest.mark.unit
@hypothesis_settings(max_examples=8, deadline=None)
@given(native=st.integers(1, 50), interval=st.integers(2, 6), remaining=st.integers(1, 8), offset=st.integers(1, 6))
@example(native=7, interval=3, remaining=4, offset=1)
def test_offset_inside_an_interval_keeps_checkpoint_steps_separate_from_native_ids(
    native, interval, remaining, offset
):
    with trajectory_runner(start_rollout_id=native) as stack:
        SlimeStart(native - 1, None, {}, None).write(Path(stack.start))
        total = offset + remaining
        job = trajectory_job(stack, total, offset, interval)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        metrics = stack.component.run(job, directory)
        assert metrics["trained_steps"] == total
        # Mark checkpoints on the full plan before discarding its completed prefix.
        stops = [step for step in range(1, total + 1) if step > offset and (step % interval == 0 or step == total)]
        assert [
            (item.step, SlimeStart.read(Path(item.path)).rollout_id) for item in stack.component.saved(directory)
        ] == list(zip(stops, range(native, native + len(stops)), strict=True))
        assert [call["producing_artifact_ids"] for call in stack.processor.calls] == [
            [f"artifact-{i}" for i in range(first, last)]
            for first, last in zip([offset, *stops[:-1]], stops, strict=True)
        ]
        assert stack.group.saved == [(native + i, True) for i in range(len(stops))]


@pytest.mark.unit
def test_startup_samples_do_not_override_a_later_local_save(tmp_path, build_calls):
    job, directory = first_job(tmp_path)
    SlimeStart(None, None, {}, None, 49).write(Path(job.start))
    actor = tmp_path / "actor"
    actor.mkdir()
    (actor / "config.json").write_text("{}")
    args = build_calls["args"]
    args.load = args.hf_checkpoint = str(actor)
    args.ref_load = str(tmp_path / "reference")
    args.megatron_to_hf_mode = "bridge"
    first = start_slime_runner(settings(), job, directory)
    try:
        assert first.args.reef_startup_scheduler_samples == 49
        assert first.args.load == str(actor)
    finally:
        first.close()
    (tmp_path / "megatron" / "iter_0000007").mkdir(parents=True, exist_ok=True)
    (tmp_path / "megatron" / "latest_checkpointed_iteration.txt").write_text("7")
    write_json(directory / ROLLOUT_FILE, {"step": 2, "rollout_id": 7})
    resumed = start_slime_runner(settings(), job, directory)
    try:
        assert resumed.args.ckpt_step == 7
        assert resumed.args.reef_startup_scheduler_samples is None
    finally:
        resumed.close()


@pytest.mark.unit
@pytest.mark.parametrize("updates", [None, 0, 1])
def test_continuing_an_input_plan_cannot_reset_the_recipe_schedule(tmp_path, stacks, updates):
    stack = stacks(tmp_path, rank_metrics=[{"_reef_optimizer_updates": 1}])
    job, directory = first_job(tmp_path)
    job = replace(job, parameters={**parameters("sft", WARMUP), "resume_step": 1})
    if updates is None:
        terminal = replace(job, parameters={**job.parameters, "resume_step": 2})
        assert stack.component.run(terminal, directory)["trained_steps"] == 2
        assert not stack.component.saved(directory)
        with pytest.raises(ValueError, match="original recipe"):
            stack.component.run(job, directory)
        assert not stack.group.train_calls
        return
    state = LearningRateScheduleState(WARMUP, updates)
    SlimeStart(None, None, {}, state, updates).write(Path(job.start))
    stack.component.run(job, directory)
    assert stack.worker_switch(0)["learning_rate_schedule_state"] == state.to_dict()
    (saved,) = stack.component.saved(directory)
    assert saved.step == 2
    assert saved.metrics["learning_rate"] == pytest.approx(WARMUP.learning_rate(updates))
    assert SlimeStart.read(Path(saved.path)).schedule_state == state.advanced(1)


@pytest.mark.unit
@pytest.mark.parametrize("skip", [set(), {0, 2}])
def test_fresh_trajectory_workers_replay_inputs_and_confirmed_schedule(tmp_path, stacks, monkeypatch, skip):
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.single_job import SaveRoot

    data = batch_for(0, rewards=(1.0,) * 49)

    def attempt(name, offset, stop, progress):
        stack = stacks(tmp_path / name, global_batch_size=16)
        root = SaveRoot(stack.root, stack.storage.megatron_root)
        start = root.write_base_start(schedule_progress=progress)
        samples = SlimeStart.read(start).scheduler_samples or 0
        train = stack.group.async_train
        save = stack.group.save_model

        def train_step(*args, **kwargs):
            nonlocal samples
            index = offset + len(stack.group.train_calls)
            applied = int(index not in skip)
            stack.group.rank_metrics = [{"_reef_optimizer_updates": applied}]
            [size] = stack.processor.calls[-1]["external_step_sizes"]
            samples += size * applied
            return train(*args, **kwargs)

        def checkpoint(rollout_id, force_sync):
            save_scheduler_progress(root.megatron_root, rollout_id, samples)
            save(rollout_id, force_sync)

        monkeypatch.setattr(stack.group, "async_train", train_step)
        monkeypatch.setattr(stack.group, "save_model", checkpoint)
        monkeypatch.setattr(stack.component, "stopping", lambda directory: offset + len(stack.group.saved) == stop)
        options = {
            **parameters("sft", WARMUP),
            "save_interval": 1,
            "resume_step": offset,
            "scheduling": {"remainder": "partial"},
        }
        job = TrainingJob("job", "slime", str(start), job_data_ref(data), options, scenario="s")
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        assert stack.component.run(job, directory)["trained_steps"] == stop
        trace = []
        for call, item in zip(stack.processor.calls, stack.component.saved(directory), strict=True):
            rollout_id = SlimeStart.read(Path(item.path)).rollout_id
            progress = root.schedule_progress(rollout_id)
            trace.append((item.step, call["producing_artifact_ids"], item.metrics.get("learning_rate"), progress))
        return trace, progress

    expected, end = attempt("reference", 0, 4, None)
    assert end["scheduler_samples"] == 49 - 16 * len(skip)
    assert end["schedule_state"]["completed_steps"] == 4 - len(skip)
    assert [len(row[1]) for row in expected] == [16, 16, 16, 1]
    progress = None
    actual = []
    for offset in range(5):
        trace, progress = attempt(str(offset), offset, min(offset + 1, 4), progress)
        actual.extend(trace)
    assert actual == expected


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["bridge", "raw"])
@pytest.mark.parametrize("samples", [0, 49])
def test_startup_schedule_refuses_slime_fallback_to_the_reference(tmp_path, build_calls, mode, samples):
    job, directory = first_job(tmp_path)
    SlimeStart(None, None, {}, None, samples).write(Path(job.start))
    args = build_calls["args"]
    args.megatron_to_hf_mode = mode
    args.load = args.ref_load = str(tmp_path / "reference")
    args.hf_checkpoint = str(tmp_path / "actor")
    Path(args.load).mkdir()
    (Path(args.load) / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="startup schedule"):
        start_slime_runner(settings(), job, directory)
    assert "start" not in build_calls["events"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("second_objective", "second_options", "second_load_optimizer_state", "reuses_serving"),
    [
        ("slime_dataset", {"lr": 1e-6}, None, True),
        ("slime_dataset", {"lr": 5e-7, "clip-grad": 0.5}, None, True),
        ("slime_dataset", {"lr": 1e-6, "weight-decay": 0.1}, None, True),
        ("slime_dataset", {"lr": 1e-6}, True, True),
        ("slime_dataset", {"lr": 1e-6}, False, True),
        ("sft", {"lr": 1e-6, "disable-compute-advantages-and-returns": True}, None, True),
        ("slime_dataset", {"lr": 1e-6, "rollout-temperature": 0.9}, None, False),
        ("slime_dataset", {"lr": 1e-6, "rollout-batch-size": 4}, None, False),
        ("slime_dataset", {"lr": 1e-6, "rollout-max-response-len": 256}, None, False),
    ],
    ids=[
        "same-parameters",
        "another-lr-and-clip-grad",
        "another-weight-decay",
        "load-optimizer-state-true",
        "load-optimizer-state-false",
        "sft-after-slime-dataset",
        "another-rollout-temperature",
        "another-rollout-batch-size",
        "another-rollout-max-response-len",
    ],
)
def test_a_job_with_other_parameters_follows_the_serving_session(
    tmp_path, build_calls, monkeypatch, second_objective, second_options, second_load_optimizer_state, reuses_serving
) -> None:
    pytest.importorskip("ray")
    pytest.importorskip("slime")
    install_slime_parser_stubs()
    from slime.ray import placement_group, rollout, serving

    from reef.train.slime_backend import rollout_group
    from reef.train.slime_backend.reef_adapters import slime_arguments

    monkeypatch.setattr(slime_arguments, "configure_reef_loss_args", configure_reef_loss_args_real)

    actors: dict[str, Any] = {}
    serving_created: list[int] = []
    disposed: list[str] = []
    train_args: list[SlimeArguments] = []
    base = build_calls["args"]
    base.rollout_num_gpus = 2
    base.use_critic = False
    base.offload_train = False
    base.rollout_data_transport = "object-store"
    base.rollout_external = False
    base.ci_test = False
    base.check_weight_update_equal = False
    base.rollout_health_check_timeout = 1
    base.sglang_router_ip = "127.0.0.1"
    base.sglang_router_port = 30000
    base.rollout_temperature = 0.6
    base.rollout_batch_size = 2
    base.over_sampling_batch_size = 2
    base.rollout_max_response_len = 128
    base.data_source_path = "slime.data.data_source.RolloutDataSourceWithBuffer"
    base.rollout_function_path = "slime.rollout.sglang_rollout.generate_rollout"
    base.global_batch_size = 2
    base.n_samples_per_prompt = 2
    base.advantage_estimator = "grpo"
    base.rewards_normalization = True
    base.use_score_centering = False
    base.score_centering = False
    base.score_centering_top_k = 128
    base.score_centering_min_tail_mass = 1e-6
    base.reef_rollout_tensor_dtypes = {}
    base.reef_external_batch_keys = ()
    base.reef_rollout_log_skip_keys = ()
    base.lr = 1e-6
    base.clip_grad = 1.0
    base.weight_decay = 0.01
    base.start_weight_decay = 0.01
    base.end_weight_decay = 0.01
    base.loss_type = "policy_loss"

    class LocalActor:
        def __init__(self, value: Any) -> None:
            self.value = value

        def __getattr__(self, name: str) -> Any:
            return SimpleNamespace(remote=getattr(self.value, name))

    class FakeManager:
        def __init__(self, *args: Any, **options: Any) -> None:
            pass

        def detach_training(self) -> None:
            pass

        def dispose(self, timeout: float | None = None) -> None:
            pass

        def attach_training(self, args: Any, deployment: Any) -> Any:
            return SimpleNamespace(restore_plan=None, reused=deployment.reused, apply=lambda value: value)

    real_serving = serving.ServingCluster.__ray_metadata__.modified_class

    class TrackedServing(real_serving):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            serving_created.append(1)
            super().__init__(*args, **kwargs)

    def parse(arguments: list[str]) -> SlimeArguments:
        parsed = SlimeArguments(**vars(base))
        parsed.compute_advantages_and_returns = "--disable-compute-advantages-and-returns" not in arguments
        for flag, _, value in (argument.partition("=") for argument in arguments):
            if flag in ("--lr", "--clip-grad", "--rollout-temperature"):
                setattr(parsed, flag[2:].replace("-", "_"), float(value))
            elif flag == "--weight-decay":
                # Mirror Megatron's validate_args for the default constant weight-decay schedule.
                parsed.weight_decay = parsed.start_weight_decay = parsed.end_weight_decay = float(value)
            elif flag in ("--rollout-batch-size", "--rollout-max-response-len"):
                setattr(parsed, flag[2:].replace("-", "_"), int(value))
        if "--rollout-batch-size" in [argument.partition("=")[0] for argument in arguments]:
            parsed.over_sampling_batch_size = parsed.rollout_batch_size
        return parsed

    def actor_class(ray_class: Any) -> Any:
        real = getattr(getattr(ray_class, "__ray_metadata__", None), "modified_class", ray_class)

        def options(name: str | None = None, **_: Any) -> Any:
            def remote(*args: Any, **kwargs: Any) -> LocalActor:
                if name is None:
                    return LocalActor(real(*args, **kwargs))
                if name not in actors:
                    actors[name] = LocalActor(real(*args, **kwargs))
                return actors[name]

            return SimpleNamespace(remote=remote)

        return SimpleNamespace(options=options)

    def get_actor(name: str, namespace: str) -> LocalActor:
        if name not in actors:
            raise ValueError(name)
        return actors[name]

    def kill(actor: LocalActor, no_restart: bool) -> None:
        for name in [key for key, running in actors.items() if running is actor]:
            actors.pop(name)
            disposed.append(name)

    fake_ray = SimpleNamespace(
        get=lambda value, timeout=None: value,
        kill=kill,
        get_actor=get_actor,
        get_runtime_context=lambda: SimpleNamespace(get_job_id=lambda: "driver"),
    )
    for module in (placement_group, serving, rollout_group):
        monkeypatch.setattr(module, "ray", fake_ray)
    monkeypatch.setattr(
        placement_group,
        "create_placement_groups",
        lambda args: {role: (None, [0, 1], [0, 1]) for role in ("actor", "critic", "rollout")},
    )
    monkeypatch.setattr("slime.backends.sglang_utils.deployment.start_rollout_servers", lambda args, pg: ({}, []))
    monkeypatch.setattr(serving, "Lock", actor_class(object))
    monkeypatch.setattr(serving, "ServingCluster", actor_class(TrackedServing))
    monkeypatch.setattr(rollout, "RolloutManager", actor_class(FakeManager))
    monkeypatch.setattr(startup, "parse_slime_args", parse)
    monkeypatch.setattr(slime_runner, "retire_lease", lambda lease, nodes: None)

    def create_groups(args: SlimeArguments, *_: Any, **__: Any) -> tuple[FakeTrainGroup, None]:
        train_args.append(args)
        return FakeTrainGroup(args.save_hf), None

    monkeypatch.setattr(slime_runner, "create_train_groups", create_groups)
    monkeypatch.setattr(
        slime_runner, "prepare_checkpoint_storage", lambda args, retention, **_: checkpoint_storage(tmp_path)
    )
    if second_load_optimizer_state is True:
        started_jobs = 0

        def continued(job: Any, directory: Path, megatron_root: Path) -> int | None:
            nonlocal started_jobs
            started_jobs += 1
            return None if started_jobs == 1 else 0

        monkeypatch.setattr(slime_runner, "continued_rollout_id", continued)
        monkeypatch.setattr(startup, "check_start_in_save_root", lambda save, rollout_id, load_opt: bool(load_opt))

    def start_job(objective: str, options: dict[str, object], load_optimizer_state: bool | None = None) -> None:
        job, directory = first_job(tmp_path, objective=objective)
        job.parameters["options"] = options
        if objective == "slime_dataset":
            job.parameters["dataset"] = {"path": str(tmp_path / "prompts.jsonl")}
        job.parameters["load_optimizer_state"] = load_optimizer_state
        start_slime_runner(settings(), job, directory, serving=True).close()

    start_job("slime_dataset", {"lr": 1e-6})
    start_job(second_objective, second_options, second_load_optimizer_state)

    assert len(serving_created) == (1 if reuses_serving else 2)
    assert bool(disposed) is (not reuses_serving)
    # Training workers still receive the full job-specific options.
    if "lr" in second_options:
        assert train_args[1].lr == second_options["lr"]
    if "clip-grad" in second_options:
        assert train_args[1].clip_grad == second_options["clip-grad"]
    if "weight-decay" in second_options:
        assert train_args[1].weight_decay == second_options["weight-decay"]
        assert train_args[1].start_weight_decay == second_options["weight-decay"]
        assert train_args[1].end_weight_decay == second_options["weight-decay"]
    assert train_args[1].loss_family == second_objective.removesuffix("_dataset")
    if second_load_optimizer_state is not None:
        assert train_args[1].reef_load_optimizer_state is second_load_optimizer_state


@pytest.mark.property
@given(st.floats(1e-7, 1e-3), st.floats(0.0, 1.0), st.floats(0.1, 2.0), st.integers(1, 128))
@example(2e-6, 0.01, 0.8, 4)
def test_serving_session_args_keeps_rollout_fields_and_normalizes_non_rollout_source(rate, decay, temperature, batch):
    training = {
        "lr": rate,
        "gamma": 0.99,
        "clip_grad": 0.5,
        "weight_decay": decay,
        "start_weight_decay": decay,
        "end_weight_decay": decay,
        "loss_family": "sft",
        "loss_family_ref": "reef.train.slime_backend.objectives.sft:SftAlgorithm",
        "loss_type": "sft_loss",
        "compute_advantages_and_returns": False,
        "reef_load_optimizer_state": True,
        "custom_rollout_data_keys": ("k",),
    }
    default = "slime.data.data_source.RolloutDataSourceWithBuffer"
    serving = {"rollout_temperature": temperature, "rollout_batch_size": batch, "data_source_path": default}
    args = SlimeArguments(**training, **serving)
    assert vars(serving_session_args(args, is_rollout=True)) == serving
    assert vars(serving_session_args(args, is_rollout=False)) == {
        **serving,
        "data_source_path": "reef.train.slime_backend.dataset_source.ReefDatasetSource",
    }
    assert vars(args) == {**training, **serving}
    asynchronous = {
        "rollout_sample_hook_path": [],
        "data_source_path": "slime.data.queue_data_source.QueueDataSource",
        "rollout_function_path": "slime.rollout.fully_async_rollout.generate_rollout_fully_async",
        "eval_function_path": "slime.rollout.sglang_rollout.generate_rollout",
        "eval_datasets": [SimpleNamespace(custom_rm_path=None, custom_generate_function_path=None)],
    }
    projected = serving_session_args(SlimeArguments(**training, **asynchronous), is_rollout=True)
    assert vars(projected) == asynchronous


@pytest.mark.property
@pytest.mark.parametrize(
    "hook_fields",
    [
        {},
        {"custom_rm_path": "pkg.hooks.reward"},
        {"eval_custom_rm_path": "pkg.hooks.eval_reward"},
        {"custom_reward_post_process_path": "pkg.hooks.post_reward"},
        {"custom_convert_samples_to_train_data_path": "pkg.hooks.convert"},
        {"custom_generate_function_path": "pkg.hooks.generate"},
        {"rollout_sample_hook_path": ["pkg.hooks.sample"]},
        {"rollout_sample_filter_path": "pkg.hooks.sample_filter"},
        {"rollout_all_samples_process_path": "pkg.hooks.process_all"},
        {"dynamic_sampling_filter_path": "pkg.hooks.dynamic_filter"},
        {"buffer_filter_path": "pkg.hooks.buffer_filter"},
        {"custom_rollout_log_function_path": "pkg.hooks.rollout_log"},
        {"custom_eval_rollout_log_function_path": "pkg.hooks.eval_rollout_log"},
        {"data_source_path": "pkg.hooks.CustomDataSource"},
        {"rollout_function_path": "pkg.hooks.custom_rollout"},
        {"eval_function_path": "pkg.hooks.custom_eval"},
        {"eval_datasets": [SimpleNamespace(custom_rm_path="pkg.hooks.ds_rm", custom_generate_function_path=None)]},
        {"eval_datasets": [{"custom_generate_function_path": "pkg.hooks.ds_gen"}]},
    ],
)
@given(field=st.sampled_from(["lr", "gamma", "loss_type", "weight_decay", "start_weight_decay", "end_weight_decay"]))
def test_serving_session_args_keeps_full_args_when_rollout_hook_is_configured(hook_fields, field) -> None:
    pytest.importorskip("slime")
    training = {
        "lr": 2e-6,
        "gamma": 0.99,
        "loss_type": "policy_loss",
        "weight_decay": 0.01,
        "start_weight_decay": 0.01,
        "end_weight_decay": 0.01,
    }
    base = {
        **training,
        "reef_load_optimizer_state": True,
        "rollout_temperature": 0.8,
        "rollout_batch_size": 4,
        "data_source_path": "reef.train.slime_backend.dataset_source.ReefDatasetSource",
        "rollout_function_path": "slime.rollout.sglang_rollout.generate_rollout",
        **hook_fields,
    }
    changed = {**base, field: "custom_loss" if field == "loss_type" else training[field] * 2}
    original = serving_session_args(SlimeArguments(**base), is_rollout=True)
    updated = serving_session_args(SlimeArguments(**changed), is_rollout=True)
    if hook_fields:
        assert vars(original) == base and vars(updated) == changed
    else:
        assert vars(original) == vars(updated)
        assert training.keys().isdisjoint(vars(original))
    assert (serving_config_digest(original) != serving_config_digest(updated)) is bool(hook_fields)


@pytest.mark.integration
def test_batch_builder_reward_post_process_hook_reads_training_args(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("slime")
    install_slime_parser_stubs()
    from slime.data.batch_builder import BatchBuilder

    hook_file = tmp_path / "custom_rollout_hook.py"
    hook_file.write_text(
        "def post_process(args, samples):\n"
        "    assert args.loss_type == 'policy_loss'\n"
        "    assert args.lr == 3e-6\n"
        "    raw = [sample.reward for sample in samples]\n"
        "    return raw, [reward * args.gamma for reward in raw]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    args = SlimeArguments(
        lr=3e-6,
        gamma=0.97,
        loss_type="policy_loss",
        rollout_function_path="slime.rollout.sglang_rollout.generate_rollout",
        data_source_path="reef.train.slime_backend.dataset_source.ReefDatasetSource",
        custom_reward_post_process_path="custom_rollout_hook.post_process",
        custom_convert_samples_to_train_data_path=None,
    )
    serving_args = serving_session_args(args, is_rollout=True)
    builder = BatchBuilder(serving_args)

    raw, processed = builder._post_process_rewards([SimpleNamespace(reward=2.0)])
    assert raw == [2.0]
    assert processed == [pytest.approx(1.94)]

    # Changing a training field read by the hook changes the session digest so engines restart cleanly.
    changed = SlimeArguments(**{**vars(args), "gamma": 0.5})
    updated = serving_session_args(changed, is_rollout=True)
    assert serving_config_digest(updated) != serving_config_digest(serving_args)
    assert BatchBuilder(updated)._post_process_rewards([SimpleNamespace(reward=2.0)]) == ([2.0], [1.0])


@pytest.mark.unit
@pytest.mark.parametrize(
    "stop",
    [
        "before_tracker",
        "during_hf_export",
        "after_save_before_receipt",
        "between_actor_and_critic",
        "after_saved_before_record_rollout",
    ],
)
def test_crash_recovery_across_all_slime_save_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.reef_adapters.training_job.storage import (
        HF_COMPLETE_MARKER,
        MEGATRON_TRACKER,
        checkpoint_has_optimizer_state,
        pending_scheduler_path,
    )
    from reef.train.slime_backend.settings import SlimeSettings

    class PassedPreflightError(Exception):
        """``SlimeWorkers.start`` passed preflight and intent checks."""

    retention = RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0)
    settings = SlimeSettings(("--unused",), {"execution": {"training": "ray"}}, "ray://unused", "test")
    with_critic = stop == "between_actor_and_critic"
    (tmp_path / "model").mkdir(parents=True)
    (tmp_path / "model" / "model.safetensors").write_bytes(b"0" * 4096)
    args = worker_args(
        tmp_path,
        no_save_optim=False,
        megatron_lora_rank=0,
        use_critic=with_critic,
        critic_save=str(tmp_path / "megatron-critic") if with_critic else None,
    )
    storage = CheckpointStorage(
        retention,
        hf_template=args.save_hf,
        megatron_root=args.save,
        critic_root=args.critic_save,
        source_hf=args.hf_checkpoint,
        measure=_allocated_bytes,
        disk_usage=lambda path: SimpleNamespace(total=1 << 40, free=1 << 40),
        saves_optimizer=True,
    )
    stack = Stack(
        tmp_path,
        storage=storage,
        critic=with_critic,
        megatron_lora_rank=0,
        use_critic=with_critic,
        critic_save=args.critic_save,
    )
    try:
        job = TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0)),
            {**parameters("sft"), "load_optimizer_state": True},
            scenario="s",
        )
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        actor_save = stack.group.save_model
        record_saved = storage.record_saved
        complete = storage.complete

        def stopped_actor_save(rollout_id: int, force_sync: bool = False) -> None:
            if stop == "before_tracker":
                iteration = storage.megatron_root / f"iter_{rollout_id:07d}"
                iteration.mkdir(parents=True)
                (iteration / "partial").write_text("partial", encoding="utf-8")
                save_scheduler_progress(storage.megatron_root, rollout_id, 2)
                hf = Path(args.save_hf.format(rollout_id=rollout_id))
                hf.mkdir(parents=True)
                (hf / "partial.safetensors").write_text("partial", encoding="utf-8")
                raise SystemExit(1)
            actor_save(rollout_id, force_sync=force_sync)
            if stop == "during_hf_export":
                hf = Path(args.save_hf.format(rollout_id=rollout_id))
                (hf / "model.safetensors").unlink()
                (hf / HF_COMPLETE_MARKER).unlink()
                raise SystemExit(1)

        def stopped_critic_save(rollout_id: int, force_sync: bool = False) -> None:
            assert storage.critic_root is not None
            partial = storage.critic_root / f"iter_{rollout_id:07d}"
            partial.mkdir(parents=True)
            (partial / "partial").write_text("partial", encoding="utf-8")
            save_scheduler_progress(storage.critic_root, rollout_id, 2)
            raise SystemExit(1)

        def stopped_record_saved(*call_args: Any, **call_kwargs: Any) -> None:
            if stop == "after_save_before_receipt":
                raise SystemExit(1)
            record_saved(*call_args, **call_kwargs)

        def stopped_complete(*call_args: Any, **call_kwargs: Any) -> None:
            complete(*call_args, **call_kwargs)
            if stop == "after_saved_before_record_rollout":
                raise SystemExit(1)

        monkeypatch.setattr(stack.group, "save_model", stopped_actor_save)
        if with_critic:
            assert stack.critic is not None
            monkeypatch.setattr(stack.critic, "save_model", stopped_critic_save)
        monkeypatch.setattr(storage, "record_saved", stopped_record_saved)
        monkeypatch.setattr(storage, "complete", stopped_complete)

        with pytest.raises(SystemExit):
            stack.component.run(job, directory)
    finally:
        stack.component.close()

    def probe_start(target_job: TrainingJob, target_dir: Path) -> str:
        monkeypatch.setattr(slime_runner, "job_slime_arguments", lambda *_: (args, None, retention))
        monkeypatch.setattr(
            slime_runner, "SlimeDeploymentResources", lambda *_a, **_kw: (_ for _ in ()).throw(PassedPreflightError())
        )
        try:
            slime_runner.SlimeWorkers().start(settings, target_job, target_dir)
        except PassedPreflightError:
            return "starts"
        except (RuntimeError, ValueError) as exc:
            return f"{type(exc).__name__}: {exc}"
        return "unexpected"

    other = TrainingJob("job-1", "slime", stack.component.base_start, job.data, job.parameters, scenario="s")
    if stop == "before_tracker":
        # Startup weights carry no optimizer state after Case 1 cleans the uncommitted rollout.
        assert "startup weights hold no optimizer state" in probe_start(job, directory)
        retry_job = replace(job, parameters={**parameters("sft"), "load_optimizer_state": None})
        assert probe_start(retry_job, directory) == "starts"
    else:
        assert probe_start(job, directory) == "starts"
    other_outcome = probe_start(other, stack.component.job_directory("job-1"))
    if stop == "during_hf_export":
        assert "rollout 0 of job job-0" in other_outcome and "incomplete save" in other_outcome
        assert not Path(args.save_hf.format(rollout_id=0)).exists()
        assert storage.intent_path.exists()
    else:
        assert not storage.intent_path.exists()
        assert not storage.receipt_path.exists()
        if stop == "before_tracker":
            assert not (storage.megatron_root / "iter_0000000").exists()
            assert not pending_scheduler_path(storage.megatron_root, 0).exists()
            retry_other = replace(other, parameters={**parameters("sft"), "load_optimizer_state": None})
            assert probe_start(retry_other, stack.component.job_directory("job-1")) == "starts"
        else:
            assert "unowned checkpoint assets" not in other_outcome
            assert storage.check_rollout_owner("job-0", 0)
            assert checkpoint_has_optimizer_state(storage.megatron_root, 0) is True
            if with_critic:
                assert storage.critic_root is not None
                assert not (storage.critic_root / "iter_0000000").exists()
                assert not (storage.critic_root / MEGATRON_TRACKER).exists()

    expected_start_rollout = 0 if stop == "before_tracker" else 1
    assert continued_rollout_id(job, directory, storage.megatron_root) == (None if stop == "before_tracker" else 0)
    if stop != "before_tracker":
        assert checkpoint_has_optimizer_state(storage.megatron_root, 0) is True

    monkeypatch.undo()
    resumed_storage = CheckpointStorage(
        retention,
        hf_template=args.save_hf,
        megatron_root=args.save,
        critic_root=args.critic_save,
        source_hf=args.hf_checkpoint,
        measure=_allocated_bytes,
        disk_usage=lambda path: SimpleNamespace(total=1 << 40, free=1 << 40),
        saves_optimizer=True,
    )
    resumed = Stack(
        tmp_path,
        storage=resumed_storage,
        critic=with_critic,
        start_rollout_id=expected_start_rollout,
        megatron_lora_rank=0,
        use_critic=with_critic,
        critic_save=args.critic_save,
    )
    try:
        metrics = resumed.component.run(job, directory)
        (checkpoint,) = resumed.component.saved(directory)
        assert checkpoint.step == 2
        assert metrics["trained_steps"] == 2
        assert checkpoint_has_optimizer_state(resumed_storage.megatron_root, 0) is True
        assert resumed_storage.check_rollout_owner("job-0", 0)
        assert not resumed_storage.intent_path.exists()
        assert not resumed_storage.receipt_path.exists()
        if stop == "before_tracker":
            assert resumed.group.train_calls == [(0, ["packed"])]
            assert resumed.group.hf_exports == []
        elif stop == "during_hf_export":
            assert resumed.group.train_calls == []
            assert resumed.group.hf_exports == [0]
            assert resumed_storage.is_hf_export_complete(0)
            assert (Path(args.save_hf.format(rollout_id=0)) / "model.safetensors").is_file()
        else:
            assert resumed.group.train_calls == []
            assert resumed.group.hf_exports == []
            if with_critic:
                assert resumed.critic is not None and resumed.critic.saved == []
    finally:
        resumed.component.close()


@pytest.mark.unit
def test_resume_slime_loop_reexports_hf_for_case3_intent(tmp_path: Path) -> None:
    storage = checkpoint_storage(tmp_path)
    stack = Stack(tmp_path, storage=storage, start_rollout_id=1, rollout_group=SimpleNamespace(close=lambda: None))
    try:
        job = TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(JobData("dataset")),
            {"objective": "slime_dataset", "dataset": {"path": "/data/a.jsonl"}},
            scenario="s",
        )
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        write_json(directory / ROLLOUT_FILE, {"rollout_id": 0, "step": 1, "reward": 0.4})
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=0.4, schedule_state=None)
            iteration = storage.megatron_root / "iter_0000000"
            iteration.mkdir(parents=True)
            (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")

        done = stack.component.resume_slime_loop(job, directory)
        assert done == 1
        assert stack.group.hf_exports == [0]
        assert storage.is_hf_export_complete(0)
        assert storage.check_rollout_owner("job-0", 0)
        assert not storage.intent_path.exists()
    finally:
        stack.component.close()


@pytest.mark.unit
def test_case3_recovery_holds_storage_lock_against_concurrent_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage

    retention = RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0)
    (tmp_path / "model").mkdir(parents=True)
    (tmp_path / "model" / "model.safetensors").write_bytes(b"0" * 4096)
    args = worker_args(tmp_path, no_save_optim=False, megatron_lora_rank=0)
    other_args = worker_args(tmp_path, no_save_optim=False, megatron_lora_rank=0)
    storage = CheckpointStorage(
        retention,
        hf_template=args.save_hf,
        megatron_root=args.save,
        source_hf=args.hf_checkpoint,
        measure=_allocated_bytes,
        disk_usage=lambda path: SimpleNamespace(total=1 << 40, free=1 << 40),
        saves_optimizer=True,
    )
    stack = Stack(tmp_path, storage=storage, start_rollout_id=1, megatron_lora_rank=0)
    export_started = threading.Event()
    allow_export_finish = threading.Event()
    preflight_done = threading.Event()
    errors: list[BaseException] = []
    hf_dir, actor_dir = storage.pair_paths(0)
    staging_dir = storage.hf_root / ".reef-staging-0"

    try:
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=0.4, schedule_state=None)
            actor_dir.mkdir(parents=True)
            (actor_dir / "state").write_text("megatron", encoding="utf-8")
            (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")

        original_export_hf = stack.group.export_hf

        def slow_export_hf(rollout_id: int) -> None:
            hf_dir.mkdir(parents=True, exist_ok=True)
            (hf_dir / "partial.safetensors").write_bytes(b"partial")
            staging_dir.mkdir(parents=True, exist_ok=True)
            (staging_dir / "staged").write_bytes(b"staged")
            export_started.set()
            assert allow_export_finish.wait(timeout=5.0)
            original_export_hf(rollout_id)

        monkeypatch.setattr(stack.group, "export_hf", slow_export_hf)

        def run_recovery() -> None:
            try:
                stack.component.complete_recovered_rollout("job-0", 0, reward=0.4, schedule_state=None)
            except BaseException as exc:
                errors.append(exc)

        def run_preflight() -> None:
            try:
                prepare_checkpoint_storage(other_args, retention)
            except BaseException as exc:
                errors.append(exc)
            finally:
                preflight_done.set()

        recovery_thread = threading.Thread(target=run_recovery)
        preflight_thread = threading.Thread(target=run_preflight)
        recovery_thread.start()
        assert export_started.wait(timeout=5.0)

        preflight_thread.start()
        # Concurrent preflight must block on the storage lock rather than reconciling away in-progress dirs.
        assert not preflight_done.wait(timeout=0.25)
        assert (hf_dir / "partial.safetensors").is_file()
        assert (staging_dir / "staged").is_file()

        allow_export_finish.set()
        recovery_thread.join(timeout=5.0)
        preflight_thread.join(timeout=5.0)
        assert not recovery_thread.is_alive()
        assert not preflight_thread.is_alive()
        assert preflight_done.is_set()
        assert errors == []
        assert storage.is_hf_export_complete(0)
        assert storage.check_rollout_owner("job-0", 0)
        assert not storage.intent_path.exists()
    finally:
        allow_export_finish.set()
        stack.component.close()


@pytest.mark.unit
def test_case3_recovery_applies_required_evictions_before_export_hf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path
    source_hf = tmp_path / "model"
    source_hf.mkdir(parents=True)
    # Non-LoRA with optimizer state reserves 8 * source_hf = 1,000 bytes.
    (source_hf / "model.safetensors").write_bytes(b"0" * 125)

    def logical_bytes(path: Path) -> int:
        if not path.exists() or path.is_symlink() or path.is_file():
            return path.lstat().st_size if path.exists() or path.is_symlink() else 0
        return sum(logical_bytes(child) for child in path.iterdir())

    def disk_usage(_path: Path) -> SimpleNamespace:
        deleted = 0 if (root / "hf" / "0").exists() else 500
        free = 100 + deleted
        return SimpleNamespace(total=4000, used=4000 - free, free=free)

    storage = CheckpointStorage(
        RetentionSettings(max_storage_bytes=3000, min_free_space_bytes=0),
        hf_template=str(root / "hf" / "{rollout_id}"),
        megatron_root=root / "megatron",
        source_hf=source_hf,
        measure=logical_bytes,
        disk_usage=disk_usage,
        saves_optimizer=True,
    )
    stack = Stack(tmp_path, storage=storage, start_rollout_id=3, megatron_lora_rank=0)
    try:
        for rollout_id, reward in ((0, 0.1), (1, 0.2)):
            with storage.admit(rollout_id=rollout_id):
                hf_i, actor_i = storage.pair_paths(rollout_id)
                hf_i.mkdir(parents=True, exist_ok=True)
                (hf_i / "data").write_bytes(b"x" * 100)
                write_hf_export_marker(hf_i, rollout_id)
                actor_i.mkdir(parents=True, exist_ok=True)
                (actor_i / "data").write_bytes(b"x" * 400)
                (actor_i.parent / "latest_checkpointed_iteration.txt").write_text(str(rollout_id), encoding="utf-8")
                storage.complete("job-0", rollout_id, reward=reward)

        with storage.admit(rollout_id=2):
            storage.begin_save("job-0", 2, reward=0.3, schedule_state=None)
            _hf2, actor2 = storage.pair_paths(2)
            actor2.mkdir(parents=True, exist_ok=True)
            (actor2 / "data").write_bytes(b"x" * 800)
            (actor2.parent / "latest_checkpointed_iteration.txt").write_text("2", encoding="utf-8")

        # Sanity-check the probe: 100B free plans delete=[0].
        plan = storage.validate_capacity(active_rollouts={2})
        assert not plan["blocked"], plan
        assert plan["delete"] == [0]

        original_export_hf = stack.group.export_hf
        saw_eviction_before_export = False

        def checked_export_hf(rollout_id: int) -> None:
            nonlocal saw_eviction_before_export
            assert rollout_id == 2
            assert not storage.pair_paths(0)[0].exists()
            assert not storage.pair_paths(0)[1].exists()
            assert not storage._record_path(0).exists()
            assert storage.pair_paths(1)[0].exists()
            assert storage.pair_paths(2)[1].exists()
            saw_eviction_before_export = True
            original_export_hf(rollout_id)

        monkeypatch.setattr(stack.group, "export_hf", checked_export_hf)
        stack.component.complete_recovered_rollout("job-0", 2, reward=0.3, schedule_state=None)

        assert saw_eviction_before_export
        assert storage.is_hf_export_complete(2)
        assert storage.check_rollout_owner("job-0", 2)
        assert not storage.intent_path.exists()
    finally:
        stack.component.close()


@pytest.mark.unit
@pytest.mark.parametrize("owner_terminal", [True, False])
def test_slime_workers_start_handles_terminal_vs_resumable_case3_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_terminal: bool
) -> None:
    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend import runner as slime_runner
    from reef.train.slime_backend.checkpoints import SlimeStart
    from reef.train.slime_backend.runner import SlimeWorkers
    from reef.train.slime_backend.settings import SlimeSettings

    (tmp_path / "model").mkdir(parents=True)
    (tmp_path / "model" / "model.safetensors").write_bytes(b"0" * 4096)
    args = worker_args(tmp_path, no_save_optim=False, megatron_lora_rank=0)
    retention = RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0)
    storage = CheckpointStorage(
        retention,
        hf_template=args.save_hf,
        megatron_root=args.save,
        source_hf=args.hf_checkpoint,
        disk_usage=lambda path: SimpleNamespace(total=1 << 40, used=0, free=1 << 40),
        saves_optimizer=True,
    )
    save_root = storage.root
    owner_dir = save_root / "reef-jobs" / "job-0"
    next_dir = save_root / "reef-jobs" / "job-1"
    owner_dir.mkdir(parents=True)
    next_dir.mkdir(parents=True)
    if owner_terminal:
        write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})

    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        _hf0, actor0 = storage.pair_paths(0)
        actor0.mkdir(parents=True)
        (actor0 / "weights").write_bytes(b"x" * 16)
        (actor0.parent / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")

    start_dir = save_root / "reef-starts" / "base"
    SlimeStart(None, None, {}, None).write(start_dir)
    job = TrainingJob(
        "job-1",
        "slime",
        str(start_dir),
        job_data_ref(JobData("sft")),
        {"objective": "sft"},
        scenario="s",
    )
    settings = SlimeSettings(
        ray_address="auto",
        namespace="test",
        execution={"execution": {"training": "ray"}},
        arguments=(
            "--hf-checkpoint",
            args.hf_checkpoint,
            "--save",
            args.save,
            "--save-hf",
            args.save_hf,
            "--num-rollout",
            "1",
        ),
    )

    class StopBeforeRayError(RuntimeError):
        pass

    class FakeResources:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def start(self) -> None:
            raise StopBeforeRayError("reached resources.start")

        def close(self) -> None:
            pass

    monkeypatch.setattr(slime_runner, "job_slime_arguments", lambda *_a, **_kw: (args, None, retention))
    monkeypatch.setattr(slime_runner, "SlimeDeploymentResources", FakeResources)
    monkeypatch.setattr(
        slime_runner,
        "load_start_checkpoint",
        lambda _args, selected, _load_opt: assert_selected(selected),
    )

    def assert_selected(selected: int | None) -> None:
        assert selected is None

    workers = SlimeWorkers()
    if owner_terminal:
        with pytest.raises(StopBeforeRayError):
            workers.start(settings, job, next_dir)
        assert not storage.intent_path.exists()
        assert not storage.pair_paths(0)[1].exists()
        assert not (storage.megatron_root / "latest_checkpointed_iteration.txt").exists()
    else:
        with pytest.raises(RuntimeError, match=r"rollout 0 of job job-0 has an incomplete save"):
            workers.start(settings, job, next_dir)
        assert storage.intent_path.exists()
        assert storage.pair_paths(0)[1].is_dir()
