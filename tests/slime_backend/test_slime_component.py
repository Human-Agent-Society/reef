"""CPU contract tests for the Slime training component: one Slime rollout per job, on the component's own workers.

The actor and critic groups are fakes that record what they train and write
the checkpoint directories Slime's writers write, so no GPU, Ray worker or
Megatron import takes part. The component reads the module-level Ray import
of its batch processor, so the suite needs Ray installed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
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

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import DirectoryFiles
from reef.core.snapshot import RootSource
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData, trajectories
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError, ScenarioRoot
from reef.train.learning_rate import LearningRateScheduleState
from reef.train.local_jobs import CHECKPOINTS_FILE
from reef.train.objectives import TrainingSignal, next_steps
from reef.train.slime_backend import training_loop
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    START_STATE,
    SlimeStart,
    published_start,
    write_published_start,
)
from reef.train.slime_backend.jobs import DRIVER_ERROR_FILE, ROLLOUT_FILE, continued_rollout_id
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.opd.algorithm import OpdSettings
from reef.train.slime_backend.objectives.sft import SftAlgorithm
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.batches import TrainingBatchProcessor
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage, _allocated_bytes
from reef.train.slime_backend.training_loop import SlimeJobRunner
from tests.support.chat_templates import CharTemplate
from tests.support.job_data import job_data_ref
from tests.support.slime_component import (
    FakeTrainGroup,
    RecordingBatchProcessor,
    checkpoint_storage,
    finished,
    install_slime_parser_stubs,
)
from tests.support.slime_component_jobs import REWARD_OBJECTIVE, WARMUP, fresh_workspace, trajectory_runner
from tests.support.slime_stack import batch_for, parameters, worker_args

#: The chunked family's algorithm, by dotted reference.
CHUNKED_OBJECTIVE = "tests.slime_backend.test_slime_component:ChunkedObjective"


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


# -- One job, one rollout, one checkpoint


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(lora=st.booleans(), skip=st.lists(st.booleans(), min_size=1, max_size=5))
@example(lora=False, skip=[False, False])
@example(lora=True, skip=[True, True, False, True, False])
def test_only_training_advances_the_published_start_and_replays_never_retrain(lora, skip):
    with trajectory_runner(lora=lora) as stack:
        assert stack.component.facts.name == "slime"
        if not lora:
            assert stack.component.facts.artifact_format == ArtifactFormat("full")
        trained = 0
        for step, skipped in enumerate(skip):
            objective = SKIP_OBJECTIVE if skipped else "sft"
            data = batch_for(step)
            if skipped:
                data = JobData("plain" if step == 0 else f"count-{step}", data.samples)
            previous = stack.start
            status = stack.run(objective, step=step, batch=data)
            assert status.state == "finished", status.error
            job = TrainingJob(
                f"job-{step}", "slime", previous, job_data_ref(data), parameters(objective), scenario="s"
            )
            stack.component.submit(job)
            assert stack.component.status(job.job_id) == status
            if skipped:
                assert not status.checkpoints and stack.start == previous
                assert status.metrics == {"skipped": 1, "trained_steps": 0}
            else:
                (checkpoint,) = status.checkpoints
                start = stack.root / "reef-starts" / f"rollout_{trained}"
                assert status.metrics["rollout_id"] == trained
                assert (checkpoint.step, checkpoint.path, checkpoint.metrics["train/loss"]) == (2, str(start), 0.5)
                assert SlimeStart.read(start) == SlimeStart(trained, "sft", {"steps": trained + 1}, None)
                assert read_json(start / START_STATE)["rollout_id"] == trained
                artifact = start / "release" if lora else stack.root / "hf" / str(trained)
                assert checkpoint.artifact_path == str(artifact)
                assert published_start(artifact) == checkpoint.path
                assert stack.component.import_start(artifact) == checkpoint.path
                if lora:
                    assert {p.name for p in artifact.iterdir()} == {ADAPTER_DIR, PUBLISHED_START}
                    assert (artifact / ADAPTER_DIR / "adapter_config.json").is_file()
                    assert (artifact / ADAPTER_DIR / "adapter_model.safetensors").read_text() == f"adapter-{trained}"
                else:
                    assert (artifact / "model.safetensors").read_text() == f"weights-{trained}"
                assert stack.processor.calls[trained]["rollout_ids"] == [0, 1]
                trained += 1
            assert stack.group.train_calls == [(n, ["packed"]) for n in range(trained)]
            assert stack.group.saved == [(n, True) for n in range(trained)]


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
    prepare = training_loop.prepare_slime_job

    def track_sizes(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        sizes.extend(prepared.payload["external_step_sizes"])
        return replace(prepared, payload={**prepared.payload, "external_step_sizes": sizes})

    monkeypatch.setattr(training_loop, "prepare_slime_job", track_sizes)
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


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(stop=st.integers(2, 5), stage=st.sampled_from(["save", "workers", "hook"]))
@example(stop=2, stage="save")
@example(stop=2, stage="workers")
@example(stop=2, stage="hook")
def test_a_failed_step_reports_trained_progress_but_exposes_only_the_saved_prefix(stop, stage):
    with trajectory_runner() as stack:
        failure = {
            "save": RuntimeError("save failed"),
            "workers": RuntimeError("workers crashed"),
            "hook": JobFailedWithMetricsError("hook failed", {"custom_metric": 7}),
        }[stage]
        trained_steps = stop if stage == "save" else stop - 1
        train_and_save, save_state = stack.component.train_and_save, stack.group.save_training_state

        def fail_step(job, directory, rollout, payload):
            if rollout.step == stop:
                raise failure
            return train_and_save(job, directory, rollout, payload)

        def fail_save(rollout_id: int) -> None:
            if rollout_id == stop - 1:
                raise failure
            save_state(rollout_id)

        if stage != "save":
            stack.component.train_and_save = fail_step
        else:
            stack.group.save_training_state = fail_save
        job = TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0, rewards=(1.0,) * (stop + 1))),
            {**parameters("sft"), "save_interval": 1},
            scenario="s",
        )
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        with pytest.raises(type(failure), match=str(failure)) as caught:
            stack.component.run(job, directory)
        # The job reports a step's export before its Megatron save.
        reported = stop if stage == "save" else stop - 1
        assert [checkpoint.step for checkpoint in stack.component.saved(directory)] == list(range(1, reported + 1))
        assert [i for i, _ in stack.group.train_calls] == list(range(trained_steps))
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


@pytest.mark.property
@given(ranks=st.integers(2, 8), half=st.integers(1, 32), step_offset=st.integers(0, 16), prefix=st.integers(1, 4))
@example(ranks=2, half=2, step_offset=0, prefix=1)
@hypothesis_settings(max_examples=16, deadline=None)
def test_native_packing_reports_the_first_unaligned_step_after_any_valid_prefix(
    ranks: int, half: int, step_offset: int, prefix: int
) -> None:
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
    # The last two rows fit one bin until an extra token pushes the final step over its rank budget.
    sizes = [2 * ranks] * prefix + [ranks + 1]
    tokens = [[0] * budget for _ in range(sum(sizes) - 2)] + [[0] * half, [0] * (half + 1)]
    data = {"rollout_ids": list(range(sum(sizes))), "external_step_sizes": sizes, "tokens": tokens}
    with pytest.raises(ValueError, match=f"optimizer step {step_offset + prefix + 1} has {ranks + 1} rows"):
        processor.check_external_steps(data, 0, step_offset=step_offset)
    tokens[-1].pop()
    processor.check_external_steps(data, 0, step_offset=step_offset)


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(chunk=st.integers(1, 4), overflow=st.booleans())
@example(chunk=2, overflow=True)
@example(chunk=2, overflow=False)
def test_a_projected_overflow_in_any_save_chunk_rejects_the_whole_job(chunk, overflow):
    with trajectory_runner(loss_family=CHUNKED_OBJECTIVE, global_batch_size=3) as stack:
        pytest.importorskip("slime.utils.dp_schedule")
        stack.processor.args.max_tokens_per_gpu = 6
        stack.processor.args.balance_by_flops = False
        stack.processor.args.balance_data = False
        stack.processor.train_parallel_config.update(dp_size=2, cp_size=1, microbatch_group_size_per_vp_stage=1)
        rewards = [1.0] * (3 * max(chunk, 2))
        if overflow:
            rewards[3 * (chunk - 1) : 3 * chunk] = [2.0] * 3
        data = batch_for(0, rewards=tuple(rewards))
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
        if not overflow:
            assert status.state == "finished", status.error
            assert [checkpoint.step for checkpoint in status.checkpoints] == list(range(1, len(rewards) // 3 + 1))
        else:
            assert status.state == "failed"
            assert f"optimizer step {chunk} has 3 rows" in status.error
            assert not stack.group.train_calls
            assert not status.checkpoints


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    dp_size=st.sampled_from([1, 2, 4, 8]),
    full=st.integers(1, 3),
    tail=st.integers(1, 8),
    remainder=st.sampled_from(["partial", "drop"]),
)
@example(dp_size=8, full=1, tail=1, remainder="partial")
@example(dp_size=1, full=1, tail=1, remainder="partial")
@example(dp_size=8, full=1, tail=1, remainder="drop")
def test_partial_admission_is_atomic_across_full_steps_and_a_short_tail(dp_size, full, tail, remainder):
    # Keep valid dynamic steps rank-aligned so no optional native packer is required.
    if tail >= dp_size:
        tail -= tail % dp_size
    with trajectory_runner(global_batch_size=16) as stack:
        stack.processor.train_parallel_config["dp_size"] = dp_size
        data = batch_for(0, rewards=(1.0,) * (16 * full + tail))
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
        if remainder == "drop" or tail >= dp_size:
            step_sizes = [16] * full + ([tail] if remainder == "partial" else [])
            assert status.state == "finished", status.error
            assert [call["external_step_sizes"] for call in stack.processor.calls] == [[size] for size in step_sizes]
            assert [checkpoint.step for checkpoint in status.checkpoints] == list(range(1, len(step_sizes) + 1))
            assert [row for call in stack.processor.calls for row in call["producing_artifact_ids"]] == [
                f"artifact-{n}" for n in range(sum(step_sizes))
            ]
        else:
            assert status.state == "failed"
            assert f"optimizer step {full + 1} has {tail} rows" in status.error
            assert f"{dp_size} data-parallel ranks needs at least {dp_size} rows" in status.error
            assert not stack.group.train_calls
            assert not status.checkpoints


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(rows=st.integers(1, 7), interval=st.integers(1, 3), applied=st.booleans())
@example(rows=2, interval=1, applied=True)
def test_rollout_schedule_counts_confirmed_updates_including_the_short_last_chunk(rows, interval, applied):
    with trajectory_runner(rank_metrics=[{"_reef_optimizer_updates": int(applied)}]) as stack:
        stack.component.submit(
            TrainingJob(
                "job-0",
                "slime",
                stack.component.base_start,
                job_data_ref(batch_for(0, rewards=(1.0,) * rows)),
                {**parameters("sft", WARMUP), "save_interval": interval},
                scenario="s",
            )
        )
        status = finished(stack.component, "job-0")

        assert status.state == "finished", status.error
        stops = [*range(interval, rows, interval), rows]
        assert [item.step for item in status.checkpoints] == stops
        progress = [SlimeStart.read(Path(checkpoint.path)).schedule_state for checkpoint in status.checkpoints]
        assert progress == [LearningRateScheduleState(WARMUP, n * int(applied)) for n in range(1, len(stops) + 1)]


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(
    saved=st.booleans(),
    reward=st.floats(min_value=9e307, max_value=1.7e308),
    negative=st.booleans(),
    rows=st.integers(2, 6),
)
@example(saved=False, reward=1e308, negative=False, rows=2)
@example(saved=True, reward=1e308, negative=False, rows=2)
def test_interrupted_sft_save_preserves_a_finite_mean_even_when_the_sum_overflows(saved, reward, negative, rows):
    with fresh_workspace() as (tmp_path, stacks):
        if negative:
            reward = -reward
        jobs = tmp_path / "reef-jobs" / "job-0"
        write_json(
            jobs / "job.json",
            {
                "scenario": "s",
                "start": str(tmp_path / "reef-starts" / "base"),
                "data": submitted_data(batch_for(0, rewards=(reward,) * rows)),
                "parameters": parameters("sft"),
            },
        )
        write_json(jobs / ROLLOUT_FILE, {"rollout_id": 0, "step": rows})
        if saved:
            (tmp_path / "hf" / "0").mkdir(parents=True)
            (tmp_path / "megatron" / "iter_0000000").mkdir(parents=True)
        stack = stacks(tmp_path, start_rollout_id=int(saved))
        status = finished(stack.component, "job-0")
        assert status.state == "finished", status.error
        assert len(stack.group.train_calls) == int(not saved)
        assert read_json(stack.storage._record_path(0))["reward"] == pytest.approx(reward)


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(remaining=st.integers(1, 5))
@example(remaining=1)
def test_restart_only_trains_the_suffix_after_the_last_recorded_rollout(remaining):
    with fresh_workspace() as (tmp_path, stacks):
        jobs = tmp_path / "reef-jobs" / "job-0"
        job_parameters = {**parameters("sft"), "save_interval": 1}
        write_json(
            jobs / "job.json",
            {
                "scenario": "s",
                "start": str(tmp_path / "reef-starts" / "base"),
                "data": submitted_data(batch_for(0, rewards=(1.0,) * (remaining + 1))),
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

        assert [checkpoint.step for checkpoint in status.checkpoints] == list(range(1, remaining + 2))
        assert [rollout_id for rollout_id, _ in stack.group.train_calls] == list(range(1, remaining + 1))
        assert [c["producing_artifact_ids"] for c in stack.processor.calls] == [
            [f"artifact-{n}"] for n in range(1, remaining + 1)
        ]
        assert status.checkpoints[1].path == str(tmp_path / "reef-starts" / "rollout_1")
        assert SlimeStart.read(Path(status.checkpoints[-1].path)) == SlimeStart(remaining, "sft", {"steps": 1}, None)


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(packs=st.integers(1, 3), per_pack=st.integers(1, 4), steps=st.integers(1, 3))
@example(packs=1, per_pack=2, steps=1)
def test_packed_steps_count_packs_while_worker_rows_preserve_sample_identity(packs, per_pack, steps):
    with trajectory_runner(global_batch_size=packs) as stack:
        rows = packs * per_pack * steps
        scheduling = {"packing_length": per_pack * len(trajectories(batch_for(0))[0].training["tokens"])}
        job = TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0, rewards=(1.0,) * rows)),
            {**parameters("sft"), "scheduling": scheduling},
            scenario="s",
        )
        stack.component.submit(job)
        status = finished(stack.component, "job-0")

        assert status.state == "finished" and status.checkpoints[0].step == steps
        (call,) = stack.processor.calls
        assert call["external_step_sizes"] == [packs * per_pack] * steps
        assert sorted(call["producing_artifact_ids"]) == sorted(f"artifact-{i}" for i in range(rows))


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(count=st.integers(1, 4))
@example(count=1)
def test_worker_start_is_checked_at_submission_and_again_when_queued_work_runs(count):
    with trajectory_runner() as stack:
        tmp_path = stack.root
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
        job = TrainingJob(
            "elsewhere", "slime", str(other), job_data_ref(batch_for(0)), parameters("sft"), scenario="s"
        )
        with pytest.raises(
            ValueError, match="hold the startup weights; they cannot train a job that starts from rollout 5"
        ):
            stack.component.submit(job)
        late = TrainingJob(
            "late", "slime", stack.component.base_start, job_data_ref(batch_for(1)), parameters("sft"), scenario="s"
        )
        for step in range(count):
            assert stack.run("sft", step=step).state == "finished"
        with pytest.raises(
            ValueError, match=f"hold rollout {count - 1}; they cannot train a job that starts from the startup"
        ):
            stack.component.run(late, tmp_path / "late")
        # After a job, the workers hold its rollout: a job from any other start is refused.
        job = TrainingJob("other", "slime", str(other), job_data_ref(batch_for(1)), parameters("sft"), scenario="s")
        with pytest.raises(ValueError, match=f"hold rollout {count - 1}"):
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
        with pytest.raises(
            ValueError, match=f"hold rollout {count - 1}; they cannot train a job that starts from the startup"
        ):
            stack.component.submit(job)
        with pytest.raises(KeyError):
            stack.component.status("other")
        assert [n for n, _ in stack.group.train_calls] == list(range(count))


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(count=st.integers(1, 3), lora=st.booleans())
@example(count=1, lora=False)
def test_snapshot_import_rejects_a_foreign_save_root_even_at_the_same_rollout(count, lora):
    with trajectory_runner(lora=lora) as stack:
        tmp_path = stack.root
        for step in range(count):
            status = stack.run("sft", step=step)
            assert status.state == "finished", status.error
        (checkpoint,) = status.checkpoints
        artifact = Path(checkpoint.artifact_path)

        # The snapshot notes the start it came from, which the next job continues.
        stack.component.facts.check_import_start(artifact)
        assert stack.component.import_start(artifact) == checkpoint.path
        # A snapshot of another save root names a start that this save root does not hold.
        elsewhere = tmp_path / "elsewhere" / "reef-starts" / f"rollout_{count - 1}"
        SlimeStart(count - 1, None, {}, None).write(elsewhere)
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
        with pytest.raises(KeyError):
            stack.component.status(job.job_id)
        assert len(stack.group.saved) == count
        (artifact / PUBLISHED_START).unlink()
        with pytest.raises(ValueError, match="is not a snapshot that a Slime component published"):
            stack.component.import_start(artifact)


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(initial=st.integers(0, 500), gap=st.integers(1, 20))
@example(initial=4, gap=5)
def test_continuation_prefers_a_completed_native_save_then_a_receipt_then_the_initial_start(initial, gap):
    with TemporaryDirectory() as directory_name:
        tmp_path = Path(directory_name)
        recorded = initial + gap
        megatron = tmp_path / "megatron"
        megatron.mkdir()
        start = tmp_path / "reef-starts" / f"rollout_{initial}"
        SlimeStart(initial, None, {}, None).write(start)
        job = TrainingJob("job", "slime", str(start), job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
        directory = tmp_path / "reef-jobs" / "job"
        # A job that has not run yet continues its start, also before its directory exists.
        assert continued_rollout_id(job, directory, megatron) == initial
        # A job that saved a rollout continues it after a restart.
        saved = tmp_path / "reef-starts" / f"rollout_{recorded}"
        SlimeStart(recorded, None, {}, None).write(saved)
        entry = {"step": 1, "path": str(saved), "artifact_path": str(saved), "metrics": {}}
        write_json(directory / CHECKPOINTS_FILE, {"checkpoints": [entry]})
        assert continued_rollout_id(job, directory, megatron) == recorded
        # Megatron saved another rollout before the restart, but the job had not recorded it.
        write_json(directory / ROLLOUT_FILE, {"rollout_id": recorded + 1, "step": 2})
        (megatron / "latest_checkpointed_iteration.txt").write_text(str(recorded + 1))
        assert continued_rollout_id(job, directory, megatron) == recorded + 1
        # A rollout that Megatron did not finish saving is not continued.
        (megatron / "latest_checkpointed_iteration.txt").write_text(str(recorded))
        assert continued_rollout_id(job, directory, megatron) == recorded


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(loaded=st.integers(0, 500), ahead=st.one_of(st.none(), st.integers(0, 20)))
@example(loaded=2, ahead=None)
@example(loaded=2, ahead=4)
def test_restarted_workers_only_accept_the_loaded_start_and_save_beyond_the_latest(loaded, ahead):
    with fresh_workspace() as (tmp_path, stacks):
        next_id = loaded + 1
        if ahead is not None:
            (tmp_path / "megatron").mkdir()
            (tmp_path / "megatron" / "latest_checkpointed_iteration.txt").write_text(str(loaded + ahead))
            next_id += ahead
        stack = stacks(tmp_path, start_rollout_id=loaded + 1)
        assert (stack.component.loaded_rollout_id, stack.component.next_rollout_id) == (loaded, next_id)
        other = tmp_path / "reef-starts" / f"rollout_{loaded + 3}"
        SlimeStart(loaded + 3, None, {}, None).write(other)
        for start in (str(other), stack.component.base_start):
            job = TrainingJob("other", "slime", start, job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
            with pytest.raises(ValueError, match=f"hold rollout {loaded}"):
                stack.component.submit(job)

        assert stack.start == str(tmp_path / "reef-starts" / f"rollout_{loaded}")
        SlimeStart(loaded, None, {}, None).write(Path(stack.start))
        status = stack.run("sft", step=loaded + 1)

        assert status.state == "finished" and status.metrics["rollout_id"] == next_id
        assert status.checkpoints[0].path == str(tmp_path / "reef-starts" / f"rollout_{next_id}")
        assert stack.component.loaded_rollout_id == next_id


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(start=st.integers(0, 100), no_load=st.booleans(), count=st.integers(2, 4))
@example(start=3, no_load=True, count=2)
@example(start=3, no_load=False, count=2)
@example(start=0, no_load=True, count=2)
def test_an_optimizer_restart_is_only_reported_once_and_only_for_a_checkpoint(start, no_load, count):
    with trajectory_runner(start_rollout_id=start, no_load_optim=no_load) as stack:
        if start:
            SlimeStart(start - 1, None, {}, None).write(Path(stack.start))
        for step in range(count):
            status = stack.run("sft", step=step)
            assert status.state == "finished", status.error
            assert status.metrics["rollout_id"] == start + step
            if step == 0 and start and no_load:
                assert status.metrics["optimizer_restarted"] == 1
            else:
                assert "optimizer_restarted" not in status.metrics


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(start=st.integers(1, 100), override=st.sampled_from(["no_load_optim", "finetune"]), enabled=st.booleans())
@example(start=3, override="no_load_optim", enabled=True)
@example(start=3, override="finetune", enabled=True)
def test_actor_overrides_report_only_actual_optimizer_restarts(start, override, enabled):
    with fresh_workspace() as (tmp_path, stacks):
        install_slime_parser_stubs()
        pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
        role_config = tmp_path / "megatron.yaml"
        # Slime reads the file as YAML, which JSON is.
        role_config.write_text(
            json.dumps({"megatron": [{"name": "actor", "role": "actor", "overrides": {override: enabled}}]})
        )
        # The job's own arguments load the optimizer state of the checkpoint.
        stack = stacks(tmp_path, start_rollout_id=start, no_load_optim=False, megatron_config_path=str(role_config))
        SlimeStart(start - 1, None, {}, None).write(Path(stack.start))

        status = stack.run("sft", step=0)

        assert status.state == "finished" and status.metrics.get("optimizer_restarted") == (1 if enabled else None)
        assert "optimizer_restarted" not in stack.run("sft", step=1).metrics


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(failures=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=5))
@example(failures=[(False, False), (True, False), (False, True), (True, True)])
def test_unhealthy_workers_block_rebinding_and_recovery_always_replaces_the_algorithm(failures):
    with trajectory_runner(critic=True, loss_family="sao") as stack:
        stack.group.check_health = stack.critic.check_health = lambda: None
        bound = stack.component.algorithm

        stack.component.prepare_next_job()

        assert type(stack.component.algorithm) is type(bound) and stack.component.algorithm is not bound

        def lost_worker() -> None:
            raise error

        for critic, timed_out in failures:
            error = TimeoutError("a worker did not answer") if timed_out else RuntimeError("a worker died")
            group = stack.critic if critic else stack.group
            bound = stack.component.algorithm
            group.check_health = lost_worker
            with pytest.raises(type(error), match=str(error)):
                stack.component.prepare_next_job()
            group.check_health = lambda: None
            assert stack.component.algorithm is bound
            stack.component.prepare_next_job()
            assert type(stack.component.algorithm) is type(bound) and stack.component.algorithm is not bound


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(previous=st.integers(0, 5), failure=st.sampled_from([None, "bind", "close"]))
@example(previous=0, failure=None)
@example(previous=0, failure="bind")
@example(previous=0, failure="close")
def test_each_algorithm_client_closes_exactly_once_even_when_rebinding_fails(previous, failure):
    with fresh_workspace() as (tmp_path, stacks), pytest.MonkeyPatch.context() as monkeypatch:
        bound: list[SftAlgorithm] = []

        class ClientFamily(SftAlgorithm):
            """Each bound object owns a client, as with a teacher engine."""

            closes = 0

            def bind(self, config=None, *, critic_steps_per_actor=None, critic_only_steps=0):
                if failure == "bind" and len(bound) == previous + 1:
                    raise RuntimeError("failed bind")
                bound.append(ClientFamily())
                return bound[-1]

            def close(self):
                self.closes += 1
                if failure == "close" and len(bound) > previous and self is bound[previous]:
                    raise RuntimeError("failed close")

        monkeypatch.setattr(training_loop, "resolve_loss_family", lambda name: ClientFamily())
        stack = stacks(tmp_path)
        stack.group.check_health = lambda: None
        for index in range(previous):
            stack.component.prepare_next_job()
            assert [algorithm.closes for algorithm in bound] == [1] * (index + 1) + [0]
        if failure is None:
            stack.component.prepare_next_job()
            assert [algorithm.closes for algorithm in bound] == [1] * (previous + 1) + [0]
            assert stack.component.algorithm is bound[-1]
        else:
            with pytest.raises(RuntimeError, match=f"failed {failure}"):
                stack.component.prepare_next_job()

        # The driver closes the runner after its last job, and after an error above. It then has no other error.
        stack.component.close()
        stack.component.close()
        assert [algorithm.closes for algorithm in bound] == [1] * (previous + (1 if failure == "bind" else 2))


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(count=st.integers(0, 8))
@example(count=2)
def test_a_shared_algorithm_survives_every_rebind_until_final_close(count):
    with fresh_workspace() as (tmp_path, stacks), pytest.MonkeyPatch.context() as monkeypatch:
        closed: list[SlimeAlgorithm] = []

        class SharedFamily(SftAlgorithm):
            def close(self):
                closed.append(self)

        shared = SharedFamily()
        monkeypatch.setattr(training_loop, "resolve_loss_family", lambda name: shared)
        stack = stacks(tmp_path)
        stack.group.check_health = lambda: None
        for _ in range(count):
            stack.component.prepare_next_job()
            assert stack.component.algorithm is shared and not closed
        stack.component.close()
        stack.component.close()
        assert closed == [shared]


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(count=st.integers(1, 4))
@example(count=2)
def test_only_the_most_recent_teacher_client_remains_live(count):
    with fresh_workspace() as (tmp_path, stacks):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": 8}))
        stack = stacks(tmp_path, loss_family="opd")
        stack.group.check_health = lambda: None
        stack.component.loss_family_config = OpdSettings(
            teacher_url="http://teacher:30001", teacher_model_path=str(tmp_path)
        )
        clients = []
        for index in range(count):
            stack.component.prepare_next_job()
            clients.append(stack.component.algorithm.teacher.client)
            assert [client.is_closed for client in clients] == [True] * index + [False]
        stack.component.close()
        assert all(client.is_closed for client in clients)


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(name=st.text("abcdef123", min_size=1, max_size=8))
@example(name="model")
def test_only_a_base_root_for_the_configured_model_can_start_training(name):
    with fresh_workspace() as (tmp_path, stacks):
        model = tmp_path / name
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
        changed = ScenarioRoot(Artifact.local(model), RootSource("default", inputs={"model": "/models/other"}))
        with pytest.raises(
            ValueError, match=rf"train the model '.*{name}' only, but .* came from the model '/models/other'"
        ):
            stack.component.root_start(changed)
        item = ScenarioRoot(
            Artifact.local(model), RootSource("item", item="upload-1", uri="file:///upload/", version="")
        )
        with pytest.raises(ValueError, match="came from the item 'upload-1'"):
            stack.component.root_start(item)
        assert not stack.group.train_calls
        stack.component.submit(
            TrainingJob(
                "job-0",
                "slime",
                stack.component.root_start(root),
                job_data_ref(batch_for(0)),
                parameters("sft"),
                scenario="s",
            )
        )
        assert finished(stack.component, "job-0").state == "finished"


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    options=st.one_of(
        st.integers(max_value=0).map(lambda n: {**parameters("sft"), "save_interval": n}),
        st.integers(2, 100).map(lambda n: {**parameters(REWARD_OBJECTIVE), "scheduling": {"epochs": n}}),
        st.text("abcxyz", min_size=1, max_size=8).map(lambda key: {**parameters("sft"), key: 1}),
        st.integers().map(lambda n: {**parameters("sft"), "scheduling": n}),
        st.just({**parameters("sft"), "harbor": {}}),
    ),
    tasks=st.booleans(),
)
@example(options={**parameters("sft"), "learning_rate": 1e-5}, tasks=False)
@example(options={"scheduling": {}}, tasks=False)
@example(options={"method": "sft"}, tasks=False)
@example(options={**parameters("sft"), "scheduling": None}, tasks=False)
@example(options={**parameters(REWARD_OBJECTIVE), "scheduling": {"epochs": 2}}, tasks=False)
@example(options={**parameters("sft"), "save_interval": 0}, tasks=False)
@example(options={**parameters("sft"), "save_interval": True}, tasks=False)
@example(options={**parameters("sft"), "harbor": {}}, tasks=True)
@example(options={**parameters("sft"), "harbor": {}}, tasks=False)
@example(options={**parameters("sft"), "rollout": {"rollouts_per_task": 2}}, tasks=False)
def test_rejected_jobs_leave_the_same_id_and_start_reusable(options, tasks):
    with trajectory_runner() as stack:
        data = batch_for(0)
        if tasks and "harbor" in options:
            task = stack.root / "task"
            task.mkdir()
            data = JobData("tasks", (TaskSample(task),))
            message = "no rollout engines"
        elif "harbor" in options:
            message = "only to a job of tasks"
        elif "save_interval" in options:
            message = "save_interval must be a positive int"
        elif "scheduling" in options:
            if "objective" not in options:
                message = "needs the objective parameter"
            elif isinstance(options["scheduling"], dict):
                message = f"does not support {options['scheduling']['epochs']} epochs"
            else:
                message = "scheduling parameter must be an object"
        else:
            unexpected = sorted(options.keys() - {"objective"})
            message = re.escape(f"accept no parameters {unexpected}")
        with pytest.raises(ValueError, match=message):
            stack.component.submit(
                TrainingJob("job-0", "slime", stack.start, job_data_ref(data), options, scenario="s")
            )
        with pytest.raises(KeyError):
            stack.component.status("job-0")
        assert not stack.group.train_calls and not stack.group.saved
        status = stack.run("sft", step=0)
        assert status.state == "finished", status.error
        assert stack.group.saved == [(0, True)]


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(rank=st.integers(1, 64), attention_rank=st.integers(1, 64))
@example(rank=8, attention_rank=4)
def test_adapter_layout_preserves_each_declared_rank_and_expands_qkv_only_when_targeted(rank, attention_rank):
    with fresh_workspace() as (tmp_path, stacks):
        assert stacks(tmp_path / "full").component.facts.artifact_format == ArtifactFormat("full")
        lora = stacks(
            tmp_path / "lora",
            lora=True,
            megatron_lora_rank=rank,
            megatron_lora_alpha=rank,
            megatron_lora_target_modules=None,
        )
        assert lora.component.facts.artifact_format == ArtifactFormat(
            "adapter", rank, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        )
        attention = stacks(
            tmp_path / "attention",
            lora=True,
            megatron_lora_rank=attention_rank,
            megatron_lora_alpha=attention_rank,
            megatron_lora_target_modules=["linear_qkv"],
        )
        assert attention.component.facts.artifact_format == ArtifactFormat(
            "adapter", attention_rank, ("q_proj", "k_proj", "v_proj")
        )


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(prefix=st.integers(0, 3))
@example(prefix=0)
def test_unsafe_publication_preserves_the_last_successful_start_and_cannot_write_through_a_link(prefix):
    with fresh_workspace() as (tmp_path, stacks), pytest.MonkeyPatch.context() as monkeypatch:
        stack = stacks(tmp_path)
        for step in range(prefix):
            assert stack.run("sft", step=step).state == "finished"
        previous = stack.start
        target = tmp_path / "checkpoint-target"
        target.mkdir()

        def export_version(rollout_id):
            Path(stack.args.save_hf.format(rollout_id=rollout_id)).parent.mkdir(parents=True, exist_ok=True)
            Path(stack.args.save_hf.format(rollout_id=rollout_id)).symlink_to(target, target_is_directory=True)

        monkeypatch.setattr(stack.group, "export_version", export_version)

        status = stack.run("sft", step=prefix)

        assert status.state == "failed" and "missing or unsafe" in status.error
        assert status.checkpoints == () and stack.start == previous
        assert not list(target.iterdir())


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(prefix=st.integers(0, 4), failing=st.sampled_from([None, "save", "record"]))
@example(prefix=0, failing=None)
@example(prefix=0, failing="save")
@example(prefix=0, failing="record")
def test_opsd_never_trains_past_a_failed_save_or_receipt(prefix, failing):
    with fresh_workspace() as (tmp_path, stacks), pytest.MonkeyPatch.context() as monkeypatch:
        stack = stacks(tmp_path, loss_family="opsd")
        calls = {
            "train": (stack.group, "async_train"),
            "record": (stack.component, "save_checkpoint"),
            "save": (stack.group, "save_training_state"),
        }
        made: list[str] = []

        def watched(name, call):
            def run_call(*arguments, **options):
                made.append(name)
                if name == failing and made.count(name) == prefix + 1:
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
                job_data_ref(batch_for(0, rewards=(1.0,) * (prefix + 3))),
                {**parameters("opsd"), "save_interval": 1},
                scenario="s",
            )
        )
        status = finished(stack.component, "job-0")

        cycle = ["train", "record", "save"]
        step_sizes = [call["external_step_sizes"] for call in stack.processor.calls]
        if failing is None:
            assert status.state == "finished", status.error
            assert made == cycle * (prefix + 3)
            assert step_sizes == [[1]] * (prefix + 3)
            assert [checkpoint.step for checkpoint in status.checkpoints] == list(range(1, prefix + 4))
        else:
            assert status.state == "failed" and f"{failing} failed" in status.error
            assert made == cycle * prefix + cycle[: 2 if failing == "record" else 3]
            assert step_sizes == [[1]] * (prefix + 1)
            # A failed Megatron save leaves the checkpoint that the job reported before it.
            reported = prefix + (failing == "save")
            assert [c.step for c in status.checkpoints] == list(range(1, reported + 1))


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(rows=st.integers(2, 8), interval=st.one_of(st.none(), st.integers(2, 20)))
@example(rows=3, interval=None)
@example(rows=3, interval=2)
def test_opsd_rejects_multistep_worker_calls_before_training_or_saving(rows, interval):
    with trajectory_runner(loss_family="opsd") as stack:
        stack.component.submit(
            TrainingJob(
                "multistep",
                "slime",
                stack.component.base_start,
                job_data_ref(batch_for(0, rewards=(1.0,) * rows)),
                {**parameters("opsd"), "save_interval": interval},
                scenario="s",
            )
        )
        status = finished(stack.component, "multistep")
        assert status.state == "failed" and "save_interval=1" in status.error
        assert not stack.processor.calls and not status.checkpoints
        assert not stack.group.train_calls and not stack.group.saved


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(interval=st.integers(1, 50))
@example(interval=2)
def test_no_save_interval_allows_opsd_to_delegate_checkpointing_to_slimes_loop(interval):
    with fresh_workspace() as (tmp_path, stacks):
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
                {**parameters("opsd"), **own_loop, "save_interval": interval},
                scenario="s",
            )
            with pytest.raises(ValueError, match="needs the 'slime' loss family"):
                stack.component.check_job(job)
        assert not stack.group.train_calls and not stack.group.saved


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    rows=st.integers(1, 7),
    updates=st.integers(0, 1),
    progress=st.sampled_from(
        [
            "before_save",
            "after_save",
            "after_start",
            "legacy_start",
            "conflicting_schedule",
            "recorded",
            "foreign_owner",
            "wrong_rollout",
            "unsafe_start",
        ]
    ),
)
@example(rows=2, updates=1, progress="before_save")
@example(rows=2, updates=1, progress="after_save")
@example(rows=2, updates=1, progress="after_start")
@example(rows=2, updates=1, progress="legacy_start")
@example(rows=2, updates=1, progress="conflicting_schedule")
@example(rows=2, updates=1, progress="recorded")
@example(rows=2, updates=1, progress="foreign_owner")
@example(rows=2, updates=1, progress="wrong_rollout")
@example(rows=2, updates=1, progress="unsafe_start")
def test_restart_recovers_only_owned_rollouts_and_distinguishes_planned_from_confirmed_updates(
    rows, updates, progress
):
    with fresh_workspace() as (tmp_path, stacks):
        jobs = tmp_path / "reef-jobs" / "job-0"
        data = batch_for(0, rewards=(1.0,) * rows)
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
        write_json(jobs / ROLLOUT_FILE, {"rollout_id": 0, "step": rows})
        start_rollout_id = 0
        if progress != "before_save":
            # Megatron saved the rollout, which the restarted workers loaded again.
            (tmp_path / "hf" / "0").mkdir(parents=True)
            (tmp_path / "megatron" / "iter_0000000").mkdir(parents=True)
            start_rollout_id = 1
        saved_start = tmp_path / "reef-starts" / "rollout_0"
        storage = checkpoint_storage(tmp_path)
        if progress not in ("before_save", "after_save"):
            schedule = LearningRateScheduleState(WARMUP, updates)
            storage.complete(
                "another-job" if progress == "foreign_owner" else "job-0",
                0,
                reward=1.0,
                schedule_state=None if progress == "conflicting_schedule" else schedule.to_dict(),
            )
            if progress == "legacy_start":
                # Older catalogs left progress entirely to the saved start.
                record = read_json(storage._record_path(0))
                record.pop("scheduler_samples")
                record.pop("schedule_state")
                write_json(storage._record_path(0), record)
            target = tmp_path / "unrelated" if progress == "unsafe_start" else saved_start
            rollout_id = 1 if progress == "wrong_rollout" else 0
            SlimeStart(rollout_id, "sft", {"steps": 1}, schedule).write(target)
            if progress == "unsafe_start":
                saved_start.parent.mkdir()
                saved_start.symlink_to(target, target_is_directory=True)
        if progress == "recorded":
            write_json(
                jobs / "checkpoints.json",
                {
                    "checkpoints": [
                        {
                            "step": rows,
                            "path": str(saved_start),
                            "artifact_path": str(tmp_path / "hf" / "0"),
                            "metrics": {},
                            "changed_kinds": [],
                        }
                    ]
                },
            )

        stack = stacks(
            tmp_path,
            storage=storage,
            start_rollout_id=start_rollout_id,
            rank_metrics=[{"_reef_optimizer_updates": updates}],
        )
        status = finished(stack.component, "job-0")

        errors = {
            "foreign_owner": "wrong owner",
            "wrong_rollout": "wrong rollout",
            "unsafe_start": "unsafe",
            "conflicting_schedule": "recipe schedule",
        }
        if progress in errors:
            assert status.state == "failed" and errors[progress] in status.error
            assert status.checkpoints == ()
            assert stack.group.train_calls == []
            # The workers hold the trained rollout, also when its start record is wrong, unless another job owns it.
            trained_steps = 0 if progress == "foreign_owner" else rows
            assert read_json(jobs / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": trained_steps}}
            return
        assert status.state == "finished"
        (checkpoint,) = status.checkpoints
        if progress == "before_save":
            # Nothing was saved: the job trains its rollout again.
            assert stack.group.train_calls == [(0, ["packed"])]
            assert stack.worker_switch(0)["learning_rate_schedule_state"]["completed_steps"] == 0
            assert checkpoint.path == str(tmp_path / "reef-starts" / "rollout_0")
        elif progress in ("after_save", "after_start", "legacy_start"):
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
        assert checkpoint.step == rows
        expected_steps = rows if progress == "after_save" else updates
        assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(
            WARMUP, expected_steps
        )


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(reply=st.text("abc", min_size=1, max_size=8), count=st.integers(1, 4), limit=st.integers(1, 3))
@example(reply="ab", count=1, limit=1)
def test_sft_rejects_the_whole_batch_when_every_render_exceeds_its_budget(reply, count, limit):
    with trajectory_runner() as stack:
        stack.component.template = CharTemplate()
        steps = [
            {"step_id": 1, "source": "user", "message": "q"},
            {"step_id": 2, "source": "agent", "message": reply},
        ]
        sample = TrajectorySample(
            {
                "schema_version": "ATIF-v1.7",
                "agent": {"name": "a"},
                "steps": steps,
                "extra": {"reef": {"max_tokens": limit}},
            }
        )
        status = stack.run("sft", step=0, batch=JobData("too-long", (sample,) * count))
        assert status.state == "failed"
        reason = f"the rendered trajectory is longer than its max_tokens, {limit} ({count})"
        assert f"none of the {count} trajectories can train: {reason}" in status.error
        assert not status.checkpoints and not stack.group.train_calls and not stack.processor.calls


# -- Checkpoint storage


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(rewards=st.lists(st.integers(-50, 50).map(float), min_size=1, max_size=6))
@example(rewards=[1.0, 0.0])
def test_a_full_checkpoint_store_protects_the_last_rollout_and_its_mean_reward(rewards):
    with fresh_workspace() as (tmp_path, stacks):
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

        first = stack.run("sft", step=0, batch=batch_for(0, rewards=tuple(rewards)))

        assert first.state == "finished"
        stored = json.loads(storage._record_path(0).read_text())
        assert "publication" not in stored and "publication_result" not in stored
        assert (stored["rollout_id"], stored["job_id"], stored["reward"]) == (
            0,
            "job-0",
            pytest.approx(sum(rewards) / len(rewards)),
        )
        # The next job's start is protected, so the cap leaves no room for another pair.
        blocked = stack.run("sft", step=1)
        assert blocked.state == "failed" and "checkpoint storage is full" in blocked.error
        assert len(stack.group.train_calls) == len(stack.group.saved) == 1
        assert read_json(storage._record_path(0)) == stored
        assert all(path.exists() for path in storage.pair_paths(0))


# -- Closing


@pytest.mark.property
def test_a_critic_requires_matching_storage_and_each_worker_releases_once(tmp_path):
    for has_critic, has_root in product([False, True], repeat=2):
        root = tmp_path / f"{has_critic}-{has_root}"
        actor = FakeTrainGroup(str(root / "hf" / "{rollout_id}"))
        critic = FakeTrainGroup(None) if has_critic else None
        storage = checkpoint_storage(root, critic_root=root / "megatron-critic" if has_root else None)

        def create(root=root, actor=actor, critic=critic, storage=storage):
            return SlimeJobRunner(
                worker_args(root),
                actor,
                critic,
                batch_processor=RecordingBatchProcessor(),
                storage=storage,
                lora=False,
                loss_family="sft",
            )

        if has_critic != has_root:
            with pytest.raises(ValueError, match="critic root: give both or neither"):
                create()
            continue
        runner = create()
        runner.close()
        runner.close()
        assert actor.events == ["release"]
        if critic:
            assert critic.events == ["release"]
