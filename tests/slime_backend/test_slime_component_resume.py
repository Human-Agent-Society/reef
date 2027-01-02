"""The checkpoint, optimizer and schedule that Slime workers start from."""

from __future__ import annotations

import logging
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import write_json
from reef.train.learning_rate import LearningRateScheduleState
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.jobs import ROLLOUT_FILE
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters import startup
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import checkpoint_record_path
from reef.train.slime_backend.runner import start_slime_runner
from tests.support.job_data import job_data_ref
from tests.support.slime_component import FakeTrainGroup, checkpoint_storage, finished
from tests.support.slime_component_jobs import (
    REWARD_OBJECTIVE,
    WARMUP,
    first_job,
    fresh_workspace,
    settings,
    start_args,
    trajectory_runner,
    worker_launch,
)
from tests.support.slime_stack import Stack, batch_for, parameters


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
                rollout_function_path=None,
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


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(first=st.integers(0, 30), gap=st.integers(1, 10), step=st.integers(1, 10))
@example(first=3, gap=3, step=3)
def test_only_retained_rollouts_can_restart_and_the_next_save_is_beyond_all_survivors(first, gap, step):
    with worker_launch() as (tmp_path, build_calls, _):
        middle, newest = first + gap, first + gap + step
        storage = checkpoint_storage(tmp_path)
        actor = FakeTrainGroup(storage.hf_template, megatron_root=storage.megatron_root)
        # Keep one previously saved pair in addition to the space reserved for the next save.
        reservation = storage.validate_capacity()["reservation_bytes"]
        storage.config = replace(storage.config, max_storage_bytes=reservation + 2)
        for rollout_id in (first, middle, newest):
            with storage.admit(rollout_id=rollout_id) as plan:
                assert not plan["blocked"], plan["reasons"]
                actor.save_model(rollout_id)
                storage.complete(f"job-{rollout_id}", rollout_id, reward=None)
        assert not any(path.exists() for path in storage.pair_paths(first))
        with pytest.raises(ValueError, match="checkpoint retention deleted it"):
            start_slime_runner(settings(), *first_job(tmp_path, first))
        assert "start" not in build_calls["events"]

        # The surviving older checkpoint is still a legal start and cannot overwrite the latest.
        runner = start_slime_runner(settings(), *first_job(tmp_path, middle))
        try:
            assert runner.loaded_rollout_id == middle
            assert runner.next_rollout_id == newest + 1
            assert all(path.exists() for path in storage.pair_paths(newest))
        finally:
            runner.close()


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(count=st.integers(1, 4))
@example(count=1)
def test_startup_weights_are_excluded_after_any_saved_rollout_but_explicit_loads_still_work(count):
    with fresh_workspace() as (tmp_path, stacks):
        first = start_args(tmp_path, load="/models/test")
        startup.load_start_checkpoint(first, None, None)
        assert first == start_args(tmp_path, load="/models/test")
        with pytest.raises(ValueError, match="the startup weights hold no optimizer state"):
            startup.check_start_checkpoint(start_args(tmp_path), None, True)
        stack = stacks(tmp_path)
        for step in range(count):
            status = stack.run("sft", step=step)
        assert status.state == "finished", status.error
        with pytest.raises(ValueError, match="only before the first saved rollout"):
            startup.load_start_checkpoint(first, None, None)
        assert first == start_args(tmp_path, load="/models/test")
        (checkpoint,) = status.checkpoints
        rollout = SlimeStart.read(Path(checkpoint.path)).rollout_id
        startup.load_start_checkpoint(first, rollout, True)
        assert (first.ckpt_step, first.start_rollout_id, first.no_load_optim) == (count - 1, count, False)


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(saves=st.lists(st.booleans(), min_size=1, max_size=5))
@example(saves=[False, True])
@example(saves=[True, False, True, False])
def test_optimizer_loading_tracks_each_checkpoint_across_changes_in_save_policy(saves):
    with worker_launch() as (tmp_path, _, _):
        actor = FakeTrainGroup(str(tmp_path / "hf" / "{rollout_id}"), megatron_root=tmp_path / "megatron")
        for rollout_id, saves_optimizer in enumerate(saves):
            storage = checkpoint_storage(tmp_path, saves_optimizer=saves_optimizer)
            with storage.admit(rollout_id=rollout_id):
                actor.save_model(rollout_id)
                storage.complete(f"job-{rollout_id}", rollout_id, reward=None)
            runner = start_slime_runner(settings(), *first_job(tmp_path, rollout_id))
            runner.close()
            assert runner.loaded_rollout_id == rollout_id
            assert runner.args.no_load_optim is not saves_optimizer


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    rollouts=st.lists(st.integers(0, 100), min_size=2, max_size=5, unique=True).map(sorted), index=st.integers(0, 4)
)
@example(rollouts=[0, 2], index=0)
@example(rollouts=[0, 2], index=1)
def test_a_driver_loads_the_selected_checkpoint_without_reusing_later_rollout_ids(rollouts, index):
    with worker_launch() as (tmp_path, build_calls, _):
        rollout_id = rollouts[index % len(rollouts)]
        vars(build_calls["args"]).update(start_rollout_id=0, finetune=True, no_load_rng=True, ckpt_step=None)
        actor = FakeTrainGroup(str(tmp_path / "hf" / "{rollout_id}"), megatron_root=tmp_path / "megatron")
        storage = checkpoint_storage(tmp_path)
        for saved in rollouts:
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
        assert runner.next_rollout_id == rollouts[-1] + 1


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(rows=st.integers(1, 7), updates=st.integers(0, 7))
@example(rows=2, updates=0)
@example(rows=2, updates=1)
@example(rows=2, updates=2)
def test_recovery_prefers_confirmed_updates_to_input_steps_after_a_native_save(rows, updates):
    with fresh_workspace() as (tmp_path, stacks), pytest.MonkeyPatch.context() as monkeypatch:
        updates = min(rows, updates)
        stack = stacks(tmp_path, rank_metrics=[{"_reef_optimizer_updates": updates}])
        job = TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0, rewards=(1.0,) * rows)),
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
        assert checkpoint.step == rows and not restarted.group.saved
        assert SlimeStart.read(Path(checkpoint.path)).schedule_state == LearningRateScheduleState(WARMUP, updates)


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


@pytest.mark.property
@hypothesis_settings(max_examples=18, deadline=None)
@given(
    rows=st.integers(1, 14),
    batch=st.integers(1, 4),
    offset=st.integers(0, 6),
    native=st.integers(0, 50),
    interval=st.integers(1, 6),
)
@example(rows=2, batch=1, offset=0, native=0, interval=1)
@example(rows=7, batch=3, offset=1, native=0, interval=1)
@example(rows=2, batch=1, offset=2, native=0, interval=1)
@example(rows=2, batch=1, offset=3, native=0, interval=1)
@example(rows=5, batch=1, offset=1, native=7, interval=3)
@example(rows=13, batch=3, offset=1, native=4, interval=3)
def test_offsets_preserve_original_batch_and_save_boundaries_independently_of_native_ids(
    rows, batch, offset, native, interval
):
    artifacts = [f"artifact-{i}" for i in range(rows)]
    batches = [artifacts[i : i + batch] for i in range(0, rows, batch)]
    with trajectory_runner(global_batch_size=batch, start_rollout_id=native) as stack:
        if native:
            SlimeStart(native - 1, None, {}, None).write(Path(stack.start))
        job = trajectory_job(stack, rows, offset, interval)
        directory = stack.component.job_directory(job.job_id)
        directory.mkdir(parents=True)
        if offset > len(batches):
            with pytest.raises(ValueError, match=f"resume_step {offset} exceeds the plan of {len(batches)} batches"):
                stack.component.run(job, directory)
            assert not stack.group.train_calls and not stack.group.saved and not stack.processor.calls
            return
        metrics = stack.component.run(job, directory)
        assert metrics["trained_steps"] == len(batches)
        # Partition once on the original input. Only the first resumed chunk can lose its prefix.
        stops = [i for i in range(offset + 1, len(batches) + 1) if i % interval == 0 or i == len(batches)]
        chunks = [batches[left:right] for left, right in pairwise([offset, *stops])]
        assert [c["external_step_sizes"] for c in stack.processor.calls] == [
            [len(part) for part in chunk] for chunk in chunks
        ]
        assert [c["producing_artifact_ids"] for c in stack.processor.calls] == [
            [item for part in chunk for item in part] for chunk in chunks
        ]
        ids = range(native, native + len(stops))
        assert [
            (item.step, SlimeStart.read(Path(item.path)).rollout_id) for item in stack.component.saved(directory)
        ] == list(zip(stops, ids, strict=True))
        assert stack.group.saved == [(i, True) for i in ids]


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    rows=st.integers(2, 8),
    invalid=st.one_of(
        st.booleans(),
        st.integers(max_value=-1),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=8),
        st.none(),
        st.just([]),
        st.just({}),
    ),
)
@example(rows=2, invalid=True)
@example(rows=2, invalid=False)
@example(rows=2, invalid=1.0)
@example(rows=2, invalid="1")
@example(rows=2, invalid=-1)
@example(rows=2, invalid=None)
def test_invalid_offsets_leave_the_id_reusable_for_a_corrected_suffix(rows, invalid):
    with trajectory_runner() as stack:
        job = trajectory_job(stack, rows, invalid, 1)
        with pytest.raises(ValueError, match="resume_step must be a nonnegative integer"):
            stack.component.submit(job)
        with pytest.raises(KeyError):
            stack.component.status(job.job_id)
        assert not stack.group.train_calls
        # Admission failures must leave the job ID reusable for the corrected request.
        stack.component.submit(replace(job, parameters={**job.parameters, "resume_step": rows - 1}))
        status = finished(stack.component, job.job_id)
        assert status.state == "finished", status.error
        assert [item.step for item in status.checkpoints] == [rows]
        assert [call["producing_artifact_ids"] for call in stack.processor.calls] == [[f"artifact-{rows - 1}"]]
        assert stack.group.saved == [(0, True)]


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(samples=st.integers(0, 100000), rollout=st.integers(0, 1000))
@example(samples=49, rollout=7)
def test_a_local_save_takes_precedence_over_any_startup_schedule(samples, rollout):
    with worker_launch() as (tmp_path, build_calls, _):
        job, directory = first_job(tmp_path)
        SlimeStart(None, None, {}, None, samples).write(Path(job.start))
        actor = tmp_path / "actor"
        actor.mkdir()
        (actor / "config.json").write_text("{}")
        args = build_calls["args"]
        args.load = args.hf_checkpoint = str(actor)
        args.ref_load = str(tmp_path / "reference")
        args.megatron_to_hf_mode = "bridge"
        first = start_slime_runner(settings(), job, directory)
        try:
            assert first.args.reef_startup_scheduler_samples == samples
            assert first.args.load == str(actor)
        finally:
            first.close()
        (tmp_path / "megatron" / f"iter_{rollout:07d}").mkdir(parents=True, exist_ok=True)
        (tmp_path / "megatron" / "latest_checkpointed_iteration.txt").write_text(str(rollout))
        write_json(directory / ROLLOUT_FILE, {"step": 2, "rollout_id": rollout})
        resumed = start_slime_runner(settings(), job, directory)
        try:
            assert resumed.args.ckpt_step == rollout
            assert resumed.args.reef_startup_scheduler_samples is None
        finally:
            resumed.close()


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(rows=st.integers(2, 8), updates=st.one_of(st.none(), st.integers(0, 10)))
@example(rows=2, updates=None)
@example(rows=2, updates=0)
@example(rows=2, updates=1)
def test_resuming_the_last_input_step_requires_and_advances_the_original_recipe(rows, updates):
    with trajectory_runner(rank_metrics=[{"_reef_optimizer_updates": 1}]) as stack:
        tmp_path = stack.root
        job, directory = first_job(tmp_path)
        job = replace(
            job,
            data=job_data_ref(batch_for(0, rewards=(1.0,) * rows)),
            parameters={**parameters("sft", WARMUP), "resume_step": rows - 1},
        )
        if updates is None:
            terminal = replace(job, parameters={**job.parameters, "resume_step": rows})
            assert stack.component.run(terminal, directory)["trained_steps"] == rows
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
        assert stack.processor.calls[0]["producing_artifact_ids"] == [f"artifact-{rows - 1}"]
        assert saved.step == rows
        assert saved.metrics["learning_rate"] == pytest.approx(WARMUP.learning_rate(updates))
        assert SlimeStart.read(Path(saved.path)).schedule_state == state.advanced(1)


@pytest.mark.property
@hypothesis_settings(max_examples=4, deadline=None)
@given(size=st.integers(2, 16), last=st.integers(1, 15), skip=st.sets(st.integers(0, 3)))
@example(size=16, last=1, skip=set())
@example(size=16, last=1, skip={0, 2})
@example(size=4, last=3, skip={1, 3})
def test_fresh_workers_match_uninterrupted_training_including_skipped_partial_steps(size, last, skip):
    with fresh_workspace() as (tmp_path, stacks), pytest.MonkeyPatch.context() as monkeypatch:
        from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
        from reef.train.slime_backend.single_job import SaveRoot

        lengths = [size] * 3 + [min(size, last)]
        data = batch_for(0, rewards=(1.0,) * sum(lengths))

        def attempt(name, offset, stop, progress):
            stack = stacks(tmp_path / name, global_batch_size=size)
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
        assert end["scheduler_samples"] == sum(n for i, n in enumerate(lengths) if i not in skip)
        assert end["schedule_state"]["completed_steps"] == 4 - len(skip)
        assert [len(row[1]) for row in expected] == lengths
        progress = None
        actual = []
        for offset in range(5):
            trace, progress = attempt(str(offset), offset, min(offset + 1, 4), progress)
            actual.extend(trace)
        assert actual == expected


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(mode=st.sampled_from(["bridge", "raw"]), samples=st.integers(0, 100000))
@example(mode="bridge", samples=0)
@example(mode="raw", samples=0)
@example(mode="bridge", samples=49)
@example(mode="raw", samples=49)
def test_startup_schedule_refuses_a_reference_then_accepts_the_real_actor(mode, samples):
    with worker_launch() as (tmp_path, build_calls, _):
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
        actor = Path(args.hf_checkpoint)
        actor.mkdir()
        (actor / "config.json").write_text("{}")
        args.load = str(actor)
        runner = start_slime_runner(settings(), job, directory)
        try:
            assert runner.args.reef_startup_scheduler_samples == samples
        finally:
            runner.close()
        assert build_calls["events"] == ["start", "close"]
