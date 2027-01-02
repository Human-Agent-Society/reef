"""Shared Slime locks, checkpoint cadence and restarts over real directories and CPU test workers."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="Slime runner requires the optional Ray runtime")

from reef.core.weight_layout import ADAPTER_DIR
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.local_jobs import RESULT_FILE
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend.checkpoints import PUBLISHED_START, SlimeStart, published_start
from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
from reef.train.slime_backend.reef_adapters.startup import load_start_checkpoint
from tests.support.slime_component import checkpoint_storage, finished
from tests.support.slime_driver import new_service, stub_slime_parser
from tests.support.slime_stack import Stack, batch_for, worker_args


# Fixes: 329919315, b1bb5c886
@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.integers(0, 6), st.booleans())
@example(0, False)
@example(3, True)
def test_driver_handoff_only_after_the_owner_is_idle_and_a_waiter_still_needs_it(busy_polls, cancel):
    """Two services contend for one real lock. An already cancelled waiter never takes the workers."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(directory), patch)
        owner, other = new_service(), new_service()
        owner.root.mkdir(exist_ok=True, parents=True)
        lock = owner.root / driver_handoff.DRIVER_LOCK_FILE
        owner_fd = driver_handoff.open_lock_file(lock)
        try:
            assert owner.driver_owner.take_driver_lock(owner_fd) is not None
        finally:
            os.close(owner_fd)
        idle = SimpleNamespace(job=SimpleNamespace(scenario="s", job_id="train"), process=Mock(returncode=0))
        owner.driver_owner.idle_driver = idle
        owner.driver_owner.is_job_active = busy_polls > 0
        stops = Mock()
        patch.setattr(driver_handoff, "stop_driver", stops)
        job = SimpleNamespace(job_id="waiting")
        folder = other.job_directory(job.job_id)
        folder.mkdir(parents=True)
        polls = 0

        def poll(_delay):
            nonlocal polls
            assert other.driver_owner.driver_lock is None and owner.driver_owner.driver_lock is not None
            assert owner.driver_owner.is_driver_requested()
            assert polls <= busy_polls
            owner.driver_owner.is_job_active = polls < busy_polls
            if cancel and polls == busy_polls:
                (folder / RESULT_FILE).touch()
            owner.driver_owner.hand_over_idle_driver()
            if polls < busy_polls:
                assert owner.driver_owner.idle_driver is idle
                stops.assert_not_called()
            polls += 1

        patch.setattr(driver_handoff, "time", SimpleNamespace(sleep=poll))
        standby = Mock(lock_file=driver_handoff.open_lock_file(lock))
        try:
            assert other.driver_owner.wait_for_driver_lock(job, folder, standby) is (not cancel)
            assert polls == busy_polls + 1
            assert (other.driver_owner.driver_lock is None) == cancel
            assert (owner.driver_owner.driver_lock is not None) == cancel
            if cancel:
                stops.assert_not_called()
            else:
                stops.assert_called_once_with(idle.process)
        finally:
            os.close(standby.lock_file)
            owner.driver_owner.is_job_active = False
            owner.driver_owner.stop_idle_driver()
            owner.driver_owner.drop_driver_lock()
            other.driver_owner.drop_driver_lock()
        assert not owner.driver_owner.is_driver_requested()
        assert (owner.root / driver_handoff.DRIVER_REQUEST_FILE).read_bytes() == b""
        # A completed or cancelled handoff must leave exactly one slot available again.
        retry = driver_handoff.open_lock_file(lock)
        contender = driver_handoff.open_lock_file(lock)
        try:
            assert owner.driver_owner.take_driver_lock(retry) is not None
            assert other.driver_owner.take_driver_lock(contender) is None
        finally:
            os.close(retry)
            os.close(contender)
            owner.driver_owner.drop_driver_lock()
            other.driver_owner.drop_driver_lock()


# Fixes: eba33dac6, f9e4fd1c4
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 10), st.integers(1, 4), st.integers(1, 5), st.booleans())
@example(7, 2, 3, True)
def test_checkpoint_cadence_counts_optimizer_steps_and_keeps_the_partial_tail(count, width, interval, lora):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        stack = Stack(root, global_batch_size=width, lora=lora)
        with closing(stack.component), closing(SQLiteDataStore(None, LocalTaskFileStore())) as store:
            ref = store.job_directories.write(batch_for(0, rewards=tuple(float(i) for i in range(count))))
            job = TrainingJob(
                "job", "slime", stack.start, ref, {"objective": "sft", "save_interval": interval}, scenario="s"
            )
            stack.component.submit(job)
            status = finished(stack.component, job.job_id)
            assert status.state == "finished", status.error
            steps = (count + width - 1) // width
            saved = [*range(interval, steps, interval), steps]
            assert [checkpoint.step for checkpoint in status.checkpoints] == saved
            assert [SlimeStart.read(Path(checkpoint.path)).rollout_id for checkpoint in status.checkpoints] == list(
                range(len(saved))
            )
            for i, checkpoint in enumerate(status.checkpoints):
                artifact = Path(checkpoint.artifact_path)
                assert published_start(artifact) == checkpoint.path
                begin = i * width * interval
                end = min(count, begin + width * interval)
                assert stack.storage.completed_record(job.job_id, i)["reward"] == (begin + end - 1) / 2
                if lora:
                    assert artifact == Path(checkpoint.path) / "release"
                    assert {path.name for path in artifact.iterdir()} == {ADAPTER_DIR, PUBLISHED_START}
                    assert (artifact / ADAPTER_DIR / "adapter_config.json").is_file()
                    assert (artifact / ADAPTER_DIR / "adapter_model.safetensors").read_text() == f"adapter-{i}"
            assert [sum(call["external_step_sizes"]) for call in stack.processor.calls] == [
                min(width * interval, count - offset) for offset in range(0, count, width * interval)
            ]
            assert [size for batch in stack.processor.calls for size in batch["external_step_sizes"]] == [
                min(width, count - i) for i in range(0, count, width)
            ]


# Fixes: 091d64994
@pytest.mark.property
@settings(deadline=None, max_examples=18)
@given(st.integers(0, 1000), st.integers(0, 10))
@example(0, 2)
def test_resuming_an_older_rollout_preserves_newer_checkpoints(selected, delta):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        args = worker_args(root, finetune=True, no_load_rng=True)
        latest = selected + delta
        storage = checkpoint_storage(root)
        for index in sorted({selected, latest}):
            with storage.admit(rollout_id=index):
                hf, native = storage.required_assets(index)
                hf.mkdir(parents=True)
                save_scheduler_progress(native.parent, index, index + 1)
                native.mkdir(parents=True)
                (native.parent / "latest_checkpointed_iteration.txt").write_text(str(index))
                storage.record_saved("prior", index, reward=None, schedule_state=None)
        records = {i: storage.completed_record("prior", i) for i in {selected, latest}}
        load_start_checkpoint(args, selected, False)
        assert (args.load, args.ckpt_step, args.start_rollout_id) == (args.save, selected, selected + 1)
        assert not args.finetune and not args.no_load_rng and args.no_load_optim
        stack = Stack(root, start_rollout_id=args.start_rollout_id, no_load_optim=args.no_load_optim)
        with closing(stack.component):
            assert stack.component.loaded_rollout_id == selected
            assert stack.component.next_rollout_id == latest + 1
            SlimeStart(selected, None, {}, None).write(Path(stack.start))
            status = stack.run("sft", step=selected + 1)
            assert status.state == "finished", status.error
            assert status.metrics["rollout_id"] == latest + 1
            assert SlimeStart.read(Path(status.checkpoints[0].path)).rollout_id == latest + 1
            assert (root / "megatron" / f"iter_{latest:07d}").is_dir()
            assert [index for index, _ in stack.group.train_calls] == [latest + 1]
            for index, before in records.items():
                assert storage.completed_record("prior", index) == before
                assert all(asset.exists() for asset in storage.required_assets(index))
