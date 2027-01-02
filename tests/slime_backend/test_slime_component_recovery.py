"""Recovery of Slime saves and exports that were interrupted."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import write_json
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.jobs import ROLLOUT_FILE, continued_rollout_id
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import write_hf_export_marker
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage, _allocated_bytes
from reef.train.slime_backend.settings import SlimeSettings
from tests.support.job_data import job_data_ref
from tests.support.slime_component import checkpoint_storage
from tests.support.slime_stack import Stack, batch_for, parameters, worker_args


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(
    rows=st.integers(1, 6),
    stop=st.sampled_from(
        [
            "before_tracker",
            "during_hf_export",
            "after_save_before_receipt",
            "between_actor_and_critic",
            "after_saved_before_record_rollout",
        ]
    ),
)
@example(rows=2, stop="before_tracker")
@example(rows=2, stop="during_hf_export")
@example(rows=2, stop="after_save_before_receipt")
@example(rows=2, stop="between_actor_and_critic")
@example(rows=2, stop="after_saved_before_record_rollout")
def test_recovery_at_each_save_boundary_preserves_row_progress_without_duplicate_exports(rows, stop):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        recover_interrupted_save(Path(directory).resolve(), patch, stop, rows)


def recover_interrupted_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str, rows: int) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
        HF_COMPLETE_MARKER,
        MEGATRON_TRACKER,
        checkpoint_has_optimizer_state,
        pending_scheduler_path,
    )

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
        reef_load_optimizer_state=True,
    )
    try:
        job = TrainingJob(
            "job-0",
            "slime",
            stack.component.base_start,
            job_data_ref(batch_for(0, rewards=(1.0,) * rows)),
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
                save_scheduler_progress(storage.megatron_root, rollout_id, rows)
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
            save_scheduler_progress(storage.critic_root, rollout_id, rows)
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
        assert checkpoint.step == rows
        assert metrics["trained_steps"] == rows
        assert checkpoint_has_optimizer_state(resumed_storage.megatron_root, 0) is True
        assert [c["producing_artifact_ids"] for c in resumed.processor.calls] == (
            [[f"artifact-{i}" for i in range(rows)]] if stop == "before_tracker" else []
        )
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


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(rollout=st.integers(0, 100), step=st.integers(1, 10))
@example(rollout=0, step=1)
def test_slime_loop_reexports_an_unfinished_checkpoint_once_without_retraining(rollout, step):
    with TemporaryDirectory() as root:
        tmp_path = Path(root).resolve()
        storage = checkpoint_storage(tmp_path)
        stack = Stack(
            tmp_path, storage=storage, start_rollout_id=rollout + 1, rollout_group=SimpleNamespace(close=lambda: None)
        )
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
            write_json(directory / ROLLOUT_FILE, {"rollout_id": rollout, "step": step, "reward": 0.4})
            with storage.admit(rollout_id=rollout):
                storage.begin_save("job-0", rollout, reward=0.4, schedule_state=None)
                iteration = storage.megatron_root / f"iter_{rollout:07d}"
                iteration.mkdir(parents=True)
                (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text(
                    str(rollout), encoding="utf-8"
                )

            done = stack.component.resume_slime_loop(job, directory)
            assert done == step
            assert stack.component.resume_slime_loop(job, directory) == step
            assert not stack.group.train_calls
            assert stack.group.hf_exports == [rollout]
            assert storage.is_hf_export_complete(rollout)
            assert storage.check_rollout_owner("job-0", rollout)
            assert not storage.intent_path.exists()
        finally:
            stack.component.close()


@pytest.mark.integration
def test_recovery_holds_the_storage_lock_until_export_completes_and_preflight_can_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl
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
    attempting_lock = threading.Event()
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

        # Prove the export holds the lock before waiting for the other driver's acquisition.
        with storage.lock_path.open("rb") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hold_lock = CheckpointStorage.hold_lock

        @contextmanager
        def observe_lock(target):
            if threading.current_thread() is preflight_thread:
                attempting_lock.set()
            with hold_lock(target):
                yield

        monkeypatch.setattr(CheckpointStorage, "hold_lock", observe_lock)
        preflight_thread.start()
        assert attempting_lock.wait(timeout=5.0)
        assert not preflight_done.is_set()
        assert (hf_dir / "partial.safetensors").is_file()
        assert (staging_dir / "staged").is_file()

        allow_export_finish.set()
        recovery_thread.join(timeout=5.0)
        preflight_thread.join(timeout=5.0)
        assert not recovery_thread.is_alive()
        assert not preflight_thread.is_alive()
        assert preflight_done.is_set()
        assert errors == []
        assert stack.group.hf_exports == [0]
        assert storage.is_hf_export_complete(0)
        assert storage.check_rollout_owner("job-0", 0)
        assert not storage.intent_path.exists()
    finally:
        allow_export_finish.set()
        stack.component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(free_bytes=st.integers(40, 150), reward=st.floats(0.0, 0.19))
@example(free_bytes=100, reward=0.1)
def test_recovery_evicts_the_lower_reward_pair_before_export_and_preserves_the_survivor(free_bytes, reward):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        recover_with_eviction(Path(directory).resolve(), patch, free_bytes, reward)


def recover_with_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free_bytes: int, lower_reward: float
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
        free = free_bytes + deleted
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
        for rollout_id, reward in ((0, lower_reward), (1, 0.2)):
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
        assert all(p.exists() for p in storage.pair_paths(1))
        assert storage.check_rollout_owner("job-0", 1)
        assert storage.is_hf_export_complete(2)
        assert storage.check_rollout_owner("job-0", 2)
        assert not storage.intent_path.exists()
    finally:
        stack.component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(retries=st.integers(0, 4))
@example(retries=0)
@example(retries=1)
def test_foreign_save_intent_survives_repeated_preflight_until_its_owner_is_terminal(retries):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        retry_incomplete_save(Path(directory).resolve(), patch, retries)


def retry_incomplete_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retries: int) -> None:
    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend import runner as slime_runner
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

    for _ in range(retries):
        with pytest.raises(RuntimeError, match=r"rollout 0 of job job-0 has an incomplete save"):
            SlimeWorkers().start(settings, job, next_dir)
        assert storage.intent_path.exists()
        assert (storage.pair_paths(0)[1] / "weights").read_bytes() == b"x" * 16
        assert (storage.megatron_root / "latest_checkpointed_iteration.txt").read_text() == "0"
    write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})
    with pytest.raises(StopBeforeRayError):
        SlimeWorkers().start(settings, job, next_dir)
    assert not storage.intent_path.exists()
    assert not storage.pair_paths(0)[1].exists()
    assert not (storage.megatron_root / "latest_checkpointed_iteration.txt").exists()
