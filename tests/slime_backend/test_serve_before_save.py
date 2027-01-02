"""A job reports a checkpoint before its Megatron save: what stays when the driver dies at any point."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from itertools import count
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
from reef.train.local_jobs import RESULT_FILE, saved_checkpoints
from reef.train.slime_backend.jobs import continued_rollout_id
from reef.train.slime_backend.reef_adapters.startup import check_start_in_save_root, load_start_checkpoint
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    megatron_iteration_path,
    saved_progress,
    start_export,
    write_hf_export_marker,
)
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from tests.support.job_data import job_data_ref
from tests.support.slime_stack import Stack, batch_for, parameters, worker_args

#: The steps that a job trains, each one a checkpoint.
STEPS = 2


class Killed(BaseException):
    """The driver process died. No handler of the code under test catches it."""


class Process:
    """Kills the driver before the ``budget``-th change that it makes to the disk, or never for None."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.budget: int | None = None
        for owner, name in ((os, "replace"), (os, "unlink"), (os, "mkdir"), (os, "link"), (shutil, "rmtree")):
            patch.setattr(owner, name, self.counted(getattr(owner, name)))

    def counted(self, call: Callable[..., object]) -> Callable[..., object]:
        def run(*args: object, **kwargs: object) -> object:
            self.change()
            return call(*args, **kwargs)

        return run

    def change(self) -> None:
        if self.budget is not None:
            # A dead process changes nothing any more, also not in its ``finally`` blocks.
            if self.budget <= 0:
                raise Killed
            self.budget -= 1


class SaveRootLife:
    """The jobs of one scenario, each driver with fresh fake workers. Each training step gives new weights.

    ``reported`` has the weights of each checkpoint that a job reported, in order, and ``trained_from`` the weights
    from which a step trained its own.
    """

    def __init__(self, root: Path, process: Process) -> None:
        self.root, self.process = root, process
        self.weights = count(1)
        self.start: Path | None = None
        self.job_count = 0
        self.reported: list[tuple[str, Path]] = []
        self.trained_from: dict[str, str | None] = {}
        self.exports_loaded = 0
        (root / "model").mkdir()
        (root / "model" / "model.safetensors").write_bytes(b"0" * 64)

    def storage(self) -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0),
            hf_template=str(self.root / "hf" / "{rollout_id}"),
            megatron_root=self.root / "megatron",
            source_hf=self.root / "model",
            measure=lambda path: 1,
            disk_usage=lambda path: SimpleNamespace(total=1 << 40, free=1 << 40),
            jobs_root=self.root / "reef-jobs",
        )

    def drive(self, budget: int | None) -> bool:
        """Run a driver of the present job. Return whether it lived to the end of the job."""
        directory = self.root / "reef-jobs" / f"job-{self.job_count}"
        directory.mkdir(parents=True, exist_ok=True)
        stacks: list[Stack] = []
        self.process.budget = budget
        try:
            self.train(directory, stacks)
            return True
        except Killed:
            return False
        finally:
            self.process.budget = None
            for stack in stacks:
                stack.component.close()
            self.check_reports(directory)

    def train(self, directory: Path, stacks: list[Stack]) -> None:
        storage = self.storage()
        plan = storage.validate_capacity()
        assert not plan["blocked"], plan["reasons"]
        args = worker_args(self.root, start_rollout_id=0, ckpt_step=None)
        base = Stack(self.root, storage=storage, megatron_lora_rank=0)
        stacks.append(base)
        job = TrainingJob(
            directory.name,
            "slime",
            base.component.base_start if self.start is None else str(self.start),
            job_data_ref(batch_for(self.job_count, rewards=(1.0,) * STEPS)),
            {**parameters("sft"), "save_interval": 1},
            scenario="s",
        )
        rollout_id = continued_rollout_id(job, directory, storage.megatron_root)
        load_start_checkpoint(args, rollout_id, None)
        held = None
        if args.reef_start_export is not None:
            self.exports_loaded += 1
            held = (Path(args.reef_start_export) / "model.safetensors").read_text()
            assert args.no_load_optim and saved_progress(storage.megatron_root, rollout_id)[0] is not None
        elif rollout_id is not None:
            held = (storage.megatron_root / f"iter_{rollout_id:07d}" / "state").read_text()
            assert not args.no_load_optim
        stack = Stack(self.root, storage=storage, start_rollout_id=args.start_rollout_id, megatron_lora_rank=0)
        stacks.append(stack)
        self.give_weights(stack, held)
        assert stack.component.run(job, directory)["trained_steps"] == STEPS

    def give_weights(self, stack: Stack, held: str | None) -> None:
        train = stack.group.async_train

        def async_train(*args: object, **kwargs: object) -> object:
            nonlocal held
            new = f"weights {next(self.weights)}"
            self.trained_from[new], held = held, new
            return train(*args, **kwargs)

        def write_export(rollout_id: int) -> None:
            export = self.root / "hf" / str(rollout_id)
            export.mkdir(parents=True)
            (export / "model.safetensors").write_text(str(held))
            self.process.change()
            write_hf_export_marker(export, rollout_id)

        def write_megatron(rollout_id: int) -> None:
            iteration = self.root / "megatron" / f"iter_{rollout_id:07d}"
            iteration.mkdir(parents=True)
            (iteration / "state").write_text(str(held))
            self.process.change()
            (iteration.parent / "latest_checkpointed_iteration.txt").write_text(str(rollout_id))
            self.process.change()

        stack.group.async_train = async_train
        stack.group.write_hf_export = write_export
        stack.group.write_megatron_checkpoint = write_megatron

    def check_reports(self, directory: Path) -> None:
        known = {path for _, path in self.reported}
        for checkpoint in saved_checkpoints(directory):
            export = Path(checkpoint.artifact_path or "")
            if export not in known:
                self.reported.append(((export / "model.safetensors").read_text(), export))
                self.start = Path(checkpoint.path)
        previous = None
        for weights, export in self.reported:
            # A version that Reef can serve keeps its weights, and the next one trained from it: no update is lost.
            assert (export / "model.safetensors").read_text() == weights
            assert self.trained_from[weights] == previous
            previous = weights

    def end_job(self, state: str) -> None:
        write_json(self.root / "reef-jobs" / f"job-{self.job_count}" / RESULT_FILE, {"state": state, "metrics": {}})
        self.job_count += 1


@pytest.mark.property
@hypothesis_settings(max_examples=60, deadline=None)
@given(deaths=st.lists(st.tuples(st.integers(0, 90), st.booleans()), max_size=4))
@example(deaths=[])
@example(deaths=[(30, True)])
@example(deaths=[(50, True), (7, True)])
def test_every_reported_checkpoint_stays_servable_and_trainable_wherever_drivers_die(deaths):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        life = SaveRootLife(Path(directory).resolve(), Process(patch))
        for budget, fails in deaths:
            finished = life.drive(budget)
            if finished or fails:
                life.end_job("finished" if finished else "failed")
        # Whatever happened, the scenario trains on: this job goes on or starts from the last reported checkpoint.
        count_before = len(life.reported)
        assert life.drive(None)
        life.end_job("finished")
        assert life.drive(None)
        assert len(life.reported) >= count_before + STEPS
        storage = life.storage()
        assert not storage.intent_path.exists() and not storage.receipt_path.exists()


@pytest.mark.integration
def test_a_lost_megatron_save_starts_from_the_export_before_and_after_recovery():
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        life = SaveRootLife(Path(directory).resolve(), Process(patch))
        budget = 20
        while not (life.root / "megatron" / "iter_0000000" / "state").exists():
            # Each round is a new scenario whose driver dies a little later, until one dies in the Megatron save.
            shutil.rmtree(life.root)
            life.root.mkdir()
            life = SaveRootLife(life.root, life.process)
            assert not life.drive(budget)
            budget += 1
        [(weights, export)] = life.reported
        megatron = life.root / "megatron"
        assert not (megatron / "latest_checkpointed_iteration.txt").exists()
        for _ in ("the driver just died", "after recovery"):
            assert start_export(megatron, 0) == export
            assert check_start_in_save_root(megatron, 0, None) is False
            with pytest.raises(ValueError, match="only its weights remain"):
                check_start_in_save_root(megatron, 0, True)
            life.storage().validate_capacity()
        assert not megatron_iteration_path(megatron, 0).exists()
        with pytest.raises(ValueError, match="before the first saved rollout"):
            check_start_in_save_root(megatron, None, None)
        # Retention keeps the only copy of the newest weights, although no Megatron tracker names it.
        storage = life.storage()
        storage.config = RetentionSettings(max_storage_bytes=1, min_free_space_bytes=0)
        storage.prepare_recovery_space()
        assert (export / "model.safetensors").read_text() == weights
