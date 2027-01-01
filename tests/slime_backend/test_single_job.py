"""One Slime job in a process that no Reef service starts: the paths of its save root and the start of its runner."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from tests.support.objectives import SLIME_ALGORITHMS

from reef.train.slime_backend import single_job
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    MEGATRON_TRACKER,
    checkpoint_record_path,
    megatron_iteration_path,
)
from reef.train.slime_backend.single_job import SaveRoot


@pytest.mark.integration
def test_a_save_root_names_the_paths_that_the_backend_writes(tmp_path: Path) -> None:
    save = SaveRoot.of_options(str(tmp_path / "hf" / "{rollout_id}"), str(tmp_path / "megatron"))
    assert (save.root, save.megatron_root) == (tmp_path.resolve(), (tmp_path / "megatron").resolve())
    # The backend's checkpoint storage expands the home directory of the root, so the same paths name its files.
    home = SaveRoot.of_options(str(tmp_path / "hf" / "{rollout_id}"), "~/checkpoints/megatron")
    assert home.megatron_root == (Path.home() / "checkpoints" / "megatron").resolve()
    assert save.base_start == save.root / "reef-starts" / "base"
    assert save.rollout_start(7) == save.root / "reef-starts" / "rollout_7"
    assert save.job_directory("a-job") == save.root / "reef-jobs" / "a-job"
    assert save.megatron_checkpoint(7) == megatron_iteration_path(save.megatron_root, 7)
    assert save.megatron_tracker == save.megatron_root / MEGATRON_TRACKER
    assert save.checkpoint_record(7) == checkpoint_record_path(save.root, 7)


@pytest.mark.integration
def test_the_base_start_continues_no_rollout(tmp_path: Path) -> None:
    save = SaveRoot(tmp_path, tmp_path / "megatron")
    assert save.write_base_start() == save.base_start
    assert single_job.saved_rollout_id(save.base_start) is None


@pytest.mark.integration
def test_an_objective_names_its_loss_family() -> None:
    assert single_job.objective_family("slime_dataset") != single_job.objective_family("sft")
    # The name says which kind of loss an objective trains with: an algorithm class of another package has the
    # name of its family, not the reference that the workers import it by.
    assert single_job.objective_family("slime_dataset") == "slime"
    assert single_job.objective_family(SLIME_ALGORITHMS["pg"]) == "pg"
    with pytest.raises(ValueError):
        single_job.objective_family("no-such-objective")


@pytest.mark.integration
@pytest.mark.parametrize("rolls_out", [True, False])
def test_the_runner_of_a_job_starts_engines_only_for_a_job_that_rolls_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rolls_out: bool
) -> None:
    # The runner needs Ray and Slime, so a stub module stands in for it.
    runner_module = ModuleType("reef.train.slime_backend.runner")
    started = {}

    def start_slime_runner(settings, job, directory, *, serving):
        started.update(settings=settings, job=job, directory=directory, serving=serving)
        return "the runner"

    runner_module.start_slime_runner = start_slime_runner  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, runner_module.__name__, runner_module)
    save = SaveRoot(tmp_path, tmp_path / "megatron")
    job = SimpleNamespace(job_id="a-job")
    runner = single_job.start_single_job(
        job,  # type: ignore[arg-type]
        ["--lr", "1e-5"],
        save,
        rolls_out=rolls_out,
        ray_address="127.0.0.1:6379",
        namespace="reef",
        train_timeout_seconds=60.0,
    )
    assert runner == "the runner"
    assert (started["job"], started["directory"], started["serving"]) == (job, save.job_directory("a-job"), rolls_out)
    arguments = ("--lr", "1e-5") if rolls_out else ("--lr", "1e-5", "--rollout-num-gpus=0")
    assert isinstance(started["settings"], single_job.SlimeSettings)
    assert vars(started["settings"]) == {
        "teacher_options": {},
        "arguments": arguments,
        "execution": {"execution": {"training": "ray"}},
        "ray_address": "127.0.0.1:6379",
        "namespace": "reef",
        "train_timeout_s": 60.0,
    }


@pytest.mark.integration
def test_a_test_records_a_saved_rollout_and_asks_whether_a_job_continues_it(tmp_path: Path) -> None:
    from reef.testing.slime import complete_rollout, continues_rollout
    from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorageError

    save = SaveRoot.of_options(str(tmp_path / "hf" / "{rollout_id}"), str(tmp_path / "megatron"))
    save.megatron_root.mkdir()
    # A save root with no saved rollout starts from the startup weights, with no optimizer state.
    assert continues_rollout(save, None, None) is False
    with pytest.raises(CheckpointStorageError, match="missing"):
        complete_rollout(save, 3, "a-job")
    # A refused record writes nothing, so the save root still starts from the startup weights.
    assert not save.megatron_tracker.exists() and continues_rollout(save, None, None) is False
    save.megatron_checkpoint(3).mkdir()
    (save.megatron_checkpoint(3) / "weights.distcp").write_bytes(b"weights")
    (save.root / "hf" / "3").mkdir(parents=True)
    (save.root / "hf" / "3" / "config.json").write_text("{}", encoding="utf-8")
    complete_rollout(save, 3, "a-job")
    assert save.megatron_tracker.read_text(encoding="utf-8") == "3"
    assert save.checkpoint_record(3).is_file()
    assert single_job.saved_rollout_id(save.rollout_start(3)) == 3
    # The job continues the rollout with its optimizer state, unless it asks for none.
    assert continues_rollout(save, 3, None) is True
    assert continues_rollout(save, 3, False) is False
    # A rollout that the save root does not hold, and the startup weights after a saved rollout, are refused.
    with pytest.raises(ValueError, match="no longer in"):
        continues_rollout(save, 4, None)
    with pytest.raises(ValueError, match="startup weights"):
        continues_rollout(save, None, None)


@pytest.mark.integration
def test_the_tools_take_the_export_template_of_the_process(tmp_path: Path) -> None:
    from reef.testing.slime import complete_rollout, continues_rollout

    template = str(tmp_path / "hf" / "checkpoint-{rollout_id}")
    save = SaveRoot.of_options(template, str(tmp_path / "megatron"))
    save.megatron_checkpoint(3).mkdir(parents=True)
    (save.megatron_checkpoint(3) / "weights.distcp").write_bytes(b"weights")
    (tmp_path / "hf" / "checkpoint-3").mkdir(parents=True)
    complete_rollout(save, 3, "a-job", export_template=template)
    assert continues_rollout(save, 3, None, export_template=template) is True


@pytest.mark.integration
@pytest.mark.parametrize("samples,updates", [(0, 0), (49, 4)])
def test_weights_only_progress_round_trips_separately_from_weights(tmp_path, samples, updates):
    from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState
    from reef.train.slime_backend.checkpoints import SlimeStart
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    source = SaveRoot(tmp_path / "old", tmp_path / "old" / "megatron")
    state = LearningRateScheduleState(LearningRateSchedule("warmup", 1e-4, warmup_steps=8), updates)
    SlimeStart(7, None, {}, state).write(source.rollout_start(7))
    with pytest.raises(ValueError, match="sample count"):
        source.schedule_progress(7)
    save_scheduler_progress(source.megatron_root, 7, samples)
    source.megatron_checkpoint(7).mkdir(parents=True)
    (source.megatron_checkpoint(7) / "weights.distcp").write_bytes(b"weights")
    source.megatron_tracker.write_text("7")
    # A native iteration can exist before the driver records a complete recovery pair.
    with pytest.raises(ValueError, match="published"):
        source.schedule_progress(7)
    from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage, RetentionSettings

    storage = CheckpointStorage(
        RetentionSettings(), hf_template=str(source.root / "hf" / "{rollout_id}"), megatron_root=source.megatron_root
    )
    (source.root / "hf" / "7").mkdir(parents=True)
    storage.complete("job", 7, reward=None, schedule_state=state.to_dict())
    progress = source.schedule_progress(7)
    fresh = SaveRoot(tmp_path / "new", tmp_path / "new" / "megatron")
    path = fresh.write_base_start(schedule_progress=progress)
    start = SlimeStart.read(path)
    assert start.rollout_id is None
    assert start.scheduler_samples == samples
    assert start.next_rollout_id == 8
    assert start.schedule_state == state
    assert not fresh.megatron_root.exists()

    # A valid start for the same rollout can still describe different confirmed updates.
    SlimeStart(7, None, {}, state.advanced(1)).write(source.rollout_start(7))
    with pytest.raises(ValueError, match="schedule"):
        source.schedule_progress(7)
    with pytest.raises(ValueError, match="schedule"):
        storage.complete("job", 7, reward=None, schedule_state=state.advanced(1).to_dict())
    SlimeStart(7, None, {}, state).write(source.rollout_start(7))
    assert source.schedule_progress(7) == progress


@pytest.mark.integration
@pytest.mark.parametrize("invalid", [None, True, 0, -1, 1.5, "1"])
def test_reject_invalid_next_rollout_id_before_writing_a_start(tmp_path, invalid):
    save = SaveRoot(tmp_path, tmp_path / "megatron")
    progress = {"scheduler_samples": 0, "schedule_state": None, "next_rollout_id": invalid}
    with pytest.raises(ValueError, match="next rollout ID"):
        save.write_base_start(schedule_progress=progress)
    assert not save.base_start.exists()
    # An invalid attempt leaves the same root available for a valid retry.
    from reef.train.slime_backend.checkpoints import SlimeStart

    progress["next_rollout_id"] = 1
    assert SlimeStart.read(save.write_base_start(schedule_progress=progress)) == SlimeStart(None, None, {}, None, 0, 1)
