"""OPSD's worker functions on CPU torch: the two teachers' passes and the loss.

``reef/train/slime_backend/objectives/opsd/worker.py`` scores each sample with the weights that its teacher
sequence selects, and its loss is the library's loss with the two kinds of sample apart in the metrics. The tests
run the functions on the inputs of ``tests/support/distill_worker_cpu.py``, with the Megatron and Slime functions
replaced by plain ones, and compare them with the library's functions.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from argparse import Namespace
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.support.distill_cpu import FakeActor, install_cpu_batch_adapters
from tests.support.distill_worker_cpu import (
    assert_same_loss,
    loss_and_gradient,
    step_batch,
    top_k_loss_inputs,
    two_step_teacher_passes,
)

from reef.train.slime_backend.objectives.distill import objective
from reef.train.slime_backend.objectives.distill.algorithm import TEACHER_BATCH_KEYS
from reef.train.slime_backend.objectives.opsd import worker
from reef.train.slime_backend.objectives.opsd.algorithm import OpsdAlgorithm, OpsdSettings
from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import scheduler_samples_to_restore

TOP_K_KEYS = TEACHER_BATCH_KEYS[1:]
OPSD_METRICS = ("opsd_hinted_divergence", "opsd_anchor_divergence", "opsd_anchor_share")


def mixed_batch() -> dict[str, Any]:
    """The samples of one step: the second is a solved attempt, whose teacher sequence is its own sequence."""
    batch = step_batch()
    batch["teacher_tokens"][1] = batch["tokens"][1].clone()
    return batch


def two_mixed_batches() -> tuple[dict[str, Any], dict[str, Any]]:
    """The samples of two steps, each a ``mixed_batch``."""
    return mixed_batch(), mixed_batch()


def solved_batch() -> dict[str, Any]:
    """The samples of one step without a failed attempt: each teacher sequence is the student's own."""
    batch = step_batch()
    batch["teacher_tokens"] = [tokens.clone() for tokens in batch["tokens"]]
    return batch


def fresh_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh worker process has built no anchor and no self-teacher."""
    monkeypatch.setattr(worker, "PROCESS_ANCHORS", {})
    monkeypatch.setattr(worker, "PROCESS_SELF_TEACHERS", [])
    monkeypatch.setattr(worker, "LOGITS_DTYPE_KEPT", [])


class JobActor(FakeActor):
    """The actor of one job's worker: it starts from the weights and the count of trained samples of a checkpoint,
    as a worker that Reef starts for a job does. ``options`` are other arguments of the worker; by default it loads
    the optimizer state."""

    def __init__(
        self,
        weight: float,
        trained_samples: int,
        *,
        loaded_rollout: int | None = None,
        trains_rollout: int = 0,
        **options: Any,
    ) -> None:
        super().__init__()
        self.model["w"].fill_(weight)
        self.opt_param_scheduler.num_steps = trained_samples
        defaults = {
            "no_load_optim": False,
            "finetune": False,
            "rollout_batch_size": 4,
            "n_samples_per_prompt": 2,
        }
        self.args = Namespace(**{**defaults, **options, "ckpt_step": loaded_rollout})
        self.training_rollout_id = trains_rollout


def teacher_weight(copy: worker.KeptCopy, actor: FakeActor) -> float:
    """The weight that a pass on the self-teacher runs on; the model holds the trained weights afterwards."""
    copy.switch_in(actor)
    weight = float(actor.model["w"][0])
    copy.switch_out(actor)
    return weight


# --- the teachers' passes ----------------------------------------------------


@pytest.mark.integration
def test_a_solved_attempt_is_a_sample_whose_teacher_sequence_holds_the_same_token_ids() -> None:
    rollout_data = {
        "tokens": [torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3])],
        # The same ids in another integer type; one more token; the same length with another id.
        "teacher_tokens": [
            torch.tensor([1, 2, 3], dtype=torch.int32),
            torch.tensor([1, 9, 2, 3]),
            torch.tensor([1, 2, 4]),
        ],
    }

    anchored = worker.anchor_samples(rollout_data)
    assert anchored == [True, False, False]
    # Only the identical sequence uses the anchor. An unhinted failure must have no target at all.
    for reward, scale in ((0.4, 0.0), (0.5, 0.25), (1.0, 0.25)):
        weights = worker.outcome_weights(
            [2.0, 1.0, 2.0], [reward] * 3, anchored, success_reward_threshold=0.5, anchor_weight=0.25
        )
        assert weights == [2.0 * scale, 1.0, 2.0]


@pytest.mark.integration
@pytest.mark.parametrize("update_rate", [0.0, 0.05, 1.0])
@pytest.mark.parametrize("top_k", [1, 3])
def test_the_teacher_sequence_of_a_sample_selects_the_weights_that_score_it(
    monkeypatch: pytest.MonkeyPatch, update_rate: float, top_k: int
) -> None:
    settings = OpsdSettings(teacher_update_rate=update_rate, top_k=top_k)
    frozen = OpsdSettings(teacher_update_rate=0.0, top_k=top_k)
    # The library's pass scores every sample with one teacher: the self-teacher, and a copy that does not move.
    self_teacher = two_step_teacher_passes(
        monkeypatch, objective.distill_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )
    start = two_step_teacher_passes(
        monkeypatch, objective.distill_actor_pre_train, OpsdAlgorithm(), frozen, two_mixed_batches()
    )

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )

    for batch, by_self_teacher, by_start in (
        (run.first, self_teacher.first, start.first),
        (run.second, self_teacher.second, start.second),
    ):
        assert batch["opsd_anchor_samples"] == [0.0, 1.0, 0.0]
        assert "distill_teacher_log_probs" not in batch
        for key in TOP_K_KEYS:
            # The failed attempts: the self-teacher, which follows the trained weights by the update rate.
            assert torch.equal(batch[key][0], by_self_teacher[key][0]), key
            assert torch.equal(batch[key][2], by_self_teacher[key][2]), key
            # The solved attempt: the weights of the start, in every step.
            assert torch.equal(batch[key][1], by_start[key][1]), key
    assert [ids.shape for ids in run.first["distill_teacher_topk_ids"]] == [(2, top_k), (1, top_k), (1, top_k)]
    # The anchor does not move: the solved attempt has the same values after a training step.
    assert torch.equal(
        run.first["distill_teacher_sampled_log_probs"][1], run.second["distill_teacher_sampled_log_probs"][1]
    )
    # Each step has two passes, one for each teacher, and the model holds the trained weights afterwards.
    assert len(run.passes) == 4
    assert run.timed == ["distill_teacher", "opsd_anchor", "distill_teacher", "opsd_anchor"]
    assert run.weights == [2.0, 2.0, 2.0]
    assert run.loaded == []


@pytest.mark.integration
def test_a_step_without_a_failed_attempt_has_one_pass_and_still_starts_the_self_teacher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = OpsdSettings(teacher_update_rate=0.05, top_k=2)
    expected = two_step_teacher_passes(
        monkeypatch, objective.distill_actor_pre_train, OpsdAlgorithm(), settings, (step_batch(), step_batch())
    )

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, (solved_batch(), step_batch())
    )

    assert run.first["opsd_anchor_samples"] == [1.0, 1.0, 1.0]
    assert run.second["opsd_anchor_samples"] == [0.0, 0.0, 0.0]
    # The first step has the anchor's pass only, the second the self-teacher's only.
    assert len(run.passes) == 2
    # The self-teacher's copy starts from the weights of the first step, not from the weights that a step trained:
    # its values in the second step are those of a worker whose first step had failed attempts.
    for key in TOP_K_KEYS:
        for values, expected_values in zip(run.second[key], expected.second[key], strict=True):
            assert torch.equal(values, expected_values), key
    assert run.weights == [2.0, 2.0, 2.0]


@pytest.mark.integration
def test_a_named_checkpoint_is_the_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(top_k=2, anchor_checkpoint="/models/base")

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )

    # The worker loads the checkpoint once, for the first anchor pass, and keeps it for the later steps. It loads
    # it as weights that the job does not train (``load_frozen_checkpoint``).
    assert run.loaded == [("opsd_anchor", "/models/base")]
    assert run.frozen_loads == 1
    assert torch.equal(
        run.first["distill_teacher_sampled_log_probs"][1], run.second["distill_teacher_sampled_log_probs"][1]
    )
    assert run.weights == [2.0, 2.0, 2.0]


@pytest.mark.integration
def test_the_first_start_of_the_scenario_is_the_anchor_when_no_checkpoint_is_named() -> None:
    # A job's worker starts from the checkpoint of the job before: its own weights are not the weights of the start.
    def anchor(named: str, reference: str | None, model: str | None) -> str:
        args = Namespace(ref_load=reference, hf_checkpoint=model)
        OpsdAlgorithm().apply_driver_options(args, OpsdSettings(anchor_checkpoint=named))
        checkpoint = worker.anchor_checkpoint(args)
        weights = worker.StartingWeights(checkpoint)
        actor = FakeActor()
        weights.keep(actor)
        actor.train_step(1)
        weights.switch_in(actor)
        assert actor.loaded == ([("opsd_anchor", checkpoint)] if checkpoint else [])
        assert actor.model["w"].tolist() == [7.0 if checkpoint else 1.0] * 3
        weights.switch_out(actor)
        assert actor.model["w"].tolist() == [2.0] * 3
        return checkpoint

    assert anchor("", None, "/models/base") == "/models/base"
    # A process that runs one job sets --hf-checkpoint to the start of that job, and names the first start as the
    # reference model.
    assert anchor("", "/models/first", "/jobs/3/start") == "/models/first"
    assert anchor(" /models/other ", "/models/first", "/m") == "/models/other"
    assert anchor("", None, None) == ""


@pytest.mark.integration
def test_the_self_teacher_of_the_next_job_goes_on_from_the_kept_copy(tmp_path) -> None:
    path = tmp_path / "opsd-self-teacher" / "rank-0.pt"
    # The first job: the copy starts from the weights of the start, 1.0, and the job trains them to 2.0.
    # It loads the startup weights and trains rollout 0.
    first_job = JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0)
    assert teacher_weight(worker.KeptCopy(0.5, path), first_job) == 1.0

    # The second job has a new worker, which starts from the checkpoint of rollout 0. The copy moves from the
    # kept 1.0 half of the way to 2.0. A copy that only the worker's memory holds would be 2.0.
    second_job = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), second_job) == 1.5
    assert float(second_job.model["w"][0]) == 2.0
    memory_only = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, None), memory_only) == 2.0

    # The second job runs again, from the same checkpoint: the copy does not move a second time.
    again = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), again) == 1.5
    # The third job moves it again.
    third_job = JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=2)
    assert teacher_weight(worker.KeptCopy(0.5, path), third_job) == 2.25


def three_warm_jobs(path: Path, **options: Any) -> list[float]:
    """The self-teacher's weight in each job of one worker, which trains the rollouts 0, 1 and 2, each as a job, from
    the startup weights. The kept copy at ``path`` is then that of rollout 2."""
    copy = worker.KeptCopy(0.5, path)
    actor = JobActor(weight=1.0, trained_samples=0, **options)
    weights = []
    for rollout_id in range(3):
        actor.model["w"].fill_(1.0 + rollout_id)
        actor.opt_param_scheduler.num_steps = 8 * rollout_id
        actor.training_rollout_id = rollout_id
        weights.append(teacher_weight(copy, actor))
    return weights


#: The arguments of a worker that select how a new worker gets its count of trained samples.
LOW_ESTIMATE = {"no_load_optim": True, "rollout_batch_size": 1}
MATCHING_ESTIMATE = {"no_load_optim": True, "rollout_batch_size": 4}
HIGH_ESTIMATE = {"no_load_optim": True, "rollout_batch_size": 64}


def restarted_actor(loaded_rollout: int | None, *, skipped_rollouts: int = 0, **options: Any) -> JobActor:
    """The actor of a new worker after jobs such as ``three_warm_jobs``, which loaded the checkpoint of
    ``loaded_rollout``. Each rollout adds 1.0 to the weight, except the ``skipped_rollouts``, whose steps were skipped.

    The optimizer state restores the count of the samples that trained, 8 for each rollout. Without it, the count is
    Reef's estimate from the batch sizes in ``options``.
    """
    rollouts = 0 if loaded_rollout is None else loaded_rollout + 1
    actor = JobActor(
        weight=1.0 + rollouts - skipped_rollouts,
        trained_samples=0 if options.get("no_load_optim") else 8 * (rollouts - skipped_rollouts),
        loaded_rollout=loaded_rollout,
        trains_rollout=rollouts,
        **options,
    )
    scheduler = actor.opt_param_scheduler
    scheduler.num_steps += scheduler_samples_to_restore(actor.args, rollouts, scheduler)
    return actor


def metadata_path(path: Path) -> Path:
    """The metadata file beside the weights file ``path``."""
    return path.with_name(f"{path.name}.meta.json")


def write_metadata(path: Path, rollouts: dict[str, Any]) -> None:
    """Write ``rollouts`` as the metadata of the weights that are at ``path`` now."""
    weight_stat = path.stat()
    stamp = {"weights_mtime_ns": weight_stat.st_mtime_ns, "weights_size": weight_stat.st_size}
    metadata_path(path).write_text(json.dumps({**rollouts, **stamp}))


def previous_version_weight(path: Path, actor: JobActor) -> float:
    """The self-teacher's weight in the first pass of ``actor`` with the version before ``held_rollouts``, whose rules
    this function repeats. The update rate is 0.5."""
    kept = torch.load(path, map_location="cpu", weights_only=True)
    model_weight, copy_weight = float(actor.model["w"][0]), float(kept["weights"]["w"][0])
    meta, weight_stat = json.loads(metadata_path(path).read_text()), path.stat()
    if (meta["weights_mtime_ns"], meta["weights_size"]) == (weight_stat.st_mtime_ns, weight_stat.st_size):
        kept = meta
    loaded_rollout = actor.args.ckpt_step
    if kept["held_rollout"] == loaded_rollout:
        return copy_weight
    if loaded_rollout is not None and kept["trained_rollout"] == loaded_rollout:
        return (copy_weight + model_weight) / 2
    return model_weight


@pytest.mark.integration
@pytest.mark.parametrize(
    ("loaded_rollout", "trained_samples", "expected"),
    [
        # The new worker trains rollout 2 again: the copy of that pass does not move a second time.
        (1, 16, 2.25),
        # The new worker goes on after rollout 2: the copy moves half of the way to the new weights.
        (2, 24, 3.125),
        # A checkpoint without the optimizer state holds no count. The new worker estimates fewer samples than the
        # last one counted, more, or as many as at an earlier pass.
        (1, 4, 2.25),
        (1, 64, 2.25),
        (2, 16, 3.125),
    ],
)
def test_a_new_worker_takes_the_kept_copy_of_a_worker_that_trained_several_jobs(
    tmp_path, loaded_rollout: int, trained_samples: int, expected: float
) -> None:
    path = tmp_path / "rank-0.pt"
    assert three_warm_jobs(path) == [1.0, 1.5, 2.25]

    # A checkpoint holds the weights after its rollout: rollout 1 holds 3.0, and rollout 2 holds 4.0.
    new = JobActor(
        weight=2.0 + loaded_rollout,
        trained_samples=trained_samples,
        loaded_rollout=loaded_rollout,
        trains_rollout=loaded_rollout + 1,
        # The optimizer state restores the count of the last worker, which trained 8 samples for each rollout.
        no_load_optim=trained_samples != 8 * (loaded_rollout + 1),
    )
    assert teacher_weight(worker.KeptCopy(0.5, path), new) == expected


@pytest.mark.integration
@pytest.mark.parametrize(
    ("kept", "no_load_optim", "expected"),
    [
        # The writer trained one rollout after it loaded rollout 1: this worker trains that rollout again.
        ({"loaded_rollout": 1, "trained_rollout": 2, "moved_at": 16}, False, 9.0),
        # The writer trained two rollouts, so its copy moved toward weights that this worker does not hold.
        ({"loaded_rollout": 1, "trained_rollout": 3, "moved_at": 24}, False, 3.0),
        # This worker goes on after the writer: the copy moves half of the way from 9.0 to 3.0.
        ({"loaded_rollout": 0, "trained_rollout": 1, "moved_at": 8}, False, 6.0),
        # The optimizer state restored the writer's count: every step of rollout 1 was skipped.
        ({"loaded_rollout": 0, "trained_rollout": 1, "moved_at": 16}, False, 9.0),
        # The same count is an estimate here, and says nothing about the steps of rollout 1.
        ({"loaded_rollout": 0, "trained_rollout": 1, "moved_at": 16}, True, 6.0),
    ],
)
def test_a_new_worker_reads_the_kept_copy_of_an_earlier_version(
    tmp_path, kept: dict[str, int], no_load_optim: bool, expected: float
) -> None:
    path = tmp_path / "rank-0.pt"
    # The earlier version names the rollout that its worker loaded, also after that worker trained others.
    torch.save({**kept, "weights": {"w": torch.full((3,), 9.0), "steps": torch.tensor([0])}}, path)
    new = JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=4, no_load_optim=no_load_optim)
    assert teacher_weight(worker.KeptCopy(0.5, path), new) == expected


@pytest.mark.integration
@pytest.mark.parametrize("has_metadata", [False, True])
@pytest.mark.parametrize(
    ("held_rollout", "trained_rollout", "moved_at", "no_load_optim", "expected"),
    [
        # This worker trains from the writer's weights again, whatever the two counts of samples are.
        (1, 2, 16, False, 9.0),
        (1, 2, 128, True, 9.0),
        # The copy moved toward later weights, or toward those of another branch.
        (2, 3, 24, False, 3.0),
        # This worker goes on after the writer: the copy moves half of the way from 9.0 to 3.0.
        (0, 1, 8, False, 6.0),
        # Every step of rollout 1 was skipped, which that version does not record. The restored count shows it.
        (0, 1, 16, False, 9.0),
        # The same count is an estimate here, and says nothing about the steps of rollout 1.
        (0, 1, 16, True, 6.0),
    ],
)
def test_a_new_worker_reads_the_kept_copy_of_the_previous_version(
    tmp_path,
    has_metadata: bool,
    held_rollout: int,
    trained_rollout: int,
    moved_at: int,
    no_load_optim: bool,
    expected: float,
) -> None:
    path = tmp_path / "rank-0.pt"
    kept = {
        "moved_at": moved_at,
        "held_rollout": held_rollout,
        "loaded_rollout": held_rollout,
        "trained_rollout": trained_rollout,
    }
    # When the weights stay the same, that version updates only the metadata file.
    # The newer list of rollout IDs can still be in the weights file.
    earlier = {"moved_at": 0, "held_rollouts": [5], "trained_rollout": 6}
    weights = {"w": torch.full((3,), 9.0), "steps": torch.tensor([0])}
    torch.save({**(earlier if has_metadata else kept), "weights": weights}, path)
    if has_metadata:
        write_metadata(path, kept)
    new = JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=4, no_load_optim=no_load_optim)
    assert teacher_weight(worker.KeptCopy(0.5, path), new) == expected


@pytest.mark.integration
def test_metadata_for_other_weights_is_ignored(tmp_path) -> None:
    path = tmp_path / "rank-0.pt"
    three_warm_jobs(path)
    # An earlier version wrote weights for a job that loaded rollout 2. The stale metadata
    # would move the copy again after rollout 2.
    weights = {"w": torch.full((3,), 9.0), "steps": torch.tensor([0])}
    torch.save({"loaded_rollout": 2, "trained_rollout": 3, "moved_at": 24, "weights": weights}, path)
    os.utime(path, ns=(0, 0))
    assert teacher_weight(worker.KeptCopy(0.5, path), restarted_actor(2)) == 9.0


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["after the metadata", "before the weights"])
def test_a_replica_has_the_writers_copy_when_the_writer_replaces_the_file_while_it_reads(
    tmp_path, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    path = tmp_path / "rank-0.pt"
    three_warm_jobs(path)
    # The last job ended long ago, so the file that the writer writes now has another time.
    os.utime(path, ns=(0, 0))
    write_metadata(path, json.loads(metadata_path(path).read_text()))
    writer, replica = worker.KeptCopy(0.5, path), worker.KeptCopy(0.5, path, writes_kept=False)
    writes = [writer]

    def _write_once() -> None:
        if writes:
            assert teacher_weight(writes.pop(), restarted_actor(2)) == 3.125

    read_meta, load = worker.KeptCopy.read_meta, torch.load

    def _read_meta_then_write(copy: worker.KeptCopy) -> dict[str, Any] | None:
        meta = read_meta(copy)
        if copy is replica:
            _write_once()
        return meta

    def _write_then_load(*arguments: Any, **options: Any) -> Any:
        _write_once()
        return load(*arguments, **options)

    if moment == "after the metadata":
        monkeypatch.setattr(worker.KeptCopy, "read_meta", _read_meta_then_write)
    else:
        monkeypatch.setattr(torch, "load", _write_then_load)
    # Both ranks move the copy once, from 2.25 half of the way to 4.0.
    assert teacher_weight(replica, restarted_actor(2)) == 3.125
    assert not writes

    # The replica writes nothing, also after a rollout whose steps were all skipped.
    files = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    replica.record_skipped_rollout(restarted_actor(2).weights_backuper.get)
    assert {file.name: file.read_bytes() for file in tmp_path.iterdir()} == files
    writer.record_skipped_rollout(restarted_actor(2).weights_backuper.get)
    assert json.loads(metadata_path(path).read_text())["held_rollouts"] == [2, 3]


@pytest.mark.integration
@pytest.mark.parametrize("options", [{}, LOW_ESTIMATE, MATCHING_ESTIMATE, HIGH_ESTIMATE])
@pytest.mark.parametrize(
    ("loaded_rollout", "expected"),
    [
        # The third job ended after its pass and before its checkpoint: the copy does not move a second time.
        (1, 2.25),
        # The third job saved rollout 2: the copy moves once, half of the way to 4.0.
        (2, 3.125),
        # The copy moved toward later weights than those of the start and of rollout 0, so it starts again.
        (None, 1.0),
        (0, 2.0),
        # Another branch.
        (7, 9.0),
    ],
)
def test_the_kept_copy_continues_after_a_rollback_to_the_previous_version(
    tmp_path, options: dict[str, Any], loaded_rollout: int | None, expected: float
) -> None:
    path = tmp_path / "rank-0.pt"
    three_warm_jobs(path, **options)

    new = restarted_actor(loaded_rollout, **options)
    assert previous_version_weight(path, new) == expected
    assert teacher_weight(worker.KeptCopy(0.5, path), new) == expected
    # The job of the new worker is also interrupted, and the previous version runs it again.
    assert previous_version_weight(path, restarted_actor(loaded_rollout, **options)) == expected


def new_worker_weights(path: Path, loaded_rollout: int, **options: Any) -> tuple[float, float]:
    """The self-teacher's weight in the first pass of a new worker (``restarted_actor``), with the previous version and
    with this one. The files at ``path`` stay as they are."""
    actor = restarted_actor(loaded_rollout, **options)
    # The copies keep the times of the files, which the metadata file names.
    files = shutil.copytree(path.parent, path.parent.with_name("read"))
    weights = previous_version_weight(path, actor), teacher_weight(worker.KeptCopy(0.5, files / path.name), actor)
    shutil.rmtree(files)
    return weights


@pytest.mark.integration
@pytest.mark.parametrize("options", [{}, LOW_ESTIMATE], ids=["restored", "estimated"])
@pytest.mark.parametrize("is_new_worker", [False, True])
def test_a_rollout_whose_steps_were_all_skipped_moves_the_copy_in_no_worker(
    tmp_path, options: dict[str, Any], is_new_worker: bool
) -> None:
    path = tmp_path / "opsd-self-teacher" / "rank-0.pt"
    copy, actor = worker.KeptCopy(0.5, path), JobActor(weight=1.0, trained_samples=0, **options)
    assert teacher_weight(copy, actor) == 1.0
    # Rollout 0 trains.
    actor.model["w"].fill_(2.0)
    actor.opt_param_scheduler.num_steps = 8

    for rollout_id in (1, 2):
        before = {**options, "skipped_rollouts": rollout_id - 1}
        after = {**options, "skipped_rollouts": rollout_id}
        if is_new_worker:
            copy, actor = worker.KeptCopy(0.5, path), restarted_actor(rollout_id - 1, **before)
        actor.training_rollout_id = rollout_id
        assert teacher_weight(copy, actor) == 1.5
        # The worker can stop while it trains the rollout.
        assert new_worker_weights(path, rollout_id - 1, **before) == (1.5, 1.5)

        # Every step of the rollout is skipped, so its checkpoint will hold the same weights. The record does not write
        # the weights of the copy again.
        weights_file = path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes()
        copy.record_skipped_rollout(actor.weights_backuper.get)
        assert (path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes()) == weights_file
        assert sorted(file.name for file in path.parent.iterdir()) == ["rank-0.pt", "rank-0.pt.meta.json"]
        # The next job starts from the checkpoint before the rollout if the save fails, if the job is cancelled, or if
        # the training service refuses the new checkpoint. Otherwise, it starts from the new one, and the previous
        # version, which does not know that the rollout was skipped, moves the copy once more.
        assert new_worker_weights(path, rollout_id - 1, **before) == (1.5, 1.5)
        assert new_worker_weights(path, rollout_id, **after) == (1.75, 1.5)
        # The service can refuse rollout 1 after the job began rollout 2. The previous version reads only the last two
        # rollouts, and then starts the copy again from the model's weights.
        assert new_worker_weights(path, 0, **options) == (1.5 if rollout_id == 1 else 2.0, 1.5)
        # A copy of another branch still starts again.
        assert new_worker_weights(path, 7, **options) == (9.0, 9.0)

    # Rollout 3 trains, and the copy moves in every worker.
    actor.training_rollout_id = 3
    assert teacher_weight(copy, actor) == 1.5
    assert new_worker_weights(path, 3, skipped_rollouts=2, **options) == (2.25, 2.25)
    actor.model["w"].fill_(3.0)
    actor.opt_param_scheduler.num_steps += 8
    actor.training_rollout_id = 4
    assert teacher_weight(copy, actor) == 2.25


@pytest.mark.integration
@pytest.mark.parametrize("options", [{}, MATCHING_ESTIMATE], ids=["restored", "estimated"])
@pytest.mark.parametrize("retried_by", ["this version", "the previous version"])
def test_a_retry_that_trains_a_skipped_rollout_moves_the_copy_after_it(
    tmp_path, options: dict[str, Any], retried_by: str
) -> None:
    path = tmp_path / "opsd-self-teacher" / "rank-0.pt"
    teacher_weight(worker.KeptCopy(0.5, path), JobActor(weight=1.0, trained_samples=0, **options))
    copy, actor = worker.KeptCopy(0.5, path), restarted_actor(0, **options)
    assert teacher_weight(copy, actor) == 1.5
    copy.record_skipped_rollout(actor.weights_backuper.get)

    # The save fails. The job trains rollout 1 again from rollout 0, and no step is skipped this time.
    retry = restarted_actor(0, **options)
    if retried_by == "this version":
        assert teacher_weight(worker.KeptCopy(0.5, path), retry) == 1.5
    else:
        assert previous_version_weight(path, retry) == 1.5
        # The copy did not move, so that version writes only the metadata file.
        moved_at = retry.opt_param_scheduler.num_steps
        write_metadata(path, {"moved_at": moved_at, "held_rollout": 0, "loaded_rollout": 0, "trained_rollout": 1})

    # The copy moves half of the way to the weights of rollout 1, 3.0.
    assert new_worker_weights(path, 1, **options) == (2.25, 2.25)


def save_skipped_rollouts(path: Path, last_rollout: int, **options: Any) -> None:
    """Leave the kept copy at ``path`` of a worker that trained rollout 0 and then the rollouts up to ``last_rollout``,
    whose steps were all skipped. Their checkpoints all hold the weight 2.0."""
    copy, actor = worker.KeptCopy(0.5, path), JobActor(weight=1.0, trained_samples=0, **options)
    teacher_weight(copy, actor)
    actor.model["w"].fill_(2.0)
    actor.opt_param_scheduler.num_steps = 8
    for rollout_id in range(1, last_rollout + 1):
        actor.training_rollout_id = rollout_id
        assert teacher_weight(copy, actor) == 1.5
        copy.record_skipped_rollout(actor.weights_backuper.get)


@pytest.mark.integration
@pytest.mark.parametrize("loaded_rollout", [0, 1])
def test_the_weights_file_alone_continues_the_copy_of_a_skipped_rollout(tmp_path, loaded_rollout: int) -> None:
    path = tmp_path / "opsd-self-teacher" / "rank-0.pt"
    save_skipped_rollouts(path, 1)
    # A backup that does not keep the times of the files has the same effect. The weights file does not say that
    # rollout 1 was skipped, but the count of the optimizer state does.
    metadata_path(path).unlink()
    new = restarted_actor(loaded_rollout, skipped_rollouts=loaded_rollout)
    assert teacher_weight(worker.KeptCopy(0.5, path), new) == 1.5


@pytest.mark.integration
@pytest.mark.parametrize("options", [{}, HIGH_ESTIMATE], ids=["restored", "estimated"])
@pytest.mark.parametrize("skipped_retries", [0, 1, 2])
def test_a_retry_replaces_the_rollouts_whose_numbers_it_trains_again(
    tmp_path, options: dict[str, Any], skipped_retries: int
) -> None:
    path = tmp_path / "opsd-self-teacher" / "rank-0.pt"
    save_skipped_rollouts(path, 4, **options)

    # The training service refused rollout 1. A new worker goes back to rollout 0 and trains the same numbers again:
    # first ``skipped_retries`` rollouts whose steps are skipped, then one that trains the weights to 3.0.
    copy, actor = worker.KeptCopy(0.5, path), restarted_actor(0, **options)
    for rollout_id in range(1, skipped_retries + 1):
        actor.training_rollout_id = rollout_id
        assert teacher_weight(copy, actor) == 1.5
        copy.record_skipped_rollout(actor.weights_backuper.get)
    trained_rollout = skipped_retries + 1
    actor.training_rollout_id = trained_rollout
    assert teacher_weight(copy, actor) == 1.5

    skipped = {**options, "skipped_rollouts": skipped_retries}
    # If the worker stops before the save, the rollout trains again with the same copy.
    assert new_worker_weights(path, skipped_retries, **skipped) == (1.5, 1.5)
    # The new checkpoint does not hold the old weights of its number, so the copy moves.
    assert new_worker_weights(path, trained_rollout, **skipped) == (2.25, 2.25)


@pytest.mark.integration
@pytest.mark.parametrize("options", [{}, LOW_ESTIMATE], ids=["restored", "estimated"])
@pytest.mark.parametrize("loaded_rollout", [0, 1])
def test_a_retry_with_a_new_number_keeps_the_copy_for_the_saved_rollouts(
    tmp_path, options: dict[str, Any], loaded_rollout: int
) -> None:
    path = tmp_path / "opsd-self-teacher" / "rank-0.pt"
    save_skipped_rollouts(path, 3, **options)

    # ``SlimeJobRunner`` gives a rollout the number after the last saved one, so the retry replaces no checkpoint.
    retry = restarted_actor(loaded_rollout, skipped_rollouts=loaded_rollout, **options)
    retry.training_rollout_id = 4
    assert teacher_weight(worker.KeptCopy(0.5, path), retry) == 1.5
    for rollout_id in (0, 1, 2):
        assert new_worker_weights(path, rollout_id, skipped_rollouts=rollout_id, **options)[1] == 1.5
    # The previous version also trains the retry again, and both versions go on after it.
    assert new_worker_weights(path, loaded_rollout, skipped_rollouts=loaded_rollout, **options) == (1.5, 1.5)
    assert new_worker_weights(path, 4, skipped_rollouts=3, **options) == (2.25, 2.25)


@pytest.mark.integration
@pytest.mark.parametrize("update_rate", [0.0, 0.01, 0.9])
def test_skipped_rollouts_leave_every_bit_of_the_copy(tmp_path, update_rate: float) -> None:
    path = tmp_path / "rank-0.pt"
    copy, actor = worker.KeptCopy(update_rate, path), JobActor(weight=0.0, trained_samples=0)
    for rollout_id, weights in enumerate(([0.3, -7.1, 1e-3], [0.7, 2.9, -4e-2])):
        actor.model["w"].copy_(torch.tensor(weights))
        actor.opt_param_scheduler.num_steps = 8 * rollout_id
        actor.training_rollout_id = rollout_id
        teacher_weight(copy, actor)
    expected = copy.weights["w"].clone()

    for rollout_id in range(2, 12):
        copy.record_skipped_rollout(actor.weights_backuper.get)
        actor.training_rollout_id = rollout_id
        teacher_weight(copy, actor)
    assert torch.equal(copy.weights["w"], expected)

    # A new worker has the same copy.
    copy.record_skipped_rollout(actor.weights_backuper.get)
    new_copy = worker.KeptCopy(update_rate, path)
    new_actor = JobActor(weight=0.0, trained_samples=8, loaded_rollout=11, trains_rollout=12)
    new_actor.model["w"].copy_(actor.model["w"])
    teacher_weight(new_copy, new_actor)
    assert torch.equal(new_copy.weights["w"], expected)


#: The expert bias of a router, as Slime's backups name it.
EXPERT_BIAS = "module.module.decoder.layers.0.mlp.router.expert_bias"


def teacher_weight_and_bias(copy: worker.KeptCopy, actor: FakeActor) -> tuple[float, float]:
    """The weight and the expert bias that a pass on the self-teacher runs on."""
    copy.switch_in(actor)
    values = float(actor.model["w"][0]), float(actor.model[EXPERT_BIAS][0])
    copy.switch_out(actor)
    return values


@pytest.mark.integration
@pytest.mark.parametrize("options", [{}, HIGH_ESTIMATE], ids=["restored", "estimated"])
@pytest.mark.parametrize(
    ("biases", "expected"),
    [
        ((0.0, 0.0), [(1.5, 0.0), (1.5, 0.0)]),
        ((2.0, 2.0), [(1.75, 1.0), (1.75, 1.0)]),
        ((0.0, 2.0), [(1.5, 0.0), (1.75, 1.0)]),
        ((2.0, 4.0), [(1.75, 1.0), (1.875, 2.5)]),
    ],
)
def test_a_skipped_rollout_moves_the_copy_only_if_it_changed_an_expert_bias(
    tmp_path, monkeypatch, options: dict[str, Any], biases: tuple[float, float], expected: list[tuple[float, float]]
) -> None:
    """Rollout 0 trains the weight from 1.0 to 2.0. Every optimizer step of the rollouts 1 and 2 is skipped, and
    ``biases`` is the expert bias after each. ``expected`` is the self-teacher in the pass after each."""
    live, saved_biases = tmp_path / "live", (0.0, *biases)

    def new_copy(root: Path) -> worker.KeptCopy:
        fresh_worker(monkeypatch)
        args = Namespace(save=str(root / "megatron"), moe_router_enable_expert_bias=True)
        return worker.process_self_teacher(args, OpsdSettings(teacher_update_rate=0.5, top_k=2))

    def new_worker_pass(loaded_rollout: int) -> tuple[float, float]:
        """The first pass of a new worker that loaded the checkpoint of ``loaded_rollout``. The live files stay."""
        new_actor = restarted_actor(loaded_rollout, skipped_rollouts=loaded_rollout, **options)
        new_actor.model[EXPERT_BIAS] = torch.tensor([saved_biases[loaded_rollout]])
        root = shutil.copytree(live, tmp_path / "read")
        values = teacher_weight_and_bias(new_copy(root), new_actor)
        shutil.rmtree(root)
        return values

    copy, actor = new_copy(live), JobActor(weight=1.0, trained_samples=0, **options)
    actor.model[EXPERT_BIAS] = torch.tensor([0.0])
    passes = [teacher_weight_and_bias(copy, actor)]
    actor.model["w"].fill_(2.0)
    actor.opt_param_scheduler.num_steps = 8
    for rollout_id in (1, 2):
        actor.training_rollout_id = rollout_id
        passes.append(teacher_weight_and_bias(copy, actor))
        actor.model[EXPERT_BIAS].fill_(saved_biases[rollout_id])
        # Slime does this at the end of each rollout.
        actor.weights_backuper.backup(worker.ACTOR_TAG)
        copy.record_skipped_rollout(actor.weights_backuper.get)
        # A new worker goes on as the live one does. If the training service refused the new checkpoint, it trains the
        # rollout again with the same copy.
        assert new_worker_pass(rollout_id) == expected[rollout_id - 1]
        assert new_worker_pass(rollout_id - 1) == passes[rollout_id]
    # The checkpoint of rollout 0 has the weights that the copy last moved toward only if rollout 1 kept them.
    # Otherwise, the copy starts again.
    assert new_worker_pass(0) == ((1.5, 0.0) if biases[0] == 0.0 else (2.0, 0.0))
    actor.training_rollout_id = 3
    passes.append(teacher_weight_and_bias(copy, actor))
    assert passes == [(1.0, 0.0), (1.5, 0.0), *expected]


def pipeline_stage(rank: int, root: str) -> None:
    """One of two pipeline stages, of which only the first has a router. The skipped rollout 1 changes its expert bias,
    and the skipped rollout 2 does not. Both stages must decide the same."""
    rendezvous, limit = f"file://{root}/ranks", timedelta(seconds=60)
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=limit)
    slime_groups = ModuleType("slime.utils.distributed_utils")
    vars(slime_groups)["get_gloo_group"] = lambda: torch.distributed.group.WORLD
    sys.modules[slime_groups.__name__] = slime_groups
    biases = {EXPERT_BIAS: torch.tensor([0.0])} if rank == 0 else {}
    path = Path(root) / f"rank-{rank}.pt"
    try:
        copy, actor = worker.KeptCopy(0.5, path, has_expert_bias=True), JobActor(weight=1.0, trained_samples=0)
        actor.model.update(biases)
        weights = [teacher_weight(copy, actor)]
        actor.model["w"].fill_(2.0)
        actor.opt_param_scheduler.num_steps = 8
        for rollout_id in (1, 2):
            actor.training_rollout_id = rollout_id
            weights.append(teacher_weight(copy, actor))
            for bias in biases.values():
                bias.fill_(2.0)
            actor.weights_backuper.backup(worker.ACTOR_TAG)
            copy.record_skipped_rollout(actor.weights_backuper.get)
            # A new worker reads the same decision from its own file, without the other stage.
            new_actor = restarted_actor(rollout_id, skipped_rollouts=rollout_id)
            new_actor.model.update({name: bias.clone() for name, bias in biases.items()})
            new_copy = worker.KeptCopy(0.5, path, writes_kept=False, has_expert_bias=True)
            assert teacher_weight(new_copy, new_actor) == 1.75
        actor.training_rollout_id = 3
        weights.append(teacher_weight(copy, actor))
        assert weights == [1.0, 1.5, 1.75, 1.75]
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.integration
def test_all_pipeline_stages_move_the_copy_when_one_changed_its_expert_bias(tmp_path) -> None:
    torch.multiprocessing.spawn(pipeline_stage, args=(str(tmp_path),), nprocs=2, join=True)


@pytest.mark.integration
def test_a_self_teacher_that_does_not_move_keeps_the_weights_of_the_start_over_the_jobs(tmp_path) -> None:
    path = tmp_path / "rank-0.pt"
    # With the update rate 0 the copy stays at the weights of the start, 1.0. Each job still writes the file,
    # which names the rollout that the job trains, so the next job finds its copy.
    jobs = [
        JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0),
        JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1),
        JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=2),
    ]
    assert [teacher_weight(worker.KeptCopy(0.0, path), job) for job in jobs] == [1.0, 1.0, 1.0]


@pytest.mark.integration
def test_a_kept_copy_of_later_weights_is_left_out(tmp_path) -> None:
    path = tmp_path / "rank-0.pt"
    later = JobActor(weight=4.0, trained_samples=24, loaded_rollout=2, trains_rollout=3)
    assert teacher_weight(worker.KeptCopy(0.5, path), later) == 4.0
    # The scenario went back to an earlier checkpoint: the kept copy followed weights that this run does not have.
    earlier = JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=4)
    assert teacher_weight(worker.KeptCopy(0.5, path), earlier) == 2.0


@pytest.mark.integration
def test_a_kept_copy_of_another_branch_is_left_out(tmp_path) -> None:
    path = tmp_path / "rank-0.pt"
    # A job of another branch loaded the checkpoint of rollout 3 at 400 trained samples and trained rollout 9.
    branch = JobActor(weight=5.0, trained_samples=400, loaded_rollout=3, trains_rollout=9)
    assert teacher_weight(worker.KeptCopy(0.5, path), branch) == 5.0
    # This job goes on from rollout 7, at 800 trained samples. The copy moved at fewer samples, but it follows
    # the weights of the other branch: it loaded neither rollout 7 nor the checkpoint of this job.
    resumed = JobActor(weight=2.0, trained_samples=800, loaded_rollout=7, trains_rollout=10)
    assert teacher_weight(worker.KeptCopy(0.5, path), resumed) == 2.0
    # A file of the earlier format names no rollout, and belongs to no checkpoint.
    torch.save({"moved_at": 0, "weights": {"w": torch.full((3,), 9.0), "steps": torch.tensor([0])}}, path)
    old_file = JobActor(weight=3.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), old_file) == 3.0


@pytest.mark.integration
def test_the_kept_copy_is_a_file_beside_the_checkpoints(tmp_path) -> None:
    root = tmp_path / "scenario"
    path = worker.kept_copy_path(Namespace(save=str(root / "megatron")))
    assert path == root / "opsd-self-teacher" / "rank-0.pt"
    actor = JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0)
    assert teacher_weight(worker.KeptCopy(0.5, path), actor) == 1.0
    assert path.is_file()
    resumed = JobActor(weight=3.0, trained_samples=8, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), resumed) == 2.0
    assert worker.kept_copy_path(Namespace(save=None)) is None


@pytest.mark.integration
def test_the_whole_distribution_of_each_teacher_is_kept_with_top_k_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(top_k=0)

    fresh_worker(monkeypatch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches()
    )

    assert [rows.shape[0] for rows in run.first["distill_teacher_log_probs"]] == [2, 1, 1]
    assert "distill_teacher_topk_ids" not in run.first


@pytest.mark.integration
def test_a_batch_without_teacher_sequences_is_refused() -> None:
    actor = FakeActor()
    actor.args = Namespace()
    OpsdAlgorithm().apply_driver_options(actor.args, OpsdSettings())
    for batch in ({}, {"teacher_tokens": []}, {"teacher_tokens": None}):
        with pytest.raises(ValueError, match="teacher_tokens"):
            worker.opsd_actor_pre_train(actor, batch)
        assert "opsd_anchor_samples" not in batch


# --- the loss ----------------------------------------------------------------


@pytest.mark.property
@pytest.mark.parametrize("divergence", ["forward", "jsd", "reverse"])
@pytest.mark.parametrize(
    # Both heads need a singleton, a partial head, and a full vocabulary. Rotate the zero-weight sample.
    ("top_k", "distribution", "sample_weights"),
    [
        (1, "tail", [1.0, 0.1]),
        (4, "tail", [0.0, 0.1]),
        (11, "tail", [1.0, 0.0]),
        (1, "renormalized", [0.0, 0.1]),
        (4, "renormalized", [1.0, 0.0]),
        (11, "renormalized", [1.0, 0.1]),
    ],
)
def test_the_loss_is_the_library_loss_with_the_two_kinds_of_sample_apart(
    monkeypatch: pytest.MonkeyPatch, divergence: str, top_k: int, distribution: str, sample_weights: list[float]
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    settings = OpsdSettings(divergence=divergence, top_k=top_k, top_k_distribution=distribution)
    args, batch = top_k_loss_inputs(OpsdAlgorithm(), settings, sample_weights=sample_weights, rollout_log_probs=False)
    # The first sample is a failed attempt, the second a solved one.
    batch["opsd_anchor_samples"] = [0.0, 1.0]
    expected = loss_and_gradient(objective.distill_loss, args, batch)

    def no_library_loss(*_arguments):
        raise AssertionError("OPSD's method does not call the library's general loss")

    monkeypatch.setattr(worker, "distill_loss", no_library_loss)
    loss, metrics, gradient = loss_and_gradient(worker.opsd_loss, args, batch)

    library_metrics = {name: value for name, value in metrics.items() if name not in OPSD_METRICS}
    # The loss and the metrics are the library's bit for bit. OPSD computes the gradient of each block of rows by
    # itself and then multiplies by the weight of the row, so its last bits can differ from one backward pass.
    assert_same_loss((loss, library_metrics, expected[2]), expected)
    torch.testing.assert_close(gradient, expected[2], rtol=1e-12, atol=1e-15)
    assert set(metrics) - set(library_metrics) == set(OPSD_METRICS)
    hinted, anchor = metrics["opsd_hinted_divergence"], metrics["opsd_anchor_divergence"]
    # The two terms are the divergence of every sample, and with their weights they are the loss.
    torch.testing.assert_close(hinted + anchor, metrics["distill_divergence"])
    torch.testing.assert_close(sample_weights[0] * hinted + sample_weights[1] * anchor, loss)
    # One of the two samples is an anchor sample.
    assert metrics["opsd_anchor_share"].item() == 1.0
    assert "distill_is_weight" not in metrics
    # Independently check the gradient support, including the middle token masked by the first sample.
    assert not gradient[1].any()
    for weight, rows in zip(sample_weights, gradient.split(batch["response_lengths"]), strict=True):
        if not weight:
            assert not rows.any()


@pytest.mark.property
@pytest.mark.parametrize("block_size", [1, 2, 16])
def test_half_precision_logits_give_the_values_of_their_float32_rows(
    monkeypatch: pytest.MonkeyPatch, block_size: int
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    torch.manual_seed(0)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(), OpsdSettings(top_k=4), sample_weights=[1.0, 0.1], rollout_log_probs=False
    )
    args.log_probs_chunk_size = block_size
    base_logits = torch.randn(5, 11, dtype=torch.float32)
    bf16_logits = base_logits.to(torch.bfloat16).requires_grad_(True)
    ref_logits = bf16_logits.detach().float().requires_grad_(True)
    settings = worker.settings_from_args(args)

    values = worker.block_top_k_divergences(args, settings, batch, bf16_logits)
    torch.cat(values).sum().backward()
    ref_values = objective.top_k_divergences(settings, batch, objective.student_response_rows(args, batch, ref_logits))
    ref_masks = batch["loss_masks"]
    sum((val * mask).sum() for val, mask in zip(ref_values, ref_masks, strict=True)).backward()

    for val, ref_val, mask in zip(values, ref_values, ref_masks, strict=True):
        assert val.dtype == torch.float32
        keep = mask > 0
        torch.testing.assert_close(val[keep], ref_val[keep], rtol=1e-5, atol=1e-6)
        assert torch.count_nonzero(val[~keep]) == 0
    assert bf16_logits.grad.dtype == torch.bfloat16
    torch.testing.assert_close(bf16_logits.grad.float(), ref_logits.grad, rtol=2e-2, atol=1e-5)
    # The masked token of sample 0 (row 1) trains nothing.
    assert torch.count_nonzero(bf16_logits.grad[1]) == 0


@pytest.mark.property
@pytest.mark.parametrize("divergence", ["forward", "reverse", "jsd"])
@pytest.mark.parametrize("distribution", ["renormalized", "tail"])
@pytest.mark.parametrize(
    # Exercise every weighting rule at both temperatures. Vary the partition independently of the dense oracle.
    ("temperature", "chunk_size", "cap", "level"),
    [
        (1.0, 0, 0.0, "sequence"),
        (0.7, 2, 0.0, "sequence"),
        (1.0, 1, 2.0, "sequence"),
        (0.7, 64, 2.0, "sequence"),
        (1.0, 2, 2.0, "token"),
        (0.7, 1, 2.0, "token"),
    ],
)
def test_block_top_k_parity_and_skips_log_prob_recompute(
    monkeypatch: pytest.MonkeyPatch,
    divergence: str,
    distribution: str,
    temperature: float,
    chunk_size: int,
    cap: float,
    level: str,
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    loss_module = sys.modules["slime.backends.megatron_utils.loss"]
    original_get_responses = loss_module.get_responses

    def scaled_responses(logits, *, args, unconcat_tokens, total_lengths, response_lengths, apply_temperature=True):
        scaled = logits / float(args.rollout_temperature) if apply_temperature else logits
        return original_get_responses(
            scaled,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            apply_temperature=apply_temperature,
        )

    def forbid_log_probs(*_args, **_kwargs):
        raise AssertionError("opsd_loss must reuse sampled_log_probs instead of calling get_log_probs_and_entropy")

    monkeypatch.setattr(loss_module, "get_responses", scaled_responses)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(),
        OpsdSettings(
            top_k=4,
            divergence=divergence,
            top_k_distribution=distribution,
            importance_sampling_cap=cap,
            importance_sampling_level=level,
        ),
        sample_weights=[1.0, 0.1],
        rollout_log_probs=cap > 0,
    )
    args.rollout_temperature = temperature
    batch["opsd_anchor_samples"] = [0.0, 1.0]
    expected_loss, expected_metrics, expected_grad = loss_and_gradient(objective.distill_loss, args, batch)

    args.log_probs_chunk_size = chunk_size
    monkeypatch.setattr(loss_module, "get_log_probs_and_entropy", forbid_log_probs)
    loss, metrics, grad = loss_and_gradient(worker.opsd_loss, args, batch)

    torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-15)
    assert not grad[1].any()
    assert set(metrics) == set(expected_metrics) | set(OPSD_METRICS)
    for name, value in expected_metrics.items():
        torch.testing.assert_close(metrics[name], value, rtol=1e-12, atol=1e-15)


def _sharded_block_top_k_worker(rank: int, world: int, rendezvous_file: str) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous_file}", rank=rank, world_size=world)
    original_all_reduce = dist.all_reduce
    counts = {"all_reduce": 0}

    def counted_all_reduce(*args, **kwargs):
        counts["all_reduce"] += 1
        return original_all_reduce(*args, **kwargs)

    dist.all_reduce = counted_all_reduce
    try:
        group = dist.group.WORLD
        generator = torch.Generator().manual_seed(17)
        vocab = 16
        rows_count = 5
        logits_full = torch.randn(rows_count, vocab, generator=generator, dtype=torch.float64)
        teacher_full = torch.log_softmax(torch.randn(rows_count, vocab, generator=generator, dtype=torch.float64), -1)
        topk_vals, topk_ids = torch.topk(teacher_full, 4, dim=-1)
        sampled = torch.tensor([1, 4, 9, 12, 15], dtype=torch.long)
        teacher_sampled = teacher_full.gather(-1, sampled[:, None]).squeeze(-1)
        gather_ids = torch.cat([topk_ids, sampled[:, None]], dim=-1)
        rows = torch.arange(rows_count, dtype=torch.long)
        row_weights = torch.tensor([1.0, 0.5, 0.25, 0.75, 1.5], dtype=torch.float64)
        shard = slice(rank * vocab // world, (rank + 1) * vocab // world)

        for divergence in ("forward", "reverse", "jsd"):
            for distribution in ("renormalized", "tail"):
                ns = SimpleNamespace()
                OpsdAlgorithm().apply_driver_options(
                    ns, OpsdSettings(divergence=divergence, top_k=4, top_k_distribution=distribution)
                )
                settings = worker.settings_from_args(ns)
                use_ids = (
                    sampled[:, None] if (divergence == "reverse" and distribution == "renormalized") else gather_ids
                )
                dense = logits_full.clone().requires_grad_(True)
                dense_vals, dense_lp = worker.BlockTopKDivergence.apply(
                    dense, rows, use_ids, topk_vals, teacher_sampled, 0.8, settings, 1, None, 1, 0
                )
                (dense_vals * row_weights).sum().backward()

                local = logits_full[:, shard].clone().requires_grad_(True)
                counts["all_reduce"] = 0
                local_vals, local_lp = worker.BlockTopKDivergence.apply(
                    local, rows, use_ids, topk_vals, teacher_sampled, 0.8, settings, 1, group, world, rank
                )
                assert counts["all_reduce"] == 2, (divergence, distribution, counts)
                counts["all_reduce"] = 0
                (local_vals * row_weights).sum().backward()
                assert counts["all_reduce"] == 0, (divergence, distribution, counts)
                torch.testing.assert_close(local_vals, dense_vals.detach(), atol=1e-9, rtol=1e-9)
                torch.testing.assert_close(local_lp, dense_lp.detach(), atol=1e-9, rtol=1e-9)
                torch.testing.assert_close(local.grad, dense.grad[:, shard], atol=1e-9, rtol=1e-9)
    finally:
        dist.all_reduce = original_all_reduce
        dist.destroy_process_group()


@pytest.mark.integration
def test_sharded_block_top_k_uses_two_forward_and_zero_backward_collectives(tmp_path) -> None:
    import torch.multiprocessing as multiprocessing

    rendezvous_file = str(tmp_path / "opsd-ranks")
    multiprocessing.spawn(_sharded_block_top_k_worker, args=(2, rendezvous_file), nprocs=2, join=True)


class HalfPrecisionWrapper(torch.nn.Module):
    """Megatron's ``Float16Module`` for a test: the output is float32 unless the caller asks otherwise."""

    def forward(self, rows: torch.Tensor, fp32_output: bool = True) -> torch.Tensor:
        return rows.float() if fp32_output else rows


@pytest.mark.integration
def test_the_wrapped_model_hands_out_its_logits_in_the_dtype_of_the_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh_worker(monkeypatch)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", ModuleType("megatron.core.transformer"))
    monkeypatch.setitem(
        sys.modules, "megatron.core.transformer.module", SimpleNamespace(Float16Module=HalfPrecisionWrapper)
    )
    wrapper = HalfPrecisionWrapper()
    actor = SimpleNamespace(model=[torch.nn.Sequential(wrapper)])
    rows = torch.ones(2, 3, dtype=torch.bfloat16)
    assert wrapper(rows).dtype == torch.float32

    # A second job of the same process finds the model already set.
    worker.keep_logits_dtype(actor)
    worker.keep_logits_dtype(actor)

    assert wrapper(rows).dtype == torch.bfloat16
    assert len(worker.LOGITS_DTYPE_KEPT) == 1
    # A model that is no Megatron module, as in the CPU tests of the passes, is left as it is.
    worker.keep_logits_dtype(FakeActor())


@pytest.mark.integration
def test_score_centering_trains_with_the_library_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.train.slime_backend.objectives.score_centering import TOPK_INDICES_KEY, TOPK_LOG_PROBS_KEY

    install_cpu_batch_adapters(monkeypatch)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(),
        OpsdSettings(top_k=4, divergence="reverse", top_k_distribution="renormalized"),
        sample_weights=[1.0, 0.1],
        rollout_log_probs=True,
    )
    # The uncentered method needs the pre-train hook to mark anchors.
    with pytest.raises(RuntimeError, match="opsd_anchor_samples is missing"):
        loss_and_gradient(worker.opsd_loss, args, batch)

    # Centering uses the sampler heads and the general loss even without the OPSD marks.
    args.score_centering = True
    args.score_centering_top_k = 4
    args.score_centering_min_tail_mass = 1e-6
    batch[TOPK_INDICES_KEY] = batch["distill_teacher_topk_ids"]
    batch[TOPK_LOG_PROBS_KEY] = batch["distill_teacher_topk_log_probs"]
    batch["rollout_log_probs"] = batch["distill_teacher_sampled_log_probs"]
    expected = loss_and_gradient(objective.distill_loss, args, batch)
    actual = loss_and_gradient(worker.opsd_loss, args, batch)
    assert_same_loss(actual, expected)
    assert actual[2].isfinite().all() and actual[2].abs().sum() > 0


@pytest.mark.integration
def test_the_pass_before_a_step_sets_the_weight_of_each_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(top_k=2, anchor_weight=0.2)
    fresh_worker(monkeypatch)
    # The scores of a step's samples are 0, 1 and 0. In the first step the second sample has no hint and is
    # solved. In the second step no sample has a hint, so the two failed attempts have no target.
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, (mixed_batch(), solved_batch())
    )
    assert run.first["distill_sample_weights"] == [1.0, 0.2, 1.0]
    assert run.second["distill_sample_weights"] == [0.0, 0.2, 0.0]


@pytest.mark.integration
@pytest.mark.parametrize(("cap", "kept"), [(0.0, True), (2.0, False)])
def test_the_logits_stay_float32_for_the_importance_weights(
    monkeypatch: pytest.MonkeyPatch, cap: float, kept: bool
) -> None:
    # Slime's function of the importance weights reads the whole tensor of the logits and needs float32.
    calls: list[object] = []
    monkeypatch.setattr(worker, "keep_logits_dtype", calls.append)
    fresh_worker(monkeypatch)
    settings = OpsdSettings(top_k=2, importance_sampling_cap=cap)
    two_step_teacher_passes(monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, two_mixed_batches())
    assert bool(calls) == kept


@pytest.mark.integration
def test_empty_hinted_indices_advances_kept_copy_without_model_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpsdSettings(teacher_update_rate=0.5, top_k=2)
    fresh_worker(monkeypatch)
    swaps = 0
    original_switch = FakeActor._switch_model

    def counting_switch(self, tag: str) -> None:
        nonlocal swaps
        swaps += 1
        original_switch(self, tag)

    monkeypatch.setattr(FakeActor, "_switch_model", counting_switch)
    run = two_step_teacher_passes(
        monkeypatch, worker.opsd_actor_pre_train, OpsdAlgorithm(), settings, (solved_batch(), solved_batch())
    )
    assert run.first["opsd_anchor_samples"] == [1.0, 1.0, 1.0]
    # Only the anchor pass switches in and out (2 swaps per step, 0 swaps for the empty self-teacher).
    assert swaps == 4


@pytest.mark.integration
def test_kept_copy_zero_rate_writes_weights_once_and_skips_torch_load_on_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rank-0.pt"
    saves = 0
    original_save = torch.save

    def counting_save(*args, **kwargs):
        nonlocal saves
        saves += 1
        return original_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", counting_save)
    for job in (
        JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0),
        JobActor(weight=2.0, trained_samples=8, loaded_rollout=0, trains_rollout=1),
        JobActor(weight=3.0, trained_samples=16, loaded_rollout=1, trains_rollout=2),
    ):
        assert teacher_weight(worker.KeptCopy(0.0, path), job) == 1.0
    assert saves == 1
    assert path.with_name("rank-0.pt.meta.json").is_file()

    def forbid_load(*_args, **_kwargs):
        raise AssertionError("branch mismatch must reject using meta.json without torch.load")

    monkeypatch.setattr(torch, "load", forbid_load)
    other_branch = JobActor(weight=9.0, trained_samples=40, loaded_rollout=7, trains_rollout=8)
    assert not worker.KeptCopy(0.5, path).read_kept(other_branch.args, other_branch.training_rollout_id, 40)
    assert other_branch.model["w"][0].item() == 9.0

    # A replica rank with writes_kept=False never writes to disk.
    readonly = tmp_path / "readonly.pt"
    teacher_weight(
        worker.KeptCopy(0.5, readonly, writes_kept=False),
        JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0),
    )
    assert not readonly.exists()


@pytest.mark.integration
def test_kept_copy_warm_worker_continuation_and_retry_recovery(tmp_path: Path) -> None:
    path = tmp_path / "rank-0.pt"
    copy = worker.KeptCopy(0.5, path)
    # Job 0 trains from startup weights (rollout None) to rollout 0.
    actor = JobActor(weight=1.0, trained_samples=0, loaded_rollout=None, trains_rollout=0)
    assert teacher_weight(copy, actor) == 1.0
    # Warm worker continues rollout 1 at weight 2.0 (moved once toward 2.0 -> 1.5).
    actor.model["w"].fill_(2.0)
    actor.opt_param_scheduler.num_steps = 8
    actor.training_rollout_id = 1
    assert teacher_weight(copy, actor) == 1.5
    # New worker retries rollout 1 from held_rollout=0 with different sample count estimate: copy must NOT move again.
    retry = JobActor(weight=2.0, trained_samples=12, loaded_rollout=0, trains_rollout=1)
    assert teacher_weight(worker.KeptCopy(0.5, path), retry) == 1.5


@pytest.mark.property
@pytest.mark.parametrize("cap", [0.0, 2.0])
def test_opsd_loss_all_masked_microbatch_keeps_gradient_path(monkeypatch: pytest.MonkeyPatch, cap: float) -> None:
    install_cpu_batch_adapters(monkeypatch)
    args, batch = top_k_loss_inputs(
        OpsdAlgorithm(),
        OpsdSettings(top_k=4, divergence="reverse", top_k_distribution="tail", importance_sampling_cap=cap),
        sample_weights=[1.0, 1.0],
        rollout_log_probs=cap > 0,
    )
    batch["loss_masks"] = [torch.zeros_like(mask) for mask in batch["loss_masks"]]
    batch["opsd_anchor_samples"] = [0.0, 0.0]

    loss, _metrics, grad = loss_and_gradient(worker.opsd_loss, args, batch)

    assert loss.item() == 0.0
    assert grad is not None
    assert torch.count_nonzero(grad).item() == 0


@pytest.mark.property
@pytest.mark.parametrize("divergence", ["forward", "reverse", "jsd"])
@pytest.mark.parametrize("distribution", ["renormalized", "tail"])
def test_block_top_k_preserves_shifted_probabilities_and_gradients(divergence, distribution):
    args = SimpleNamespace()
    OpsdAlgorithm().apply_driver_options(
        args, OpsdSettings(divergence=divergence, top_k=2, top_k_distribution=distribution)
    )
    settings = worker.settings_from_args(args)
    teacher = torch.tensor([[1.0, 0.0, -1.0, -2.0]]).log_softmax(-1).expand(2, -1)
    ids = torch.tensor([[0, 1, 1], [0, 1, 3]])
    if divergence == "reverse" and distribution == "renormalized":
        ids = ids[:, -1:]
    sampled = teacher.gather(1, ids[:, -1:]).flatten()

    def evaluate(offsets):
        logits = offsets[:, None].expand(-1, 4).clone().requires_grad_()
        values, log_probs = worker.BlockTopKDivergence.apply(
            logits, torch.arange(2), ids, teacher[:, :2], sampled, 1.0, settings, 1, None, 1, 0
        )
        values.sum().backward()
        return values, log_probs, logits.grad

    expected = evaluate(torch.zeros(2))
    shifted = evaluate(torch.tensor([2**28, -(2**28)], dtype=torch.float32))
    torch.testing.assert_close(shifted, expected)
