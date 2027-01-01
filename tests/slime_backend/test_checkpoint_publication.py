"""The full-weight Slime publisher runs between save and further training, outside admission."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support.job_data import job_data_ref
from tests.support.slime_component import FakeTrainGroup, checkpoint_storage, finished
from tests.support.slime_stack import Stack, batch_for, parameters

from reef.plugins.training_backend import SaveRoot, TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.local_jobs import RESULT_FILE
from reef.train.slime_backend.checkpoints import SlimeStart, published_start
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorageError, RetentionSettings


@pytest.mark.unit
@pytest.mark.parametrize("outcome", ["success", "retry", "abandon"])
def test_a_pending_publication_pins_its_pair_but_allows_other_admissions(tmp_path, outcome):
    stack = Stack(tmp_path)
    save = SaveRoot.of_options(stack.args.save_hf, str(stack.storage.megatron_root))
    entered = Event()
    release = Event()
    seen = []

    def publish(job_id, checkpoint):
        seen.append((job_id, checkpoint))
        entered.set()
        if not release.wait(timeout=10):
            raise TimeoutError("the other admission did not finish")
        if outcome != "success" and len(seen) == 1:
            raise OSError("destination offline")

    stack.component.publish_checkpoint = publish
    try:
        job = TrainingJob("job-0", "slime", stack.start, job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
        stack.component.submit(job)
        assert entered.wait(timeout=10)
        assert stack.component.status("job-0").state == "running"
        assert seen == [("job-0", stack.component.status("job-0").checkpoints[0])]

        # The test storage charges two bytes per pair and reserves eight for a new save.
        peer = checkpoint_storage(tmp_path)
        with peer.admit(rollout_id=1) as plan:
            assert not plan["blocked"]
            FakeTrainGroup(peer.hf_template, megatron_root=peer.megatron_root).save_model(1)
            peer.complete("job-1", 1, reward=1.0)
        peer.config = RetentionSettings(max_storage_bytes=10, min_free_space_bytes=0)
        with peer.admit(rollout_id=2) as plan:
            assert plan["blocked"]
            assert "job job-0 step 2 (rollout 0)" in " ".join(plan["reasons"])
        with pytest.raises(CheckpointStorageError, match="in progress"):
            save.abandon_publication("job-0", 0, 2)
        assert (tmp_path / "hf/0/model.safetensors").read_text() == "weights-0"
        release.set()
        status = finished(stack.component, "job-0")
        if outcome != "success":
            assert status.state == "failed" and "destination offline" in status.error
            assert peer.validate_capacity()["blocked"]
            with pytest.raises(CheckpointStorageError, match="wrong owner"):
                save.abandon_publication("job-1", 0, 2)
            with pytest.raises(CheckpointStorageError, match="no matching"):
                save.abandon_publication("job-0", 0, 1)
        if outcome == "abandon":
            save.abandon_publication("job-0", 0, 2)
            with pytest.raises(CheckpointStorageError, match="already abandoned"):
                save.retry_publication("job-0", 0, 2, publish_checkpoint=publish)
        else:
            assert status.state == ("finished" if outcome == "success" else "failed")
            save.retry_publication("job-0", 0, 2, publish_checkpoint=publish)
            assert seen == [("job-0", status.checkpoints[0])] * (1 if outcome == "success" else 2)
            assert stack.component.status("job-0") == status
        assert read_json(save.checkpoint_record(0))["publication_result"] == (
            "abandoned" if outcome == "abandon" else "acknowledged"
        )
        with peer.admit(rollout_id=2) as plan:
            assert not plan["blocked"]
            assert not (tmp_path / "hf/0").exists()
            assert (tmp_path / "hf/1/model.safetensors").read_text() == "weights-1"
    finally:
        release.set()
        stack.component.close()


@pytest.mark.unit
@pytest.mark.parametrize("interval", [1, 2])
def test_a_lost_reply_replays_the_same_checkpoint_before_more_training_or_success(tmp_path, interval):
    stack = Stack(tmp_path)
    directory = stack.component.job_directory("job-0")
    job = TrainingJob(
        "job-0",
        "slime",
        stack.start,
        job_data_ref(batch_for(0)),
        {**parameters("sft"), "save_interval": interval},
        scenario="s",
    )
    destination = {}
    offered = []

    def publish(job_id, checkpoint):
        offered.append(checkpoint)
        key = (job_id, checkpoint.step)
        weights = Path(checkpoint.artifact_path) / "model.safetensors"
        if key not in destination:
            destination[key] = weights.read_bytes()
        else:
            assert destination[key] == weights.read_bytes()
        if len(offered) == 1:
            raise TimeoutError("lost publication reply")

    stack.component.publish_checkpoint = publish
    try:
        with pytest.raises(TimeoutError, match="lost publication reply"):
            stack.component.run(job, directory)
        assert stack.group.saved == [(0, True)]
    finally:
        stack.component.close()
    resumed = Stack(tmp_path, start_rollout_id=1)
    try:
        with pytest.raises(RuntimeError, match="needs a checkpoint publisher"):
            resumed.component.run(job, directory)
        assert not resumed.group.train_calls
        resumed.component.publish_checkpoint = publish
        assert resumed.component.run(job, directory)["trained_steps"] == 2
        first, *later = resumed.component.saved(directory)
        assert offered == [first, first, *later]
        assert destination == {
            ("job-0", step): f"weights-{index}".encode() for index, step in enumerate(range(interval, 3, interval))
        }
        assert resumed.group.saved == ([(1, True)] if interval == 1 else [])
    finally:
        resumed.component.close()


@pytest.mark.unit
@pytest.mark.parametrize("interruption", ["before receipt", "after receipt", "after catalog"])
@pytest.mark.parametrize("recovery", ["worker", "transfer", "mixed"])
def test_recovery_keeps_the_pin_until_the_job_records_and_offers_the_save(
    tmp_path, monkeypatch, interruption, recovery
):
    stack = Stack(tmp_path)
    job = TrainingJob("job-0", "slime", stack.start, job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
    directory = stack.component.job_directory(job.job_id)
    offered = []

    def stop(*args, **kwargs):
        raise InterruptedError(interruption)

    def publish(job_id, checkpoint):
        offered.append((job_id, checkpoint))
        if recovery == "mixed" and len(offered) == 1:
            raise TimeoutError("lost transfer reply")

    stack.component.publish_checkpoint = publish
    try:
        if interruption == "before receipt":
            monkeypatch.setattr(stack.storage, "record_saved", stop)
        elif interruption == "after receipt":
            monkeypatch.setattr(stack.storage, "complete", stop)
        else:
            monkeypatch.setattr(stack.component, "save_checkpoint", stop)
        with pytest.raises(InterruptedError, match=interruption):
            stack.component.run(job, directory)
        assert not offered
    finally:
        stack.component.close()

    storage = checkpoint_storage(tmp_path)
    storage.jobs_root = directory.parent
    save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
    if recovery == "mixed":
        with pytest.raises(TimeoutError, match="lost transfer reply"):
            save.retry_publication("job-0", 0, 2, publish_checkpoint=publish)
    if recovery == "transfer":
        storage.config = RetentionSettings(max_storage_bytes=8, min_free_space_bytes=0)
        assert not stack.component.saved(directory)
        if interruption != "after catalog":
            assert not save.checkpoint_record(0).exists()
        save.retry_publication("job-0", 0, 2, publish_checkpoint=publish)
        assert not storage.intent_path.exists() and not storage.receipt_path.exists()
        assert storage.validate_capacity()["blocked"]
        [(owner, checkpoint)] = offered
        assert (owner, checkpoint.step, checkpoint.metrics["train/loss"]) == ("job-0", 2, 0.5)
        assert SlimeStart.read(Path(checkpoint.path)) == SlimeStart(0, "sft", {"steps": 1}, None)
        assert published_start(Path(checkpoint.artifact_path)) == checkpoint.path
        assert (Path(checkpoint.artifact_path) / "model.safetensors").read_text() == "weights-0"
        assert not stack.component.saved(directory)
        assert storage.completed_record("job-0", 0)["publication_result"] == "acknowledged"
        return
    assert not storage.validate_capacity()["blocked"]
    record = storage.completed_record("job-0", 0)
    assert record["publication"]["step"] == 2 and "publication_result" not in record
    resumed = Stack(tmp_path, start_rollout_id=1, storage=storage)
    try:
        resumed.component.publish_checkpoint = publish
        resumed.component.run(job, directory)
        checkpoint = resumed.component.saved(directory)[0]
        assert offered == [("job-0", checkpoint)] * (2 if recovery == "mixed" else 1)
        assert checkpoint.metrics["train/loss"] == 0.5
        assert not resumed.group.train_calls
        assert storage.completed_record("job-0", 0)["publication_result"] == "acknowledged"
    finally:
        resumed.component.close()


@pytest.mark.unit
def test_a_terminal_result_cannot_abandon_a_complete_export_before_the_receipt(tmp_path):
    storage = checkpoint_storage(tmp_path)
    save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
    storage.jobs_root = save.job_directory("job-0").parent
    with storage.admit(rollout_id=0):
        storage.begin_save(
            "job-0",
            0,
            reward=None,
            schedule_state=None,
            publication={"step": 3, "metrics": {}, "objective": None, "algorithm_state": {}},
        )
        FakeTrainGroup(storage.hf_template, megatron_root=storage.megatron_root).save_model(0)
    write_json(save.job_directory("job-0") / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})
    assert not storage.terminal_intent_clears_tracker()
    assert not save.checkpoint_record(0).exists()
    received = []
    save.retry_publication(
        "job-0", 0, 3, publish_checkpoint=lambda owner, checkpoint: received.append((owner, checkpoint.step))
    )
    assert received == [("job-0", 3)]
    assert storage.completed_record("job-0", 0)["publication_result"] == "acknowledged"
    assert read_json(save.job_directory("job-0") / RESULT_FILE)["error"] == "cancelled"


@pytest.mark.unit
def test_cancel_during_the_second_save_leaves_the_export_retryable_without_changing_status(tmp_path, monkeypatch):
    stack = Stack(tmp_path)
    save = SaveRoot.of_options(stack.args.save_hf, str(stack.storage.megatron_root))
    save_model = stack.group.save_model
    cancelled = Event()
    offered = []

    def cancel_during_save(rollout_id, force_sync):
        save_model(rollout_id, force_sync)
        if rollout_id == 1:
            stack.component.cancel("job-0")

    def publish(job_id, checkpoint):
        offered.append(checkpoint)
        if stack.component.status(job_id).error == "cancelled":
            cancelled.set()
            raise InterruptedError("transfer cancelled")

    monkeypatch.setattr(stack.group, "save_model", cancel_during_save)
    stack.component.publish_checkpoint = publish
    try:
        stack.component.submit(
            TrainingJob(
                "job-0",
                "slime",
                stack.start,
                job_data_ref(batch_for(0)),
                {**parameters("sft"), "save_interval": 1},
                scenario="s",
            )
        )
        assert cancelled.wait(timeout=10)
    finally:
        stack.component.close()
    status = stack.component.status("job-0")
    assert status.error == "cancelled"
    assert [checkpoint.step for checkpoint in status.checkpoints] == [1]
    save.retry_publication("job-0", 1, 2, publish_checkpoint=lambda job_id, checkpoint: offered.append(checkpoint))
    assert [checkpoint.step for checkpoint in offered] == [1, 2, 2]
    assert offered[-1] == offered[-2]
    assert stack.component.status("job-0") == status
    assert read_json(save.checkpoint_record(1))["publication_result"] == "acknowledged"


@pytest.mark.unit
@pytest.mark.parametrize("with_receipt", [False, True])
def test_direct_abandonment_only_reconciles_the_matching_save(tmp_path, monkeypatch, with_receipt):
    storage = checkpoint_storage(tmp_path)
    save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))

    def stop(*args, **kwargs):
        raise InterruptedError("before catalog")

    with storage.admit(rollout_id=0):
        storage.begin_save(
            "job-0",
            0,
            reward=None,
            schedule_state=None,
            publication={"step": 3, "metrics": {}, "objective": None, "algorithm_state": {}},
        )
        FakeTrainGroup(storage.hf_template, megatron_root=storage.megatron_root).save_model(0)
        if with_receipt:
            monkeypatch.setattr(storage, "complete", stop)
            with pytest.raises(InterruptedError, match="before catalog"):
                storage.record_saved("job-0", 0, reward=None, schedule_state=None)
    before = (read_json(storage.intent_path), read_json(storage.receipt_path))
    for args in (("another", 0, 3), ("job-0", 1, 3), ("job-0", 0, 4)):
        with pytest.raises(CheckpointStorageError, match="no matching publication"):
            save.abandon_publication(*args)
        assert (read_json(storage.intent_path), read_json(storage.receipt_path)) == before
        assert not save.checkpoint_record(0).exists()
    save.abandon_publication("job-0", 0, 3)
    assert storage.completed_record("job-0", 0)["publication_result"] == "abandoned"
    assert not storage.intent_path.exists() and not storage.receipt_path.exists()
