"""The full-weight Slime publisher runs between save and further training, outside admission."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.plugins.training_backend import SaveRoot, TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState
from reef.train.local_jobs import CHECKPOINTS_FILE, RESULT_FILE
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    ROOT_ID_FILE,
    START_STATE,
    SlimeStart,
    published_start,
    write_published_start,
)
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    HF_COMPLETE_MARKER,
    CheckpointStorageError,
)
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from tests.support.job_data import job_data_ref
from tests.support.slime_component import FakeTrainGroup, checkpoint_storage, finished
from tests.support.slime_stack import Stack, batch_for, parameters


@pytest.mark.integration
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
            assert not peer.pair_paths(0)[1].exists()
            assert peer.pair_paths(1)[1].is_dir()
            assert (tmp_path / "hf/1/model.safetensors").read_text() == "weights-1"
    finally:
        release.set()
        stack.component.close()


@pytest.mark.integration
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
        # Reopening the same job again must never repeat an acknowledged transfer.
        assert resumed.component.run(job, directory)["trained_steps"] == 2
        assert offered == [first, first, *later]
        assert resumed.group.saved == ([(1, True)] if interval == 1 else [])
    finally:
        resumed.component.close()


def interrupt_save(monkeypatch, stack, interruption):
    owner, method = {
        "before receipt": (stack.storage, "record_saved"),
        "after receipt": (stack.storage, "complete"),
        "after catalog": (stack.component, "save_checkpoint"),
        "before acknowledgment": (stack.component, "publish_checkpoint"),
    }[interruption]

    def stop(*args, **kwargs):
        raise InterruptedError(interruption)

    monkeypatch.setattr(owner, method, stop)


def interrupted_retry(tmp_path, monkeypatch, recorded, publish):
    stack = Stack(tmp_path)
    save = SaveRoot.of_options(stack.args.save_hf, str(stack.storage.megatron_root))
    stack.component.publish_checkpoint = publish
    interruption = "before acknowledgment" if recorded else "after catalog"
    interrupt_save(monkeypatch, stack, interruption)
    try:
        job = TrainingJob("job-0", "slime", stack.start, job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
        stack.component.submit(job)
        status = finished(stack.component, job.job_id)
        assert status.state == "failed" and interruption in status.error
        assert bool(status.checkpoints) == recorded
    finally:
        stack.component.close()
    return stack, save, job, status


# CI checks the twelve named paths independently, even if optional dependencies are missing.
@pytest.mark.property
@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "missing"])
@pytest.mark.parametrize("change", ["unchanged", "algorithm", "type", "objective", "schedule", "symlink"])
@settings(deadline=None, max_examples=3)
@given(
    later=st.lists(
        st.one_of(
            st.integers(2, 10**6), st.booleans(), st.just(1.0), st.sampled_from(["schedule", "symlink", "objective"])
        ),
        min_size=0,
        max_size=4,
    )
)
@example(later=[])
@example(later=["schedule", "symlink", "objective"])
@example(later=[True, 1.0])
def test_retry_checks_the_saved_start_with_or_without_a_job_entry(recorded, change, later):
    first = {"algorithm": 99, "type": True}.get(change, change)
    changes = later if change == "unchanged" else [first, *later]
    offered = []

    def publish(owner, checkpoint):
        offered.append((owner, checkpoint.step, SlimeStart.read(Path(checkpoint.path))))

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        stack, save, job, status = interrupted_retry(Path(directory), patch, recorded, publish)
        record = read_json(save.checkpoint_record(0))
        start = save.rollout_start(0)
        original = SlimeStart.read(start)
        assert original == SlimeStart(0, "sft", {"steps": 1}, None)
        assert "publication_result" not in record
        for index, change in enumerate(changes):
            if change == "symlink":
                state = start / START_STATE
                state.symlink_to(state.rename(Path(directory) / f"backup-{index}.json"))
            elif change == "schedule":
                replace(original, schedule_state=LearningRateScheduleState(LearningRateSchedule("other", 0.1))).write(
                    start
                )
            elif change == "objective":
                replace(original, objective="other").write(start)
            else:
                replace(original, algorithm_state={"steps": change}).write(start)
            with pytest.raises(ValueError, match=r"unsafe checkpoint start|saved start disagrees"):
                save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
            assert not offered
            assert read_json(save.checkpoint_record(0)) == record
            assert stack.component.status(job.job_id) == status
            original.write(start)
            assert SlimeStart.read(start) == original
            assert not (start / START_STATE).is_symlink()

        save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
        save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
        assert offered == [(job.job_id, 2, original)]
        assert read_json(save.checkpoint_record(0)) == {**record, "publication_result": "acknowledged"}
        assert stack.component.status(job.job_id) == status


@pytest.mark.integration
@pytest.mark.parametrize("interruption", ["before receipt", "after receipt", "after catalog"])
@pytest.mark.parametrize("recovery", ["worker", "transfer", "mixed"])
def test_recovery_keeps_the_pin_until_the_job_records_and_offers_the_save(
    tmp_path, monkeypatch, interruption, recovery
):
    stack = Stack(tmp_path)
    job = TrainingJob("job-0", "slime", stack.start, job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
    directory = stack.component.job_directory(job.job_id)
    offered = []

    def publish(job_id, checkpoint):
        offered.append((job_id, checkpoint))
        if recovery == "mixed" and len(offered) == 1:
            raise TimeoutError("lost transfer reply")

    stack.component.publish_checkpoint = publish
    try:
        interrupt_save(monkeypatch, stack, interruption)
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
        (checkpoint,) = resumed.component.saved(directory)
        assert SlimeStart.read(Path(checkpoint.path)) == SlimeStart(0, "sft", {"steps": 1}, None)
        assert published_start(Path(checkpoint.artifact_path)) == checkpoint.path
        assert offered == [("job-0", checkpoint)] * (2 if recovery == "mixed" else 1)
        assert checkpoint.metrics["train/loss"] == 0.5
        assert not resumed.group.train_calls
        assert storage.completed_record("job-0", 0)["publication_result"] == "acknowledged"
    finally:
        resumed.component.close()


@contextmanager
def exporting_pair(tmp_path):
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
        assert storage.intent_path.exists()
        yield storage, save


@pytest.mark.integration
@pytest.mark.parametrize("conflicting_link", [False, True])
def test_a_terminal_result_cannot_abandon_a_complete_export_before_the_receipt(tmp_path, conflicting_link):
    with exporting_pair(tmp_path) as (storage, save):
        assert not storage.receipt_path.exists()
    write_json(save.job_directory("job-0") / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})
    assert not storage.terminal_intent_clears_tracker()
    assert not save.checkpoint_record(0).exists()
    received = []

    def publish(owner, checkpoint):
        received.append((owner, checkpoint.step))

    export = storage.pair_paths(0)[0]
    start = save.rollout_start(0)
    if conflicting_link:
        other = save.rollout_start(1)
        write_published_start(export, other)
        with pytest.raises(ValueError, match="no matching saved checkpoint"):
            save.retry_publication("job-0", 0, 3, publish_checkpoint=publish)
        assert received == []
        assert not (start / START_STATE).exists()
        assert published_start(export) == str(other)
        assert "publication_result" not in storage.completed_record("job-0", 0)
        write_published_start(export, start)

    save.retry_publication("job-0", 0, 3, publish_checkpoint=publish)
    assert received == [("job-0", 3)]
    assert not storage.intent_path.exists() and not storage.receipt_path.exists()
    assert published_start(export) == str(start)
    assert SlimeStart.read(start) == SlimeStart(0, None, {}, None)
    assert storage.completed_record("job-0", 0)["publication_result"] == "acknowledged"
    assert read_json(save.job_directory("job-0") / RESULT_FILE)["error"] == "cancelled"


@pytest.mark.integration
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
    assert read_json(save.checkpoint_record(0))["publication_result"] == "acknowledged"
    assert SlimeStart.read(Path(offered[-1].path)).rollout_id == 1
    assert read_json(save.checkpoint_record(1))["publication_result"] == "acknowledged"


@pytest.mark.integration
@pytest.mark.parametrize("with_receipt", [False, True])
def test_direct_abandonment_only_reconciles_the_matching_save(tmp_path, monkeypatch, with_receipt):
    def stop(*args, **kwargs):
        raise InterruptedError("before catalog")

    with exporting_pair(tmp_path) as (storage, save):
        if with_receipt:
            monkeypatch.setattr(storage, "complete", stop)
            with pytest.raises(InterruptedError, match="before catalog"):
                storage.record_saved("job-0", 0, reward=None, schedule_state=None)
    assert storage.receipt_path.exists() is with_receipt
    before = (read_json(storage.intent_path), read_json(storage.receipt_path))
    for args in (("another", 0, 3), ("job-0", 1, 3), ("job-0", 0, 4)):
        with pytest.raises(CheckpointStorageError, match="no matching publication"):
            save.abandon_publication(*args)
        assert (read_json(storage.intent_path), read_json(storage.receipt_path)) == before
        assert not save.checkpoint_record(0).exists()
    save.abandon_publication("job-0", 0, 3)
    assert storage.completed_record("job-0", 0)["publication_result"] == "abandoned"
    assert not storage.intent_path.exists() and not storage.receipt_path.exists()


@pytest.mark.integration
def test_an_earlier_step_cannot_claim_the_same_start_or_export(tmp_path, monkeypatch):
    _, save, job, _ = interrupted_retry(tmp_path, monkeypatch, True, None)
    entries = save.job_directory(job.job_id) / CHECKPOINTS_FILE
    original = entries.read_bytes()
    pending = save.checkpoint_record(0).read_bytes()
    changed = read_json(entries)
    changed["checkpoints"][0]["step"] = 1
    write_json(entries, changed)
    offered = []

    def publish(owner, checkpoint):
        offered.append(checkpoint.step)

    with pytest.raises(ValueError, match="no matching saved checkpoint"):
        save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
    assert not offered
    assert save.checkpoint_record(0).read_bytes() == pending
    assert "publication_result" not in read_json(save.checkpoint_record(0))
    entries.write_bytes(original)
    save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
    assert offered == [2]
    assert read_json(save.checkpoint_record(0))["publication_result"] == "acknowledged"


@pytest.mark.integration
@pytest.mark.parametrize("change", ["state", "link", "relative", "record", "marker", "samples"])
def test_a_change_during_transfer_keeps_the_export_pending(tmp_path, monkeypatch, change):
    stack, save, job, status = interrupted_retry(tmp_path, monkeypatch, True, None)
    start = save.rollout_start(0)
    export = Path(status.checkpoints[0].artifact_path)
    record = save.checkpoint_record(0)
    target = {
        "state": start / START_STATE,
        "link": export / PUBLISHED_START,
        "relative": export / PUBLISHED_START,
        "record": record,
        "marker": export / HF_COMPLETE_MARKER,
        "samples": save.megatron_checkpoint(0) / "reef_scheduler_samples.txt",
    }[change]
    original = target.read_bytes() if target.exists() else None

    attempts = []

    def publish(owner, checkpoint):
        attempts.append((owner, checkpoint))
        if change == "state":
            replace(SlimeStart.read(start), algorithm_state={"steps": True}).write(start)
        elif change == "link":
            write_published_start(export, save.rollout_start(1))
        elif change == "relative":
            changed = read_json(target)
            changed["relative_start"] = save.rollout_start(1).relative_to(save.root).as_posix()
            write_json(target, changed)
        elif change == "record":
            changed = read_json(record)
            changed["publication"]["algorithm_state"]["steps"] = 1.0
            write_json(record, changed)
        elif change == "marker":
            target.unlink()
        else:
            target.write_text("99")

    with pytest.raises((ValueError, CheckpointStorageError)):
        save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
    assert "publication_result" not in read_json(record)
    if original is None:
        target.unlink()
    else:
        target.write_bytes(original)
    save.retry_publication(
        job.job_id, 0, 2, publish_checkpoint=lambda owner, checkpoint: attempts.append((owner, checkpoint))
    )
    assert attempts == [(job.job_id, status.checkpoints[0])] * 2
    assert read_json(record)["publication_result"] == "acknowledged"
    assert stack.component.status(job.job_id) == status


def interrupt_worker(root, monkeypatch, publish, interruption, *, cataloged=False):
    # Direct workers can restart after interruption. A submitted job already has a terminal result.
    stack = Stack(root)
    save = SaveRoot.of_options(stack.args.save_hf, str(stack.storage.megatron_root))
    job = TrainingJob("job-0", "slime", stack.start, job_data_ref(batch_for(0)), parameters("sft"), scenario="s")
    stack.component.publish_checkpoint = publish
    try:
        if interruption == "before receipt cleanup":
            complete = stack.storage.complete

            def interrupt(*args, **kwargs):
                if cataloged:
                    complete(*args, **kwargs)
                raise InterruptedError(interruption)

            monkeypatch.setattr(stack.storage, "complete", interrupt)
        else:
            interrupt_save(monkeypatch, stack, interruption)
        with pytest.raises(InterruptedError, match=interruption):
            stack.component.run(job, save.job_directory(job.job_id))
        assert stack.group.saved == [(0, True)]
        assert not (save.job_directory(job.job_id) / RESULT_FILE).exists()
    finally:
        stack.component.close()
    return stack, save, job


@pytest.mark.integration
@pytest.mark.parametrize("change", ["state", "link", "journal"])
def test_worker_recovery_preserves_the_start_and_record_after_a_transfer_retry_fails(tmp_path, monkeypatch, change):
    offered = []

    def publish(owner, checkpoint):
        offered.append(checkpoint.step)

    stack, save, job = interrupt_worker(tmp_path, monkeypatch, publish, "after catalog")
    start = save.rollout_start(0)
    export = stack.storage.pair_paths(0)[0]
    record = save.checkpoint_record(0)
    paths = (start / START_STATE, export / PUBLISHED_START, record)
    valid = [path.read_bytes() for path in paths]
    if change == "state":
        replace(SlimeStart.read(start), algorithm_state={"steps": True}).write(start)
    elif change == "link":
        write_published_start(export, save.rollout_start(1))
    else:
        changed = read_json(record)
        changed["publication"]["algorithm_state"]["steps"] = 1.0
        write_json(record, changed)
    before = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError):
        save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
    resumed = Stack(tmp_path, start_rollout_id=1)
    try:
        resumed.component.publish_checkpoint = publish
        with pytest.raises(ValueError):
            resumed.component.run(job, save.job_directory(job.job_id))
        assert [path.read_bytes() for path in paths] == before
        assert not resumed.component.saved(save.job_directory(job.job_id))
        assert not resumed.group.train_calls and not offered
        for path, content in zip(paths, valid, strict=True):
            path.write_bytes(content)
        resumed.component.run(job, save.job_directory(job.job_id))
        assert not resumed.group.train_calls and offered == [2]
        assert read_json(record)["publication_result"] == "acknowledged"
    finally:
        resumed.component.close()


@pytest.mark.integration
@pytest.mark.parametrize("recovery", ["pending", "acknowledged", "recorded", "legacy", "foreign"])
def test_recovery_on_another_mount_uses_the_same_root_and_rollout(tmp_path, monkeypatch, recovery):
    original = tmp_path / "first"
    relocated = tmp_path / "second"
    offered = []

    def publish(owner, checkpoint):
        offered.append(checkpoint.step)

    interruption = "before acknowledgment" if recovery == "recorded" else "after catalog"
    stack, save, job = interrupt_worker(original, monkeypatch, publish, interruption)
    if recovery == "legacy":
        marker = stack.storage.pair_paths(0)[0] / HF_COMPLETE_MARKER
        payload = read_json(marker)
        payload.pop("root_id")
        write_json(marker, payload)
    if recovery == "acknowledged":
        save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
    original.rename(relocated)
    resumed = Stack(relocated, start_rollout_id=1)
    try:
        directory = resumed.component.job_directory(job.job_id)
        resumed.component.publish_checkpoint = publish
        job = replace(job, start=resumed.component.base_start)
        if recovery == "foreign":
            link = resumed.storage.pair_paths(0)[0] / PUBLISHED_START
            write_json(link, {**read_json(link), "root_id": "different"})
            with pytest.raises((ValueError, CheckpointStorageError)):
                resumed.component.run(job, directory)
            assert not offered and not resumed.component.saved(directory)
            return
        resumed.component.run(job, directory)
        assert offered == [2]
        assert not resumed.group.train_calls
        (checkpoint,) = resumed.component.saved(directory)
        assert checkpoint.path == resumed.start
        assert Path(checkpoint.artifact_path) == resumed.storage.pair_paths(0)[0]
        assert (Path(checkpoint.artifact_path) / "model.safetensors").read_text() == "weights-0"
        assert resumed.storage.completed_record(job.job_id, 0)["publication_result"] == "acknowledged"
    finally:
        resumed.component.close()


@pytest.mark.integration
@pytest.mark.parametrize("cataloged", [False, True])
@pytest.mark.parametrize("recovery", ["worker", "transfer", "foreign", "wrong_path", "legacy_link", "abandon"])
def test_a_relocated_receipt_keeps_the_export_bound_to_its_save_root(tmp_path, monkeypatch, cataloged, recovery):
    original = tmp_path / "first"
    relocated = tmp_path / "second"
    offered = []

    def publish(owner, checkpoint):
        assert owner == "job-0" and Path(checkpoint.path).is_relative_to(relocated)
        assert (Path(checkpoint.artifact_path) / "model.safetensors").read_text() == "weights-0"
        offered.append(checkpoint.step)

    stack, original_save, job = interrupt_worker(
        original, monkeypatch, publish, "before receipt cleanup", cataloged=cataloged
    )
    assert original_save.checkpoint_record(0).exists() is cataloged
    if recovery == "legacy_link":
        export = stack.storage.pair_paths(0)[0]
        marker = export / HF_COMPLETE_MARKER
        payload = read_json(marker)
        payload.pop("root_id")
        write_json(marker, payload)
        start = original / "reef-starts" / "rollout_0"
        write_published_start(
            export,
            start,
            root_id=read_json(original / ROOT_ID_FILE)["root_id"],
            relative_start=start.relative_to(original).as_posix(),
        )
    original.rename(relocated)
    storage = checkpoint_storage(relocated)
    save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
    assert storage.receipt_path.exists()
    if recovery == "abandon":
        (storage.pair_paths(0)[0] / HF_COMPLETE_MARKER).unlink()
        with pytest.raises(CheckpointStorageError, match="incomplete"):
            save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
        for owner, step in (("other", 2), (job.job_id, 3)):
            with pytest.raises(CheckpointStorageError, match=r"no matching publication|wrong owner"):
                save.abandon_publication(owner, 0, step)
        assert storage.receipt_path.exists() and storage.intent_path.exists() and not offered
        save.abandon_publication(job.job_id, 0, 2)
        assert not storage.validate_capacity()["blocked"]
        assert storage.completed_record(job.job_id, 0)["publication_result"] == "abandoned"
        assert not storage.receipt_path.exists() and not storage.intent_path.exists()
        return
    if recovery in {"foreign", "wrong_path"}:
        if recovery == "foreign":
            write_json(relocated / ROOT_ID_FILE, {"root_id": "foreign"})
        else:
            marker = storage.pair_paths(0)[0] / HF_COMPLETE_MARKER
            write_json(marker, {**read_json(marker), "directory": str(original / "hf" / "1")})
        with pytest.raises(CheckpointStorageError, match="incomplete"):
            save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
        assert storage.receipt_path.exists() and storage.intent_path.exists() and not offered
        return
    if recovery == "worker":
        assert not storage.validate_capacity()["blocked"]
        resumed = Stack(relocated, start_rollout_id=1, storage=storage)
        try:
            resumed.component.publish_checkpoint = publish
            resumed.component.run(replace(job, start=resumed.component.base_start), save.job_directory(job.job_id))
            assert not resumed.group.train_calls
        finally:
            resumed.component.close()
    else:
        save.retry_publication(job.job_id, 0, 2, publish_checkpoint=publish)
    assert offered == [2]
    assert storage.completed_record(job.job_id, 0)["publication_result"] == "acknowledged"
    assert not storage.intent_path.exists() and not storage.receipt_path.exists()


@pytest.mark.integration
def test_legacy_link_repair_and_writer_mount_recovery_publish_once_across_reopens(tmp_path, monkeypatch):
    legacy_dir = tmp_path / "legacy"
    stack, save, job, _ = interrupted_retry(legacy_dir, monkeypatch, False, lambda *_: None)
    (save.root / ROOT_ID_FILE).unlink()
    export = stack.storage.pair_paths(0)[0]
    (export / PUBLISHED_START).unlink(missing_ok=True)
    (save.rollout_start(0) / START_STATE).unlink(missing_ok=True)
    marker = export / HF_COMPLETE_MARKER
    payload = read_json(marker)
    payload.pop("root_id", None)
    write_json(marker, payload)
    assert not (save.root / ROOT_ID_FILE).exists()
    assert not (export / PUBLISHED_START).exists()

    offered = []
    save.retry_publication(job.job_id, 0, 2, publish_checkpoint=lambda owner, cp: offered.append(cp.step))
    assert offered == [2]
    root_id = read_json(save.root / ROOT_ID_FILE)["root_id"]
    note = read_json(export / PUBLISHED_START)
    assert note["root_id"] == root_id and note["relative_start"] == "reef-starts/rollout_0"

    reopened = SaveRoot.of_options(stack.args.save_hf, str(stack.storage.megatron_root))
    reopened.retry_publication(job.job_id, 0, 2, publish_checkpoint=lambda owner, cp: offered.append(cp.step))
    assert offered == [2]
    assert read_json(export / PUBLISHED_START) == note
    assert read_json(save.root / ROOT_ID_FILE)["root_id"] == root_id

    bound_dir = tmp_path / "bound"
    bound_stack, bound_save, bound_job, _ = interrupted_retry(bound_dir, monkeypatch, True, lambda *_: None)
    bound_export = bound_stack.storage.pair_paths(0)[0]
    link = bound_export / PUBLISHED_START
    original_link = read_json(link)
    bound_root_id = read_json(bound_save.root / ROOT_ID_FILE)["root_id"]
    write_json(
        link,
        {
            "start": "/wrong-mount/reef-starts/rollout_0",
            "root_id": bound_root_id,
            "relative_start": "reef-starts/rollout_0",
        },
    )
    bound_offered = []
    with pytest.raises(CheckpointStorageError, match="incomplete checkpoint export"):
        bound_save.retry_publication(
            bound_job.job_id, 0, 2, publish_checkpoint=lambda owner, cp: bound_offered.append(cp.step)
        )
    assert not bound_offered
    assert "publication_result" not in read_json(bound_save.checkpoint_record(0))

    write_json(link, original_link)
    for _ in range(2):
        fresh = SaveRoot.of_options(bound_stack.args.save_hf, str(bound_stack.storage.megatron_root))
        fresh.retry_publication(
            bound_job.job_id, 0, 2, publish_checkpoint=lambda owner, cp: bound_offered.append(cp.step)
        )
        assert bound_offered == [2]
        assert read_json(fresh.checkpoint_record(0))["publication_result"] == "acknowledged"
