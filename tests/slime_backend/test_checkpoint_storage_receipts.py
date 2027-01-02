"""Preflight of checkpoint storage, and replay of the receipts that save scheduler progress."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.storage import durable_files as durable_io
from reef.train.slime_backend.reef_adapters import preflight
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
from reef.train.slime_backend.reef_adapters.training_job import checkpoint_files
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import CheckpointStorageError
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from reef.train.slime_backend.single_job import SaveRoot
from tests.support.checkpoint_storage import (
    Usage,
    complete_save,
    complete_with_critic,
    completed_storage,
    logical_bytes,
    new_storage,
    write_bytes,
)


def slime_args(tmp_path: Path, **values) -> SlimeArguments:
    root = tmp_path / "checkpoints"
    return SlimeArguments(
        **{
            "save_hf": str(root / "hf" / "{rollout_id}"),
            "save": str(root / "megatron"),
            "use_critic": False,
            "critic_save": None,
            "hf_checkpoint": None,
            "load": None,
            "megatron_lora_rank": 0,
            "critic_save_interval": 1,
            **values,
        }
    )


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    free_bytes=st.sampled_from([0, 1 << 30]),
    no_save_optim=st.booleans(),
    critic=st.booleans(),
    interval=st.integers(1, 6),
)
@example(free_bytes=0, no_save_optim=False, critic=True, interval=1)
@example(free_bytes=1 << 30, no_save_optim=False, critic=True, interval=1)
@example(free_bytes=1 << 30, no_save_optim=False, critic=False, interval=1)
@example(free_bytes=1 << 30, no_save_optim=True, critic=False, interval=1)
def test_preflight_pins_resolved_paths_and_records_the_worker_optimizer_policy(
    free_bytes, no_save_optim, critic, interval
):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory).resolve()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(
            preflight,
            "CheckpointStorage",
            partial(CheckpointStorage, disk_usage=lambda path: Usage(1 << 30, (1 << 30) - free_bytes, free_bytes)),
        )
        write_bytes(tmp_path / "source-hf", 10)
        args = slime_args(
            tmp_path,
            save="checkpoints/megatron",
            save_hf="~/checkpoints/hf/{rollout_id}",
            use_critic=critic,
            no_save_optim=no_save_optim,
            critic_save_interval=interval,
            hf_checkpoint=str(tmp_path / "source-hf"),
        )
        if free_bytes == 0:
            with pytest.raises(RuntimeError, match="filesystem free-space floor"):
                prepare_checkpoint_storage(args, RetentionSettings())
            return
        storage = prepare_checkpoint_storage(args, RetentionSettings())
        assert args.save == str(storage.megatron_root) == str(tmp_path / "checkpoints" / "megatron")
        assert args.save_hf == storage.hf_template == str(tmp_path / "checkpoints" / "hf" / "{rollout_id}")
        # A critic without --critic-save keeps its weights beside the policy's, so a restart resumes them.
        if critic:
            assert args.critic_save == str(storage.critic_root) == f"{args.save}-critic"
            complete_with_critic(storage, 0, critic_bytes=10 if interval == 1 else None)
        else:
            complete_save(storage, 0)
        assert checkpoint_files.checkpoint_has_optimizer_state(storage.megatron_root, 0) is (not no_save_optim)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(size=st.integers(1, 512), critic=st.booleans())
@example(size=10, critic=False)
def test_model_free_preflight_pins_paths_and_defers_reservation_until_the_model_exists(size, critic):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        args = slime_args(tmp_path, use_critic=critic)
        with pytest.raises(ValueError, match="cannot estimate one paired checkpoint"):
            prepare_checkpoint_storage(args, RetentionSettings())
        storage = prepare_checkpoint_storage(args, RetentionSettings(), check_capacity=False)
        assert args.save == str(storage.megatron_root) == str(tmp_path / "checkpoints" / "megatron")
        model = tmp_path / "source-hf"
        write_bytes(model, size)
        args.hf_checkpoint = str(model)
        checked = prepare_checkpoint_storage(args, RetentionSettings())
        assert checked.megatron_root == storage.megatron_root
        assert checked.validate_capacity()["reservation_bytes"] > 0


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(size=st.integers(1, 100), name=st.text("abcxyz", min_size=1, max_size=10))
@example(size=20, name="operator-copy")
def test_an_unowned_export_blocks_driver_start_without_deleting_the_existing_pair(size, name):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = new_storage(tmp_path)
        complete_save(storage, 0)
        unknown = storage.hf_root / name
        write_bytes(unknown, size)
        args = slime_args(tmp_path, save_hf=storage.hf_template, save=str(storage.megatron_root))
        with pytest.raises(RuntimeError, match=rf"checkpoint storage preflight blocked Slime's start: .*{name}"):
            prepare_checkpoint_storage(args, RetentionSettings())
        assert (unknown / "data").read_bytes() == b"x" * size
        assert all(path.exists() for path in storage.pair_paths(0))


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    corruption=st.sampled_from(["missing", "other count", "other critic"]),
    actor_count=st.integers(0, 100),
    delta=st.integers(1, 100),
)
@example(corruption="missing", actor_count=0, delta=49)
@example(corruption="other count", actor_count=0, delta=49)
@example(corruption="other critic", actor_count=0, delta=49)
def test_scheduler_restore_requires_the_published_count_of_each_distinct_role(corruption, actor_count, delta):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        from types import SimpleNamespace

        from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import restore_scheduler_progress

        storage = new_storage(tmp_path, critic=True, saves_optimizer=False)
        hf, actor, critic = storage.required_assets(3)
        for path in (hf, actor, critic):
            write_bytes(path, 10)
        critic_count = actor_count + delta
        (actor / "reef_scheduler_samples.txt").write_text(f"{actor_count}\n")
        (critic / "reef_scheduler_samples.txt").write_text(f"{critic_count}\n")
        storage.complete("job", 3, reward=None)
        for path, count in [(actor, actor_count), (critic, critic_count)]:
            args = SlimeArguments(
                load=str(path.parent), no_load_optim=True, finetune=False, ckpt_step=3, rollout_batch_size=16
            )
            increments = []
            scheduler = SimpleNamespace(num_steps=0, step=lambda increment, log=increments: log.append(increment))
            assert restore_scheduler_progress(args, 4, scheduler) == count
            assert increments == ([count] if count else [])

        path = critic if corruption == "other critic" else actor
        record = path / "reef_scheduler_samples.txt"
        if corruption == "missing":
            record.unlink()
        else:
            record.write_text(str(actor_count if path == critic else critic_count))
        args.load = str(path.parent)
        increments.clear()
        with pytest.raises(ValueError, match="scheduler"):
            restore_scheduler_progress(args, 4, scheduler)
        assert not increments
        with pytest.raises(ValueError, match="scheduler"):
            storage.complete("job", 3, reward=None)
        expected = critic_count if path == critic else actor_count
        record.write_text(str(expected))
        assert restore_scheduler_progress(args, 4, scheduler) == expected
        assert increments == ([expected] if expected else [])


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    retry_samples=st.one_of(st.none(), st.integers(0, 100)), previous=st.integers(1, 100), attempts=st.integers(1, 4)
)
@example(retry_samples=None, previous=16, attempts=1)
@example(retry_samples=0, previous=16, attempts=1)
def test_only_successfully_committed_scheduler_samples_survive_repeated_native_save_failures(
    retry_samples, previous, attempts
):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

        storage = completed_storage(tmp_path, [None], saves_optimizer=False)
        root = storage.megatron_root
        for attempt in range(attempts):
            with storage.admit(rollout_id=1):
                save_scheduler_progress(root, 1, previous + attempt)
            assert not storage.check_rollout_owner("job", 1)
        with storage.admit(rollout_id=1) as plan:
            assert not plan["blocked"]
            # Some writers, including stateless Adam, do not stage a scheduler count.
            if retry_samples is not None:
                save_scheduler_progress(root, 1, retry_samples)
            hf, iteration = storage.pair_paths(1)
            write_bytes(hf, 10)
            write_bytes(iteration, 10)
            if retry_samples is not None:
                with pytest.raises(ValueError, match="tracker"):
                    storage.complete("job", 1, reward=None)
                assert not storage.check_rollout_owner("job", 1)
            (root / checkpoint_files.MEGATRON_TRACKER).write_text("1")
            # A fresh worker can load the native save before the driver records its completion.
            assert checkpoint_files.saved_progress(root, 1) == (retry_samples, {})
            storage.complete("job", 1, reward=None)
            assert storage.check_rollout_owner("job", 1)
            assert checkpoint_files.saved_progress(root, 1)[0] == retry_samples
        assert not storage.validate_capacity()["blocked"]


@pytest.mark.integration
def test_receipt_replay_preserves_a_legacy_record_without_scheduler_metadata(tmp_path, monkeypatch):
    storage = new_storage(tmp_path)
    complete = storage.complete

    def publish_legacy(*args, **kwargs):
        complete(*args, **kwargs)
        path = storage._record_path(0)
        record = durable_io.read_json(path)
        record.pop("scheduler_samples")
        record.pop("schedule_state")
        durable_io.write_json(path, record)
        raise InterruptedError("before receipt cleanup")

    with storage.admit(rollout_id=0):
        for asset in storage.required_assets(0):
            write_bytes(asset, 10)
        (storage.megatron_root / checkpoint_files.MEGATRON_TRACKER).write_text("0")
        monkeypatch.setattr(storage, "complete", publish_legacy)
        with pytest.raises(InterruptedError, match="receipt cleanup"):
            storage.record_saved("job", 0, reward=1.0, schedule_state=None)

    original = storage._record_path(0).read_bytes()
    assert not new_storage(tmp_path).validate_capacity()["blocked"]
    assert not storage.receipt_path.exists()
    assert storage._record_path(0).read_bytes() == original


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(critic=st.booleans(), count=st.integers(0, 10**6))
@example(critic=True, count=0)
@example(critic=False, count=0)
def test_publication_rejects_a_count_added_to_a_checkpoint_saved_without_progress(critic, count):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        storage = new_storage(root, critic=True)
        publication = {"step": 2, "metrics": {}, "objective": "sft", "algorithm_state": {"steps": 1}}
        with storage.admit(rollout_id=0):
            storage.begin_save("job", 0, reward=None, schedule_state=None, publication=publication)
            hf, actor, value = storage.required_assets(0)
            write_bytes(hf, 10)
            checkpoint_files.write_hf_export_marker(hf, 0)
            for path in (actor, value):
                write_bytes(path, 10)
                (path.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0")
            storage.record_saved("job", 0, reward=None, schedule_state=None)

        # A retry knows only the export template and actor root. The catalog must identify the critic.
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        record = storage.completed_record("job", 0)
        assert record["scheduler_samples"] == {} and record["schedule_state"] is None
        count_path = (value if critic else actor) / checkpoint_files.SCHEDULER_SAMPLES
        offered = []

        def publish(owner, checkpoint):
            offered.append((owner, checkpoint.step))

        def add_count(owner, checkpoint):
            publish(owner, checkpoint)
            count_path.write_text(str(count))

        with pytest.raises(ValueError, match="scheduler"):
            save.retry_publication("job", 0, 2, publish_checkpoint=add_count)
        with pytest.raises(ValueError, match="scheduler"):
            save.retry_publication("job", 0, 2, publish_checkpoint=publish)
        assert offered == [("job", 2)]
        assert storage.completed_record("job", 0) == record
        count_path.unlink()
        save.retry_publication("job", 0, 2, publish_checkpoint=publish)
        assert offered == [("job", 2), ("job", 2)]
        assert storage.completed_record("job", 0)["publication_result"] == "acknowledged"


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    failure=st.sampled_from(["tracker", "critic count", "lost acknowledgment"]),
    actor_samples=st.one_of(st.none(), st.integers(0, 100)),
    critic_samples=st.one_of(st.none(), st.integers(0, 100)),
)
@example(failure="tracker", actor_samples=0, critic_samples=17)
@example(failure="critic count", actor_samples=0, critic_samples=17)
@example(failure="lost acknowledgment", actor_samples=0, critic_samples=17)
@example(failure="lost acknowledgment", actor_samples=None, critic_samples=17)
@example(failure="lost acknowledgment", actor_samples=0, critic_samples=None)
@example(failure="lost acknowledgment", actor_samples=None, critic_samples=None)
def test_receipt_replay_preserves_per_role_progress_and_ownership_through_partial_failures(
    failure, actor_samples, critic_samples
):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory).resolve()
        check_receipt_replay(tmp_path, monkeypatch, failure, actor_samples, critic_samples)


def check_receipt_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure, actor_samples, critic_samples
) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    if failure == "tracker" and actor_samples is None:
        actor_samples = 0
    if failure == "critic count" and critic_samples is None:
        critic_samples = 0
    storage = new_storage(tmp_path, critic=True)
    complete = storage.complete

    def interrupt(*args, **kwargs):
        if failure == "lost acknowledgment":
            complete(*args, **kwargs)
        raise OSError("interrupted publication")

    with storage.admit(rollout_id=1):
        hf, actor, critic = storage.required_assets(1)
        write_bytes(hf, 10)
        for path, samples in ((actor, actor_samples), (critic, critic_samples)):
            if samples is not None:
                save_scheduler_progress(path.parent, 1, samples)
            write_bytes(path, 10)
            (path.parent / checkpoint_files.MEGATRON_TRACKER).write_text("1")
        monkeypatch.setattr(storage, "complete", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            storage.record_saved("job", 1, reward=0.75, schedule_state=None)

    restarted = new_storage(tmp_path, critic=True)
    if failure == "lost acknowledgment":
        record_path = storage._record_path(1)
        record = durable_io.read_json(record_path)
        for change in ({"has_optimizer_state": False}, {"schedule_state": {"completed_steps": 1}}):
            durable_io.write_json(record_path, {**record, **change})
            with pytest.raises(CheckpointStorageError, match="receipt"):
                restarted.validate_capacity()
        incomplete = dict(record)
        incomplete.pop("schedule_state")
        durable_io.write_json(record_path, incomplete)
        with pytest.raises(CheckpointStorageError, match="receipt"):
            restarted.validate_capacity()
        assert storage.receipt_path.exists()
        durable_io.write_json(record_path, record)
    if failure == "tracker":
        tracker = actor.parent / checkpoint_files.MEGATRON_TRACKER
        tracker.write_text("2")
        with pytest.raises(CheckpointStorageError, match="tracker"):
            restarted.validate_capacity()
        tracker.write_text("1")
    if failure == "critic count":
        save_scheduler_progress(critic.parent, 1, critic_samples + 1)
        with pytest.raises(CheckpointStorageError, match="receipt"):
            restarted.validate_capacity()
        save_scheduler_progress(critic.parent, 1, critic_samples)
    assert not restarted.validate_capacity()["blocked"]
    assert restarted.check_rollout_owner("job", 1)
    assert not restarted.receipt_path.exists()
    assert checkpoint_files.saved_progress(actor.parent, 1)[0] == actor_samples
    count, record = checkpoint_files.saved_progress(critic.parent, 1)
    assert count == critic_samples and record["reward"] == 0.75
    assert not restarted.validate_capacity()["blocked"]

    # A role that published no count cannot acquire one after the receipt was cleared.
    if actor_samples is None or critic_samples is None:
        missing = actor if actor_samples is None else critic
        (missing / "reef_scheduler_samples.txt").write_text("0\n")
        with pytest.raises(ValueError, match="scheduler"):
            checkpoint_files.saved_progress(missing.parent, 1)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("before", "after", "published"),
    [
        ({"saves_optimizer": True, "critic": True}, {"saves_optimizer": False, "critic": False}, False),
        ({"saves_optimizer": False}, {"saves_optimizer": True, "critic": True}, True),
        ({"critic": True, "saves_optimizer": False}, {"critic": False}, True),
        ({"critic": True}, {"critic": True, "critic_save_interval": 3, "saves_optimizer": False}, False),
        ({"critic": False, "saves_optimizer": False}, {"critic": True}, False),
        ({"critic": True}, {"critic": True, "critic_save_interval": 3, "saves_optimizer": False}, True),
    ],
)
def test_a_new_driver_finishes_an_interrupted_save_with_the_settings_that_wrote_it(
    tmp_path, monkeypatch, before, after, published
):
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = new_storage(tmp_path, **before)
    complete = storage.complete

    def interrupt(*args, **kwargs):
        if published:
            complete(*args, **kwargs)
        raise OSError("interrupted publication")

    with storage.admit(rollout_id=1):
        hf, *iterations = storage.required_assets(1)
        write_bytes(hf, 10)
        for path in iterations:
            save_scheduler_progress(path.parent, 1, 16)
            write_bytes(path, 10)
            (path.parent / checkpoint_files.MEGATRON_TRACKER).write_text("1")
        monkeypatch.setattr(storage, "complete", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            storage.record_saved("job", 1, reward=0.75, schedule_state=None)

    restarted = new_storage(tmp_path, **after)
    assert not restarted.validate_capacity()["blocked"]
    assert not restarted.receipt_path.exists()
    record = durable_io.read_json(storage._record_path(1))
    assert record["has_optimizer_state"] is before.get("saves_optimizer", True)
    # The record covers every role that the earlier driver saved, also one that this driver does not train.
    assert record["scheduler_samples"] == {path.parent.name: 16 for path in iterations}
    assert record["bytes"] == sum(logical_bytes(path) for path in (hf, *iterations))
    # A further restart with the original settings must not republish or reinterpret that receipt.
    assert not new_storage(tmp_path, **before).validate_capacity()["blocked"]
    assert durable_io.read_json(storage._record_path(1)) == record


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(rollout=st.integers(0, 100), kind=st.sampled_from(["sibling", "parent", "bare"]))
@example(rollout=1, kind="sibling")
@example(rollout=1, kind="parent")
@example(rollout=1, kind="bare")
def test_a_receipt_cannot_claim_a_foreign_asset_or_publish_an_incomplete_record(rollout, kind):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        name = {
            "sibling": f"other/iter_{rollout + 1:07d}",
            "parent": f"../iter_{rollout:07d}",
            "bare": f"iter_{rollout:07d}",
        }[kind]
        storage = new_storage(tmp_path)
        with storage.admit(rollout_id=rollout):
            hf, actor = storage.pair_paths(rollout)
            write_bytes(hf, 10)
            write_bytes(actor, 10)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text(str(rollout))
        receipt = {
            "job_id": "job",
            "rollout_id": rollout,
            "has_optimizer_state": True,
            "assets": {**storage.saved_assets(rollout, (hf, actor)), name: None},
            "reward": None,
            "schedule_state": None,
        }
        durable_io.write_json(storage.receipt_path, receipt)
        with pytest.raises(CheckpointStorageError, match="receipt"):
            storage.validate_capacity()
        assert not storage.check_rollout_owner("job", rollout)
        assert storage.receipt_path.exists() and hf.exists() and actor.exists()
        del receipt["assets"][name]
        durable_io.write_json(storage.receipt_path, receipt)
        assert not storage.validate_capacity()["blocked"]
        assert storage.check_rollout_owner("job", rollout)
