"""Publication of saved checkpoints, their receipts and links to their exports."""

from __future__ import annotations

import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.storage import durable_files as durable_io
from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    ROOT_ID_FILE,
    START_STATE,
    SlimeStart,
    ensure_root_id,
    published_export_directory,
    read_root_id,
    write_published_start,
)
from reef.train.slime_backend.publication import check_publication_start, publish_saved_checkpoint
from reef.train.slime_backend.reef_adapters.training_job import checkpoint_files
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import CheckpointStorageError
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from reef.train.slime_backend.single_job import SaveRoot
from tests.support.checkpoint_storage import Usage, logical_bytes, new_storage, write_bytes


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    steps=st.integers(0, 1),
    objective=st.sampled_from(["sft", "grpo", "opd"]),
    mutation=st.sampled_from(["type_bool", "steps", "objective", "schedule", "symlink"]),
)
@example(steps=0, objective="sft", mutation="type_bool")
@example(steps=1, objective="opd", mutation="symlink")
@example(steps=1, objective="grpo", mutation="schedule")
@example(steps=0, objective="sft", mutation="steps")
@example(steps=1, objective="opd", mutation="objective")
def test_publication_validates_the_start_on_both_sides_of_the_callback_and_acknowledges_once(
    steps: int, objective: str, mutation: str
) -> None:
    """Retry publication refuses a mutated, type-confused, or symlinked start before acknowledging it."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        storage = new_storage(root)
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        publication = {
            "step": 2,
            "metrics": {"loss": 0.5},
            "objective": objective,
            "algorithm_state": {"steps": steps},
        }
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=1.0, schedule_state=None, publication=publication)
            hf, actor = storage.pair_paths(0)
            write_bytes(hf, 10)
            checkpoint_files.write_hf_export_marker(hf, 0)
            write_bytes(actor, 90)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
            storage.record_saved("job-0", 0, reward=1.0, schedule_state=None)

        start = save.rollout_start(0)
        original = SlimeStart(0, objective, {"steps": steps}, None)
        original.write(start)
        write_published_start(hf, start)

        if mutation == "symlink":
            state = start / START_STATE
            escaped = root / "escaped.json"
            state.rename(escaped)
            state.symlink_to(escaped)
        elif mutation == "type_bool":
            SlimeStart(0, objective, {"steps": bool(steps)}, None).write(start)
        elif mutation == "steps":
            SlimeStart(0, objective, {"steps": steps + 10}, None).write(start)
        elif mutation == "objective":
            SlimeStart(0, f"{objective}-other", {"steps": steps}, None).write(start)
        else:
            SlimeStart(
                0,
                objective,
                {"steps": steps},
                LearningRateScheduleState(LearningRateSchedule("other", 0.1)),
            ).write(start)

        offered: list[str] = []
        with pytest.raises(ValueError, match=r"unsafe checkpoint start|saved start disagrees"):
            publish_saved_checkpoint(
                storage, "job-0", 0, 2, publish_checkpoint=lambda job_id, _checkpoint: offered.append(job_id) and None
            )
        assert offered == []
        assert "publication_result" not in storage.completed_record("job-0", 0)

        if mutation == "symlink":
            (start / START_STATE).unlink()
        original.write(start)

        # A correct start can also change while a publisher is using it.
        def change_start(_job_id, _checkpoint):
            SlimeStart(0, objective, {"steps": bool(steps)}, None).write(start)

        with pytest.raises(ValueError, match="saved start disagrees"):
            publish_saved_checkpoint(storage, "job-0", 0, 2, publish_checkpoint=change_start)
        assert "publication_result" not in storage.completed_record("job-0", 0)
        original.write(start)
        publish_saved_checkpoint(
            storage,
            "job-0",
            0,
            2,
            publish_checkpoint=lambda job_id, _checkpoint: (offered.append(job_id), None)[1],
        )
        publish_saved_checkpoint(
            storage, "job-0", 0, 2, publish_checkpoint=lambda *_: pytest.fail("repeated publication")
        )
        assert offered == ["job-0"]
        assert storage.completed_record("job-0", 0)["publication_result"] == "acknowledged"


@pytest.mark.property
@pytest.mark.parametrize("cataloged", [False, True])
@settings(max_examples=24, deadline=None)
@given(
    samples=st.integers(0, 10**6),
    change=st.sampled_from(["optimizer", "schedule", "reward", "algorithm", "metric", "count", "critic"]),
)
@example(samples=0, change="count")
@example(samples=1, change="count")
def test_only_a_receipt_that_matches_the_save_can_release_the_publication(cataloged, samples, change):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        storage = new_storage(Path(directory), critic=True)
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        complete = storage.complete

        def interrupt(*args, **kwargs):
            if cataloged:
                complete(*args, **kwargs)
            raise InterruptedError("before receipt cleanup")

        publication = {"step": 2, "metrics": {"loss": 1}, "objective": "sft", "algorithm_state": {"steps": 1}}
        with storage.admit(rollout_id=0):
            storage.begin_save("job", 0, reward=0.5, schedule_state=None, publication=publication)
            hf, actor, critic = storage.required_assets(0)
            write_bytes(hf, 10)
            checkpoint_files.write_hf_export_marker(hf, 0)
            for path in (actor, critic):
                write_bytes(path, 10)
                (path.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0")
                (path / checkpoint_files.SCHEDULER_SAMPLES).write_text(str(samples))
            patch.setattr(storage, "complete", interrupt)
            with pytest.raises(InterruptedError, match="before receipt cleanup"):
                storage.record_saved("job", 0, reward=0.5, schedule_state=None)

        receipt = storage.receipt_path.read_bytes()
        if cataloged:
            record = storage.completed_record("job", 0)
            # Losing a saved role in the catalog must not release the original receipt.
            durable_io.write_json(storage._record_path(0), {**record, "assets": record["assets"][:-1]})
            with pytest.raises(CheckpointStorageError, match="receipt"):
                storage.validate_capacity()
            assert storage.receipt_path.read_bytes() == receipt
            durable_io.write_json(storage._record_path(0), record)
        changed = durable_io.read_json(storage.receipt_path)
        if change == "optimizer":
            changed["has_optimizer_state"] = False
        elif change == "schedule":
            changed["schedule_state"] = LearningRateScheduleState(LearningRateSchedule("other", 0.1)).to_dict()
        elif change == "reward":
            changed["reward"] = 0.25
        elif change == "algorithm":
            changed["publication"]["algorithm_state"]["steps"] = True
        elif change == "metric":
            changed["publication"]["metrics"]["loss"] = 1.0
        elif change == "count":
            changed["assets"][str(actor.relative_to(storage.root))] = bool(samples)
        else:
            changed["assets"].pop(str(critic.relative_to(storage.root)))
        durable_io.write_json(storage.receipt_path, changed)
        intent = storage.intent_path.read_bytes()
        record = storage.completed_record("job", 0)
        offered = []

        def publish(job, checkpoint):
            offered.append(checkpoint.step)

        with pytest.raises(CheckpointStorageError, match="receipt"):
            save.retry_publication("job", 0, 2, publish_checkpoint=publish)
        with pytest.raises(CheckpointStorageError, match="receipt"):
            storage.validate_capacity()
        assert not offered and not save.rollout_start(0).exists()
        assert storage.intent_path.read_bytes() == intent
        assert durable_io.read_json(storage.receipt_path) == changed
        assert storage.completed_record("job", 0) == record

        storage.receipt_path.write_bytes(receipt)
        save.retry_publication("job", 0, 2, publish_checkpoint=publish)
        assert offered == [2]
        restored = storage.completed_record("job", 0)
        assert restored["publication_result"] == "acknowledged"
        assert restored["scheduler_samples"] == {actor.parent.name: samples, critic.parent.name: samples}
        assert not storage.intent_path.exists() and not storage.receipt_path.exists()


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(0, 1000), st.booleans())
@example(0, True)
@example(1, True)
@example(0, False)
def test_only_an_integer_can_match_the_recorded_schedule_position(steps, use_bool):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        storage = new_storage(tmp_path)
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        schedule = LearningRateScheduleState(LearningRateSchedule("warmup", 0.1), completed_steps=steps)
        hf, actor = storage.pair_paths(0)
        for path in (hf, actor):
            write_bytes(path, 10)
        (actor / checkpoint_files.SCHEDULER_SAMPLES).write_text("0")
        storage.complete("job", 0, reward=None, schedule_state=schedule.to_dict())
        SlimeStart(0, None, {}, schedule).write(save.rollout_start(0))
        assert save.schedule_progress(0)["schedule_state"] == schedule.to_dict()

        record = save.checkpoint_record(0)
        original = record.read_bytes()
        changed = durable_io.read_json(record)
        changed["schedule_state"]["completed_steps"] = bool(steps) if use_bool else float(steps)
        durable_io.write_json(record, changed)
        with pytest.raises(ValueError, match="recipe schedule"):
            storage.complete("job", 0, reward=None, schedule_state=schedule.to_dict())
        with pytest.raises(ValueError, match="recipe schedule"):
            save.schedule_progress(0)
        assert durable_io.read_json(record) == changed
        record.write_bytes(original)
        assert save.schedule_progress(0)["schedule_state"] == schedule.to_dict()


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(samples=st.integers(0, 100))
@example(samples=0)
def test_publication_requires_an_explicit_schedule_when_the_actor_saved_a_count(samples):
    with TemporaryDirectory() as directory:
        storage = new_storage(Path(directory))
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        publication = {"step": 2, "metrics": {}, "objective": None, "algorithm_state": {}}
        with storage.admit(rollout_id=0):
            storage.begin_save("job", 0, reward=None, schedule_state=None, publication=publication)
            hf, actor = storage.pair_paths(0)
            write_bytes(hf, 10)
            checkpoint_files.write_hf_export_marker(hf, 0)
            write_bytes(actor, 10)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0")
            (actor / checkpoint_files.SCHEDULER_SAMPLES).write_text(str(samples))
            storage.record_saved("job", 0, reward=None, schedule_state=None)

        record = save.checkpoint_record(0)
        original = record.read_bytes()
        changed = durable_io.read_json(record)
        assert changed.pop("schedule_state") is None
        durable_io.write_json(record, changed)
        offered = []

        def publish(owner, checkpoint):
            offered.append(checkpoint.step)

        with pytest.raises(CheckpointStorageError, match="schedule"):
            save.retry_publication("job", 0, 2, publish_checkpoint=publish)
        assert not offered and durable_io.read_json(record) == changed
        record.write_bytes(original)
        save.retry_publication("job", 0, 2, publish_checkpoint=publish)
        assert offered == [2]
        assert durable_io.read_json(record)["publication_result"] == "acknowledged"
        assert save.schedule_progress(0)["scheduler_samples"] == samples


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    rollout_id=st.integers(0, 5),
    link_case=st.sampled_from(["invalid_json", "not_absolute", "wrong_rollout", "foreign_root", "tampered_mount"]),
    has_root_id=st.booleans(),
)
@example(rollout_id=1, link_case="invalid_json", has_root_id=False)
@example(rollout_id=1, link_case="not_absolute", has_root_id=False)
@example(rollout_id=1, link_case="wrong_rollout", has_root_id=False)
@example(rollout_id=1, link_case="foreign_root", has_root_id=False)
@example(rollout_id=1, link_case="tampered_mount", has_root_id=False)
@example(rollout_id=0, link_case="foreign_root", has_root_id=True)
def test_relocated_exports_require_matching_identities_or_a_repaired_legacy_link(
    rollout_id: int, link_case: str, has_root_id: bool
) -> None:
    with TemporaryDirectory() as directory:
        base = Path(directory).resolve()
        first = base / "first"
        second = base / "second"
        root_id = ensure_root_id(first)
        export_first = first / "hf" / str(rollout_id)
        write_bytes(export_first, 10)
        checkpoint_files.write_hf_export_marker(export_first, rollout_id)
        marker_path = export_first / checkpoint_files.HF_COMPLETE_MARKER
        payload = durable_io.read_json(marker_path)
        assert payload is not None and payload["root_id"] == root_id
        if not has_root_id:
            payload.pop("root_id")
            durable_io.write_json(marker_path, payload)
        first.rename(second)
        export = second / "hf" / str(rollout_id)
        if has_root_id:
            assert not checkpoint_files.hf_export_complete(
                export, rollout_id, written_at=Path(f"/wrong-mount/hf/{rollout_id}")
            )
            assert checkpoint_files.hf_export_complete(export, rollout_id, written_at=export_first)
            assert checkpoint_files.hf_export_complete(export, rollout_id, written_at=export)
            # An unrelated root must not inherit this export's identity.
            foreign = base / "foreign"
            ensure_root_id(foreign)
            destination = foreign / "hf" / str(rollout_id)
            destination.parent.mkdir()
            export.rename(destination)
            assert not checkpoint_files.hf_export_complete(destination, rollout_id, written_at=export_first)
            destination.rename(export)
            assert checkpoint_files.hf_export_complete(export, rollout_id, written_at=export_first)
            return
        link = export / PUBLISHED_START
        rel_start = f"reef-starts/rollout_{rollout_id}"
        if link_case == "invalid_json":
            link.write_text("{not-json", encoding="utf-8")
        elif link_case == "not_absolute":
            durable_io.write_json(link, {"start": rel_start, "root_id": root_id, "relative_start": rel_start})
        elif link_case == "wrong_rollout":
            durable_io.write_json(
                link,
                {
                    "start": str(first / "reef-starts" / f"rollout_{rollout_id + 1}"),
                    "root_id": root_id,
                    "relative_start": f"reef-starts/rollout_{rollout_id + 1}",
                },
            )
        elif link_case == "foreign_root":
            durable_io.write_json(
                link,
                {
                    "start": str(first / "reef-starts" / f"rollout_{rollout_id}"),
                    "root_id": "foreign-root",
                    "relative_start": rel_start,
                },
            )
        else:
            durable_io.write_json(
                link,
                {
                    "start": f"/wrong-mount/reef-starts/rollout_{rollout_id}",
                    "root_id": root_id,
                    "relative_start": rel_start,
                },
            )
        before = link.read_bytes()
        assert not checkpoint_files.hf_export_complete(export, rollout_id)
        assert link.read_bytes() == before
        write_published_start(export, first / rel_start, root_id=root_id, relative_start=rel_start)
        assert checkpoint_files.hf_export_complete(export, rollout_id)


def interrupt_publication_after_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int):
    storage = new_storage(tmp_path)
    publication = {"step": step, "metrics": {}, "objective": None, "algorithm_state": {}}
    real_complete = storage.complete

    def interrupt_after_complete(*args, **kwargs):
        real_complete(*args, **kwargs)
        raise InterruptedError("after catalog")

    monkeypatch.setattr(storage, "complete", interrupt_after_complete)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None, publication=publication)
        hf, actor = storage.pair_paths(0)
        write_bytes(hf, 10)
        checkpoint_files.write_hf_export_marker(hf, 0)
        write_bytes(actor, 10)
        (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        with pytest.raises(InterruptedError, match="after catalog"):
            storage.record_saved("job-0", 0, reward=None, schedule_state=None)

    return storage, publication


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(step=st.integers(1, 100), attempts=st.integers(1, 4), external=st.booleans())
@example(step=3, attempts=1, external=False)
@example(step=3, attempts=1, external=True)
def test_a_locked_record_preserves_both_journals_until_abandonment_can_be_reconciled(step, attempts, external):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        storage, _ = interrupt_publication_after_catalog(root, patch, step)
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        record_path = save.checkpoint_record(0)
        before = (storage.intent_path.read_bytes(), storage.receipt_path.read_bytes())
        with record_path.open("r+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for _ in range(attempts):
                with pytest.raises(CheckpointStorageError, match="in progress"):
                    save.abandon_publication("job-0", 0, step)
                with pytest.raises(CheckpointStorageError, match="in progress"):
                    save.retry_publication(
                        "job-0", 0, step, publish_checkpoint=lambda *_: pytest.fail("record is locked")
                    )
                assert (storage.intent_path.read_bytes(), storage.receipt_path.read_bytes()) == before

        if external:
            # The driver wrote its decision and stopped before clearing the stale receipt.
            record = durable_io.read_json(record_path)
            durable_io.write_json(record_path, {**record, "publication_result": "abandoned"})
            (storage.pair_paths(0)[0] / checkpoint_files.HF_COMPLETE_MARKER).unlink()
            receipt = durable_io.read_json(storage.receipt_path)
            durable_io.write_json(storage.receipt_path, {**receipt, "reward": 0.5})
            with pytest.raises(CheckpointStorageError, match="disagrees"):
                new_storage(root).validate_capacity()
            assert storage.receipt_path.exists() and storage.intent_path.exists()
            storage.receipt_path.write_bytes(before[1])
            assert not new_storage(root).validate_capacity()["blocked"]
        else:
            save.abandon_publication("job-0", 0, step)
        assert storage.completed_record("job-0", 0)["publication_result"] == "abandoned"
        assert not storage.receipt_path.exists() and not storage.intent_path.exists()
        save.abandon_publication("job-0", 0, step)
        with pytest.raises(CheckpointStorageError, match="already abandoned"):
            save.retry_publication("job-0", 0, step, publish_checkpoint=lambda *_: pytest.fail("already abandoned"))


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(fake=st.text("abcxyz", min_size=1, max_size=12), step=st.integers(1, 10))
@example(fake="fake", step=2)
def test_root_and_legacy_link_checks_reject_symlinks_and_never_mutate_the_external_target(fake, step):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        check_link_isolation(tmp_path, fake, step)


def check_link_isolation(tmp_path: Path, fake, step) -> None:
    storage = new_storage(tmp_path, jobs_root=tmp_path / "jobs")
    root = storage.root
    hf, actor = storage.pair_paths(0)
    write_bytes(hf, 10)
    write_bytes(actor, 10)
    (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
    victim = tmp_path / "victim.json"
    durable_io.write_json(victim, {"root_id": fake})

    root_id_path = root / ROOT_ID_FILE
    root.mkdir(parents=True, exist_ok=True)
    root_id_path.symlink_to(victim)
    with pytest.raises(CheckpointStorageError, match="unsafe checkpoint root id"):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None)
    with pytest.raises(CheckpointStorageError, match="unsafe checkpoint root id"):
        checkpoint_files.write_hf_export_marker(hf, 0)
    with pytest.raises(ValueError, match="unsafe checkpoint root id"):
        read_root_id(root)
    with pytest.raises(ValueError, match="unsafe checkpoint start"):
        check_publication_start(
            root / "reef-starts" / "rollout_0", hf, SlimeStart(0, None, {}, None), allow_missing=True
        )
    durable_io.write_json(
        hf / checkpoint_files.HF_COMPLETE_MARKER, {"version": 1, "rollout_id": 0, "directory": str(hf.resolve())}
    )
    with pytest.raises(CheckpointStorageError, match="unsafe checkpoint root id"):
        checkpoint_files.hf_export_complete(hf, 0)

    root_id_path.unlink()
    ensure_root_id(root)
    marker = hf / checkpoint_files.HF_COMPLETE_MARKER
    durable_io.write_json(marker, {"version": 1, "rollout_id": 0, "directory": "/old-mount/hf/0"})
    link = hf / PUBLISHED_START
    link.symlink_to(victim)
    with pytest.raises(CheckpointStorageError, match="missing or unsafe"):
        checkpoint_files.hf_export_complete(hf, 0)

    link.unlink()
    link.write_text("{broken", encoding="utf-8")
    assert not checkpoint_files.hf_export_complete(hf, 0)
    storage.begin_save(
        "job-0",
        0,
        reward=None,
        schedule_state=None,
        publication={"step": step, "metrics": {}, "objective": None, "algorithm_state": {}},
    )
    job_dir = tmp_path / "jobs" / "job-0"
    durable_io.write_json(job_dir / "result.json", {"state": "failed", "metrics": {}, "error": "cancelled"})
    assert storage.terminal_intent_clears_tracker()
    restarted = new_storage(tmp_path, jobs_root=tmp_path / "jobs")
    assert not restarted.validate_capacity()["blocked"]
    assert not hf.exists() and not restarted.intent_path.exists()
    assert durable_io.read_json(victim) == {"root_id": fake}
    assert not restarted._record_path(0).exists()


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(step=st.integers(1, 100), moves=st.integers(1, 5))
@example(step=2, moves=1)
def test_receipt_recovery_follows_root_identity_across_moves_and_only_replays_once(step, moves):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        current = root / "first"
        storage, publication = interrupt_publication_after_catalog(current, patch, step)
        root_id = read_root_id(storage.root)
        hf = storage.pair_paths(0)[0]
        payload = durable_io.read_json(hf / checkpoint_files.HF_COMPLETE_MARKER)
        assert root_id is not None and payload is not None and payload["root_id"] == root_id
        for index in range(moves):
            destination = root / f"mount-{index}"
            current.rename(destination)
            current = destination
        restarted = CheckpointStorage(
            RetentionSettings(max_storage_bytes=1000, min_free_space_bytes=0),
            hf_template=str(current / "checkpoints" / "hf" / "{rollout_id}"),
            megatron_root=current / "checkpoints" / "megatron",
            source_hf=current / "source-hf",
            source_megatron=current / "source-megatron",
            measure=logical_bytes,
            disk_usage=lambda path: Usage(1000, 0, 1000),
        )
        assert not restarted.validate_capacity()["blocked"]
        assert not restarted.receipt_path.exists() and not restarted.intent_path.exists()
        assert restarted.completed_record("job-0", 0)["publication"] == publication
        before = restarted._record_path(0).read_bytes()
        assert not restarted.validate_capacity()["blocked"]
        assert restarted._record_path(0).read_bytes() == before
        assert read_root_id(restarted.root) == root_id


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(rollout=st.integers(0, 1000000), moves=st.integers(1, 5))
@example(rollout=0, moves=1)
@example(rollout=1000000, moves=3)
def test_moving_an_export_preserves_its_writer_but_a_foreign_link_cannot_validate_itself(rollout, moves):
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        first = root / "first"
        root_id = ensure_root_id(first)
        relative = Path(f"hf/{rollout}")
        start = f"reef-starts/rollout_{rollout}"
        export = first / relative
        write_bytes(export, 10)
        checkpoint_files.write_hf_export_marker(export, rollout)
        write_published_start(export, Path("/wrong") / start, root_id=root_id, relative_start=start)
        writer = published_export_directory(export, first / start)
        assert not checkpoint_files.hf_export_complete(export, rollout, written_at=writer)
        (export / PUBLISHED_START).unlink()
        current = root / "recovery"
        first.rename(current)
        recovered = checkpoint_files.recovered_start_path(current / relative, current / start)
        assert recovered == first / start
        write_published_start(current / relative, recovered, root_id=root_id, relative_start=start)
        for index in range(moves):
            destination = root / f"mount-{index}"
            current.rename(destination)
            current = destination
            export = current / relative
            writer = published_export_directory(export, current / start)
            assert writer == first / relative
            assert checkpoint_files.hf_export_complete(export, rollout, written_at=writer)
            assert not checkpoint_files.hf_export_complete(export, rollout, written_at=root / "wrong" / relative)
