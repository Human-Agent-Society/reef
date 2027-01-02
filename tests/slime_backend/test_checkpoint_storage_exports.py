"""Uncommitted saves, incomplete exports and abandoned checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.storage import durable_files as durable_io
from reef.train.slime_backend.reef_adapters.training_job import checkpoint_files
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import CheckpointStorageError
from reef.train.slime_backend.reef_adapters.training_job.recovery import tombstone_path
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from tests.support.checkpoint_storage import (
    Usage,
    complete_save,
    complete_with_critic,
    logical_bytes,
    new_storage,
    write_bytes,
)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(with_critic=st.booleans(), tombstone=st.booleans(), samples=st.integers(0, 100))
@example(with_critic=False, tombstone=False, samples=8)
@example(with_critic=True, tombstone=False, samples=8)
@example(with_critic=False, tombstone=True, samples=8)
def test_uncommitted_saves_are_retryable_even_after_interrupted_tombstone_cleanup(with_critic, tombstone, samples):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

        storage = new_storage(tmp_path, critic=with_critic)
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=None if tombstone else 0.5, schedule_state=None)
            hf, actor, *critics = storage.required_assets(0)
            write_bytes(hf, 10)
            write_bytes(storage.hf_root / ".reef-staging-0", 5)
            write_bytes(storage.hf_root / f".{hf.name}.{'a' * 32}.tmp", 5)
            write_bytes(actor, 10)
            save_scheduler_progress(actor.parent, 0, samples)
            for critic in critics:
                write_bytes(critic, 10)
                save_scheduler_progress(critic.parent, 0, samples // 2)

            deleted = tombstone_path(hf, 0, "job-0")
            if tombstone:
                os.replace(hf, deleted)

        restarted = new_storage(tmp_path, critic=with_critic)
        plan = restarted.validate_capacity()
        assert not plan["blocked"], plan
        assert not restarted.intent_path.exists() and not deleted.exists()
        for path in storage.required_assets(0):
            assert not path.exists(), path
        assert list(storage.hf_root.iterdir()) == []
        assert not checkpoint_files.pending_scheduler_path(storage.megatron_root, 0).exists()
        if with_critic:
            assert storage.critic_root is not None
            assert not checkpoint_files.pending_scheduler_path(storage.critic_root, 0).exists()
        with restarted.admit(rollout_id=0) as retry_plan:
            assert not retry_plan["blocked"], retry_plan
        complete_with_critic(restarted, 0)
        assert restarted.check_rollout_owner("job-0", 0)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    saves_optimizer=st.booleans(), with_critic=st.booleans(), samples=st.integers(0, 100), partial_critic=st.booleans()
)
@example(saves_optimizer=True, with_critic=False, samples=12, partial_critic=False)
@example(saves_optimizer=False, with_critic=False, samples=12, partial_critic=False)
@example(saves_optimizer=True, with_critic=True, samples=12, partial_critic=False)
@example(saves_optimizer=False, with_critic=True, samples=12, partial_critic=False)
@example(saves_optimizer=True, with_critic=True, samples=10, partial_critic=True)
def test_save_promotion_preserves_writer_policy_and_omits_uncommitted_roles(
    saves_optimizer, with_critic, samples, partial_critic
):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

        storage = new_storage(tmp_path, saves_optimizer=saves_optimizer, critic=with_critic)
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=0.75, schedule_state={"completed_steps": 1})
            hf, *iterations = storage.required_assets(0)
            write_bytes(hf, 10)
            checkpoint_files.write_hf_export_marker(hf, 0)
            for path in iterations:
                save_scheduler_progress(path.parent, 0, samples)
                write_bytes(path, 10)
                if partial_critic and path.parent == storage.critic_root:
                    continue
                (path.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

        # Restart with opposite optimizer and critic settings; the pre-save intent stays authoritative.
        # Without jobs_root (constructor preflight), Case-2 stays pending rather than publishing prematurely.
        preflight_storage = new_storage(tmp_path, saves_optimizer=not saves_optimizer, critic=False)
        preflight_plan = preflight_storage.validate_capacity()
        assert not preflight_plan["blocked"], preflight_plan
        assert preflight_storage.intent_path.exists()
        assert not preflight_storage.check_rollout_owner("job-0", 0)

        # With jobs_root and a resumable owner (no result.json), reconciliation publishes Case-2.
        restarted = new_storage(
            tmp_path,
            saves_optimizer=not saves_optimizer,
            critic=with_critic and partial_critic,
            jobs_root=tmp_path / "jobs",
        )
        plan = restarted.validate_capacity()
        assert not plan["blocked"], plan
        assert not restarted.intent_path.exists()
        assert restarted.check_rollout_owner("job-0", 0)
        assert checkpoint_files.checkpoint_has_optimizer_state(restarted.megatron_root, 0) is saves_optimizer
        record = durable_io.read_json(restarted._record_path(0))
        assert record["reward"] == 0.75
        assert record["schedule_state"] == {"completed_steps": 1}
        if partial_critic and with_critic:
            critic = iterations.pop()
            assert not critic.exists()
            assert not checkpoint_files.pending_scheduler_path(critic.parent, 0).exists()
        assert record["scheduler_samples"] == {path.parent.name: samples for path in iterations}
        assert not restarted.validate_capacity()["blocked"]
        assert durable_io.read_json(restarted._record_path(0)) == record


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    hf_state=st.sampled_from(["missing", "unmarked", "corrupt_marker"]),
    saves_optimizer=st.booleans(),
    samples=st.integers(0, 256),
)
@example(hf_state="missing", saves_optimizer=False, samples=16)
@example(hf_state="missing", saves_optimizer=True, samples=16)
@example(hf_state="unmarked", saves_optimizer=False, samples=16)
@example(hf_state="unmarked", saves_optimizer=True, samples=16)
@example(hf_state="corrupt_marker", saves_optimizer=False, samples=16)
@example(hf_state="corrupt_marker", saves_optimizer=True, samples=16)
def test_incomplete_exports_keep_only_committed_roles_until_a_valid_reexport(hf_state, saves_optimizer, samples):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        recover_incomplete_export(tmp_path, hf_state, saves_optimizer, samples)


def recover_incomplete_export(tmp_path: Path, hf_state, saves_optimizer, samples) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = new_storage(tmp_path, critic=True, saves_optimizer=saves_optimizer)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.25, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, samples)
        (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, 0, samples)
        write_bytes(storage.hf_root / ".reef-staging-0", 5)
        if hf_state != "missing":
            write_bytes(hf, 10)
        if hf_state == "corrupt_marker":
            (hf / checkpoint_files.HF_COMPLETE_MARKER).write_text("{", encoding="utf-8")

        if hf_state == "unmarked":
            with pytest.raises(CheckpointStorageError, match="incomplete"):
                storage.record_saved("job-0", 0, reward=0.25, schedule_state=None)
            assert not storage.receipt_path.exists()
    restarted = new_storage(tmp_path, critic=True, saves_optimizer=not saves_optimizer)
    plan = restarted.validate_capacity()
    assert not plan["blocked"], plan
    assert restarted.intent_path.exists()
    assert not hf.exists()
    assert not (storage.hf_root / ".reef-staging-0").exists()
    assert actor.is_dir()
    assert not critic.exists()
    assert not checkpoint_files.pending_scheduler_path(critic.parent, 0).exists()
    assert checkpoint_files.checkpoint_has_optimizer_state(restarted.megatron_root, 0) is saves_optimizer
    assert checkpoint_files.is_optimizer_state_loaded(restarted.megatron_root, 0, saves_optimizer) is saves_optimizer
    with (
        pytest.raises(CheckpointStorageError, match=r"rollout 0 of job job-0.*incomplete"),
        restarted.admit(rollout_id=1),
    ):
        pass
    with pytest.raises(CheckpointStorageError, match="incomplete"):
        restarted.finish_pending_save("job-0", 0)

    write_bytes(hf, 10)
    checkpoint_files.write_hf_export_marker(hf, 0)
    restarted.finish_pending_save("job-0", 0)
    assert not restarted.intent_path.exists()
    assert restarted.check_rollout_owner("job-0", 0)
    assert checkpoint_files.checkpoint_has_optimizer_state(restarted.megatron_root, 0) is saves_optimizer
    assert checkpoint_files.saved_progress(actor.parent, 0)[0] == samples


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(recover=st.booleans(), step=st.integers(1, 100), loss=st.floats(0, 1))
@example(recover=False, step=2, loss=0.5)
@example(recover=True, step=2, loss=0.5)
def test_receipt_replay_is_idempotent_for_interrupted_publication_or_recovery(recover, step, loss):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory).resolve()
        schedule = {"completed_steps": step}
        publication = {"step": step, "metrics": {"loss": loss}, "objective": "sft", "algorithm_state": {"steps": 1}}
        storage = new_storage(tmp_path)
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=1.0, schedule_state=schedule, publication=publication)
            hf, actor = storage.pair_paths(0)
            write_bytes(hf, 10)
            checkpoint_files.write_hf_export_marker(hf, 0)
            write_bytes(actor, 10)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
            monkeypatch.setattr(storage, "complete", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("crash")))
            with pytest.raises(OSError, match="crash"):
                if recover:
                    storage.finish_pending_save("job-0", 0)
                else:
                    storage.record_saved("job-0", 0, reward=1.0, schedule_state=schedule)

        assert storage.receipt_path.exists() and storage.intent_path.exists()
        restarted = new_storage(tmp_path)
        assert not restarted.validate_capacity()["blocked"]
        assert not restarted.receipt_path.exists()
        assert not restarted.intent_path.exists()
        assert restarted.check_rollout_owner("job-0", 0)
        record = restarted.completed_record("job-0", 0)
        assert record["reward"] == 1.0
        assert record["schedule_state"] == schedule
        assert record["publication"] == publication
        assert "publication_result" not in record
        second = new_storage(tmp_path)
        assert not second.validate_capacity()["blocked"]
        assert second.completed_record("job-0", 0) == record


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    bad_asset=st.one_of(
        st.integers(1, 999).map(lambda n: f"other/iter_{n:07d}"),
        st.integers(0, 999).map(lambda n: f"../iter_{n:07d}"),
        st.sampled_from(["hf/0", "megatron/iter_0000000"]),
    )
)
@example(bad_asset="../iter_0000000")
@example(bad_asset="other/iter_0000001")
@example(bad_asset="megatron/iter_0000000")
def test_invalid_intent_paths_leave_the_journal_intact_and_never_claim_assets(bad_asset):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = new_storage(tmp_path)
        durable_io.write_json(
            storage.intent_path,
            {
                "version": 1,
                "job_id": "job-0",
                "rollout_id": 0,
                "has_optimizer_state": True,
                "assets": ["hf/0", "megatron/iter_0000000", bad_asset],
                "reward": None,
                "schedule_state": None,
            },
        )
        before = storage.intent_path.read_bytes()
        with pytest.raises(CheckpointStorageError, match="save intent"):
            storage.validate_capacity()
        assert storage.intent_path.read_bytes() == before
        assert not storage._record_path(0).exists()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(target=st.one_of(st.none(), st.binary(max_size=80)))
@example(target=None)
@example(target=b"{}")
def test_linked_intents_and_markers_cannot_modify_the_referenced_file(target):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        victim = tmp_path / "victim"
        if target is not None:
            victim.write_bytes(target)
        storage = new_storage(tmp_path)
        durable_io.mkdir_durable(storage.meta_root)
        storage.intent_path.symlink_to(tmp_path / "victim")
        with pytest.raises(CheckpointStorageError, match="save intent"):
            storage.validate_capacity()
        assert storage.intent_path.is_symlink()
        storage.intent_path.unlink()

        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=None, schedule_state=None)
            hf, actor = storage.pair_paths(0)
            write_bytes(hf, 10)
            write_bytes(actor, 10)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
            (hf / checkpoint_files.HF_COMPLETE_MARKER).symlink_to(tmp_path / "victim")
        with pytest.raises(CheckpointStorageError, match="missing or unsafe"):
            storage.validate_capacity()
        assert (victim.read_bytes() if victim.exists() else None) == target
        assert not storage._record_path(0).exists()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(size=st.integers(1, 100), reward=st.floats(0, 1))
@example(size=10, reward=0.5)
def test_unmarked_legacy_records_survive_but_copied_markers_never_authorize_new_exports(size, reward):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        legacy = new_storage(tmp_path / "legacy")
        complete_save(legacy, 0)
        assert not (legacy.pair_paths(0)[0] / checkpoint_files.HF_COMPLETE_MARKER).exists()
        assert not legacy.validate_capacity()["blocked"]
        storage = new_storage(tmp_path)
        # Keep the marker in a separate directory so _source_estimate stays unchanged.
        origin_hf = tmp_path / "origin-hf"
        write_bytes(origin_hf, size)
        checkpoint_files.write_hf_export_marker(origin_hf, 0)
        assert checkpoint_files.hf_export_complete(origin_hf, 0)

        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=reward, schedule_state=None)
            hf, actor = storage.pair_paths(0)
            write_bytes(actor, 10)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
            write_bytes(hf, size)
            (hf / checkpoint_files.HF_COMPLETE_MARKER).write_text(
                (origin_hf / checkpoint_files.HF_COMPLETE_MARKER).read_text(encoding="utf-8"),
                encoding="utf-8",
            )

        assert not checkpoint_files.hf_export_complete(hf, 0)
        restarted = new_storage(tmp_path)
        assert not restarted.validate_capacity()["blocked"]
        assert restarted.intent_path.exists()
        assert not hf.exists()
        assert actor.is_dir()

        # A legacy marker with no directory field is also rejected rather than trusting a partial export.
        write_bytes(hf, size)
        durable_io.write_json(hf / checkpoint_files.HF_COMPLETE_MARKER, {"version": 1, "rollout_id": 0})
        assert not checkpoint_files.hf_export_complete(hf, 0)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(committed=st.integers(1, 1600))
@example(committed=800)
@example(committed=1000)
@example(committed=1500)
def test_pending_assets_reduce_only_the_remaining_free_space_and_are_fully_charged_to_the_cap(committed):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source-hf"
        write_bytes(source, 125)  # Eight copies for a full checkpoint with Adam.
        reservation = 1000

        def measure(cap, free, *, prior=False):
            checkpoint_root = root / ("history" if prior else "checkpoints")
            return CheckpointStorage(
                RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=0),
                hf_template=str(checkpoint_root / "hf" / "{rollout_id}"),
                megatron_root=checkpoint_root / "megatron",
                source_hf=source,
                measure=logical_bytes,
                disk_usage=lambda _: Usage(4000, 4000 - free, free),
                saves_optimizer=True,
            )

        storage = measure(2000, 2000)
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
            hf, actor = storage.pair_paths(0)
            write_bytes(actor, committed)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0")

        remaining = max(0, reservation - committed)
        charged = max(reservation, committed)
        floor_reason = "checkpoint reservation would violate the filesystem free-space floor"
        cap_reason = "protected checkpoints plus reservation exceed the managed storage cap"
        if remaining:
            short = measure(charged, remaining - 1).validate_capacity()
            assert short["blocked"] and floor_reason in short["reasons"]
        for cap in {charged - 1, min(charged - 1, reservation)}:
            short = measure(cap, remaining).validate_capacity()
            assert short["blocked"] and cap_reason in short["reasons"]
            assert floor_reason not in short["reasons"]

        restarted = measure(charged, remaining)
        plan = restarted.validate_capacity()
        assert not plan["blocked"] and plan["reservation_bytes"] == reservation, plan
        write_bytes(hf, 100)
        checkpoint_files.write_hf_export_marker(hf, 0)
        restarted.finish_pending_save("job-0", 0)
        assert not restarted.intent_path.exists()
        assert restarted.check_rollout_owner("job-0", 0)

        # Account for previously committed and protected pairs separately from the outstanding save.
        storage = measure(3000, 3000, prior=True)
        for rollout in range(2):
            with storage.admit(rollout_id=rollout):
                hf, actor = storage.pair_paths(rollout)
                write_bytes(hf, 100)
                checkpoint_files.write_hf_export_marker(hf, rollout)
                write_bytes(actor, 400)
                (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text(str(rollout))
                storage.complete("job-0", rollout, reward=0.1 * (rollout + 1))
        kept_size = storage.completed_record("job-0", 1)["bytes"]
        with storage.admit(rollout_id=2):
            storage.begin_save("job-0", 2, reward=0.3, schedule_state=None)
            actor = storage.pair_paths(2)[1]
            write_bytes(actor, committed)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("2")
        short = measure(kept_size + charged - 1, remaining, prior=True).validate_capacity()
        assert short["blocked"] and cap_reason in short["reasons"]
        tight = measure(kept_size + charged, remaining, prior=True).validate_capacity()
        assert not tight["blocked"] and tight["delete"] == [0], tight
        enough = measure(3000, remaining, prior=True).validate_capacity()
        assert not enough["blocked"] and not enough["delete"], enough


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(depth=st.integers(1, 5), count=st.integers(1, 4))
@example(depth=1, count=1)
def test_every_exported_shard_and_ancestor_is_durable_before_marker_publication(depth, count):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory).resolve()
        check_export_order(tmp_path, monkeypatch, depth, count)


def check_export_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth, count) -> None:
    if os.name == "nt":
        pytest.skip("POSIX fsync test")
    output = tmp_path / "hf" / "0"
    parents = [output.joinpath(*(["nested"] * n)) for n in range(1, depth + 1)]
    nested = parents[-1]
    nested.mkdir(parents=True)
    shard = output / "model.safetensors"
    index = output / "model.safetensors.index.json"
    nested_file = nested / "config.json"
    shards = [shard, *[output / f"model{n}.safetensors" for n in range(1, count)]]
    for path in shards:
        path.write_bytes(b"weights")
    index.write_text("{}", encoding="utf-8")
    nested_file.write_text("{}", encoding="utf-8")
    marker = output / checkpoint_files.HF_COMPLETE_MARKER

    fd_paths: dict[int, Path] = {}
    synced_before_marker: list[Path] = []
    real_open = os.open
    real_fsync = os.fsync
    real_close = os.close

    def spy_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        fd_paths[fd] = Path(path)
        return fd

    def spy_fsync(fd: int) -> None:
        path = fd_paths.get(fd)
        if path is not None and not marker.exists():
            synced_before_marker.append(path)
        real_fsync(fd)

    def spy_close(fd: int) -> None:
        fd_paths.pop(fd, None)
        real_close(fd)

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "close", spy_close)

    checkpoint_files.write_hf_export_marker(output, 0)

    assert checkpoint_files.hf_export_complete(output, 0)
    assert [path for path in synced_before_marker if not path.name.startswith(".reef-complete.")] == [
        nested_file,
        *reversed(parents),
        *sorted([*shards, index]),
        output,
        output.parent,
    ]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(prior=st.integers(0, 7), cadence=st.integers(1, 4))
@example(prior=3, cadence=2)
@example(prior=0, cadence=2)
@example(prior=1, cadence=4)
def test_abandonment_restores_each_role_to_its_last_committed_checkpoint(prior, cadence):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        restore_trackers_after_abandonment(tmp_path, prior, cadence)


def restore_trackers_after_abandonment(tmp_path: Path, prior, cadence) -> None:
    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    jobs_root = tmp_path / "jobs"
    root = tmp_path / "checkpoints"
    source_hf = tmp_path / "source-hf"
    write_bytes(source_hf, 125)

    def make_storage() -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=100_000, min_free_space_bytes=0),
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            critic_root=root / "critic",
            source_hf=source_hf,
            measure=logical_bytes,
            disk_usage=lambda path: Usage(200_000, 0, 200_000),
            critic_save_interval=cadence,
            saves_optimizer=True,
            jobs_root=jobs_root,
        )

    storage = make_storage()
    if prior:
        for rollout_id in range(prior):
            with storage.admit(rollout_id=rollout_id):
                assets = storage.required_assets(rollout_id)
                write_bytes(assets[0], 10)
                checkpoint_files.write_hf_export_marker(assets[0], rollout_id)
                for iteration in assets[1:]:
                    write_bytes(iteration, 10)
                    (iteration.parent / checkpoint_files.MEGATRON_TRACKER).write_text(
                        str(rollout_id), encoding="utf-8"
                    )
                storage.complete("job-0", rollout_id, reward=0.1 * (rollout_id + 1))
    abandoned = prior

    # Force a critic asset on the abandoned rollout so both actor and critic trackers advance.
    critic_storage = CheckpointStorage(
        RetentionSettings(max_storage_bytes=100_000, min_free_space_bytes=0),
        hf_template=str(root / "hf" / "{rollout_id}"),
        megatron_root=root / "megatron",
        critic_root=root / "critic",
        source_hf=source_hf,
        measure=logical_bytes,
        disk_usage=lambda path: Usage(200_000, 0, 200_000),
        critic_save_interval=1,
        saves_optimizer=True,
        jobs_root=jobs_root,
    )
    with critic_storage.admit(rollout_id=abandoned):
        critic_storage.begin_save("job-owner", abandoned, reward=0.9, schedule_state=None)
        hf, actor, critic = critic_storage.required_assets(abandoned)
        write_bytes(hf, 10)
        write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, abandoned, 12)
        (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text(str(abandoned), encoding="utf-8")
        write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, abandoned, 12)
        (critic.parent / checkpoint_files.MEGATRON_TRACKER).write_text(str(abandoned), encoding="utf-8")
        write_bytes(storage.hf_root / f".reef-staging-{abandoned}", 5)

    # Non-terminal (resumable) owner keeps committed assets and intent protected.
    resumable = make_storage()
    assert not resumable.validate_capacity()["blocked"]
    assert resumable.intent_path.exists()
    assert not hf.exists()
    assert actor.is_dir()
    assert critic.is_dir()
    assert checkpoint_files.latest_megatron_iteration(actor.parent) == abandoned
    assert checkpoint_files.latest_megatron_iteration(critic.parent) == abandoned

    # Once the owning job writes its terminal result file, reconciliation discards abandoned assets and restores trackers.
    durable_io.write_json(
        jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
    )
    reconciled = make_storage()
    plan = reconciled.validate_capacity()
    assert not plan["blocked"], plan
    assert not reconciled.intent_path.exists()
    assert not hf.exists()
    assert not actor.exists()
    assert not critic.exists()
    assert not (storage.hf_root / f".reef-staging-{abandoned}").exists()
    assert not checkpoint_files.pending_scheduler_path(actor.parent, abandoned).exists()
    assert not checkpoint_files.pending_scheduler_path(critic.parent, abandoned).exists()

    if prior:
        assert checkpoint_files.latest_megatron_iteration(actor.parent) == prior - 1
        last_critic = prior - prior % cadence
        assert checkpoint_files.latest_megatron_iteration(critic.parent) == (last_critic - 1 if last_critic else None)
        assert all(reconciled.check_rollout_owner("job-0", i) for i in range(prior))
    else:
        assert checkpoint_files.latest_megatron_iteration(actor.parent) is None
        assert checkpoint_files.latest_megatron_iteration(critic.parent) is None
        assert not (actor.parent / checkpoint_files.MEGATRON_TRACKER).exists()
        assert not (critic.parent / checkpoint_files.MEGATRON_TRACKER).exists()

    with reconciled.admit(rollout_id=abandoned) as admit_plan:
        assert not admit_plan["blocked"], admit_plan
