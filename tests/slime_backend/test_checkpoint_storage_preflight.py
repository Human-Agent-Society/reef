"""Terminal saves before publication, and read-only checks of the checkpoint journals."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.storage import durable_files as durable_io
from reef.train.slime_backend.reef_adapters.training_job import checkpoint_files
from reef.train.slime_backend.reef_adapters.training_job.recovery import tombstone_path
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from tests.support.checkpoint_storage import Usage, complete_with_critic, logical_bytes, new_storage, write_bytes


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(saves_optimizer=st.booleans(), actor_samples=st.integers(0, 100), critic_samples=st.integers(0, 100))
@example(saves_optimizer=True, actor_samples=8, critic_samples=8)
def test_terminal_complete_save_remains_pending_until_ownership_is_known_then_frees_the_base(
    saves_optimizer, actor_samples, critic_samples
):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        check_terminal_owner(tmp_path, saves_optimizer, actor_samples, critic_samples)


def check_terminal_owner(tmp_path: Path, saves_optimizer, actor_samples, critic_samples) -> None:
    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.reef_adapters.startup import check_start_in_save_root

    jobs_root = tmp_path / "jobs"
    storage = new_storage(tmp_path, critic=True, saves_optimizer=saves_optimizer, jobs_root=jobs_root)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-owner", 0, reward=0.8, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        write_bytes(hf, 10)
        checkpoint_files.write_hf_export_marker(hf, 0)
        write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, actor_samples)
        (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, 0, critic_samples)
        (critic.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    durable_io.write_json(
        jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
    )

    # Without jobs_root, ownership cannot be checked, so Case-2 stays pending and nothing is published or deleted.
    preflight_storage = new_storage(tmp_path, critic=True, saves_optimizer=saves_optimizer)
    preflight_plan = preflight_storage.validate_capacity()
    assert not preflight_plan["blocked"], preflight_plan
    assert preflight_storage.intent_path.exists()
    assert not preflight_storage.check_rollout_owner("job-owner", 0)
    assert hf.is_dir()
    assert actor.is_dir()
    assert critic.is_dir()
    assert checkpoint_files.latest_megatron_iteration(actor.parent) == 0

    # With jobs_root set and terminal owner, reconciliation discards the HF export, native checkpoints, and tracker.
    reconciled = new_storage(tmp_path, critic=True, saves_optimizer=saves_optimizer, jobs_root=jobs_root)
    assert reconciled.terminal_intent_clears_tracker()
    plan = reconciled.validate_capacity()
    assert not plan["blocked"], plan
    assert not reconciled.intent_path.exists()
    assert not reconciled.check_rollout_owner("job-owner", 0)
    assert not hf.exists()
    assert not actor.exists()
    assert not critic.exists()
    assert not checkpoint_files.pending_scheduler_path(actor.parent, 0).exists()
    assert not checkpoint_files.pending_scheduler_path(critic.parent, 0).exists()
    assert checkpoint_files.latest_megatron_iteration(actor.parent) is None
    assert checkpoint_files.latest_megatron_iteration(critic.parent) is None
    assert not (actor.parent / checkpoint_files.MEGATRON_TRACKER).exists()
    assert not (critic.parent / checkpoint_files.MEGATRON_TRACKER).exists()
    assert check_start_in_save_root(actor.parent, None, None) is False
    complete_with_critic(reconciled, 0)
    assert reconciled.check_rollout_owner("job-0", 0)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    rollout=st.integers(0, 50),
    state=st.sampled_from(["unpublished_case2", "unpublished_case3", "published_complete", "deleting_record"]),
)
@example(rollout=0, state="unpublished_case2")
@example(rollout=0, state="unpublished_case3")
@example(rollout=0, state="published_complete")
@example(rollout=0, state="deleting_record")
def test_only_unpublished_terminal_saves_allow_tracker_clearance(rollout, state):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        from reef.train.local_jobs import RESULT_FILE

        jobs_root = tmp_path / "jobs"
        storage = new_storage(tmp_path, saves_optimizer=True, jobs_root=jobs_root)
        with storage.admit(rollout_id=rollout):
            storage.begin_save("job-owner", rollout, reward=0.5, schedule_state=None)
            hf, actor = storage.pair_paths(rollout)
            write_bytes(actor, 10)
            (actor.parent / checkpoint_files.MEGATRON_TRACKER).write_text(str(rollout), encoding="utf-8")
            if state != "unpublished_case3":
                write_bytes(hf, 10)
                checkpoint_files.write_hf_export_marker(hf, rollout)
            if state in {"published_complete", "deleting_record"}:
                storage.complete("job-owner", rollout, reward=0.5)
            if state == "deleting_record":
                record = durable_io.read_json(storage._record_path(rollout))
                assert record is not None
                durable_io.write_json(storage._record_path(rollout), {**record, "status": "DELETING"})

        durable_io.write_json(
            jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
        )
        expected = state in {"unpublished_case2", "unpublished_case3"}
        assert storage.terminal_intent_clears_tracker() is expected

        if expected:
            assert not storage.validate_capacity()["blocked"]
            assert not storage.intent_path.exists() and not actor.exists() and not hf.exists()
            assert checkpoint_files.latest_megatron_iteration(actor.parent) is None
        if state == "published_complete":
            plan = storage.validate_capacity()
            assert not plan["blocked"], plan
            assert not storage.intent_path.exists()
            assert actor.is_dir()
            assert checkpoint_files.latest_megatron_iteration(actor.parent) == rollout


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(probes=st.integers(1, 4), oversized=st.integers(161, 400), missing_bytes=st.integers(1, 40))
@example(probes=1, oversized=190, missing_bytes=1)
def test_read_only_preflight_never_consumes_pending_assets_deletions_or_receipts(probes, oversized, missing_bytes):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        probe_checkpoint_journals(tmp_path, probes, oversized, missing_bytes)


def probe_checkpoint_journals(tmp_path: Path, probes, oversized, missing_bytes) -> None:
    import shutil

    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    jobs_root = tmp_path / "jobs"
    source_hf = tmp_path / "source-hf"
    write_bytes(source_hf, 10)  # non-LoRA w/ critic & optimizer reserves 8 * 10 * 2 = 160 bytes
    root = tmp_path / "checkpoints"

    def make_storage(*, cap: int = 200, free: int = 100, min_free: int = 0) -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=min_free),
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            critic_root=root / "critic",
            source_hf=source_hf,
            measure=logical_bytes,
            disk_usage=lambda _path: Usage(1000, 1000 - free, free),
            critic_save_interval=1,
            saves_optimizer=True,
            jobs_root=jobs_root,
        )

    storage = make_storage()
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        write_bytes(hf, 30)
        write_bytes(actor, 30)
        write_bytes(critic, 80)
        staging = storage.hf_root / ".reef-staging-0"
        write_bytes(staging, 10)
        tmp_export = storage.hf_root / f".0.{'a' * 32}.tmp"
        write_bytes(tmp_export, 10)
        save_scheduler_progress(actor.parent, 0, 4)
        pending_file = checkpoint_files.pending_scheduler_path(actor.parent, 0)

    # Free=0 would fail reservation=160, except 160 bytes belong to pending save files.
    def snapshot():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file() and not p.is_symlink()}

    def probe(candidate):
        before = snapshot()
        for _ in range(probes):
            plan = candidate.validate_capacity(reconcile=False)
            assert snapshot() == before
        return plan

    plan = probe(make_storage(cap=160, free=0))
    assert not plan["blocked"], plan
    assert storage.intent_path.exists()
    assert hf.is_dir() and actor.is_dir() and critic.is_dir()
    assert staging.is_dir() and tmp_export.is_dir() and pending_file.is_file()

    # Genuine free-space deficit beyond pending save bytes still blocks.
    short = probe(make_storage(cap=160, free=0, min_free=missing_bytes))
    assert short["blocked"]
    assert "filesystem free-space floor" in "; ".join(short["reasons"])

    # Unrelated unowned assets still block non-destructive preflight.
    unknown = storage.hf_root / "operator-copy"
    write_bytes(unknown, 5)
    with_unknown = probe(make_storage(cap=200, free=100))
    assert with_unknown["blocked"]
    assert "operator-copy" in "; ".join(with_unknown["reasons"])
    shutil.rmtree(unknown)

    # Symlinked pending asset is not silently ignored.
    real_hf = tmp_path / "external-hf"
    write_bytes(real_hf, 5)
    shutil.rmtree(hf)
    hf.symlink_to(real_hf)
    symlink_plan = probe(make_storage(cap=200, free=100))
    assert symlink_plan["blocked"]
    assert str(hf) in "; ".join(symlink_plan["reasons"])
    hf.unlink()
    write_bytes(hf, 30)

    # Safe reconciliation cleans up every Case-1 artifact once worker release is confirmed.
    reconciled_plan = make_storage(cap=200, free=200).validate_capacity(reconcile=True)
    assert not reconciled_plan["blocked"], reconciled_plan
    assert not storage.intent_path.exists()
    assert not hf.exists() and not actor.exists() and not critic.exists()
    assert not staging.exists() and not tmp_export.exists() and not pending_file.exists()

    # Pending DELETING tombstones are preserved and recognized without reconcile.
    with make_storage(cap=220, free=200).admit(rollout_id=0):
        hf0, actor0, critic0 = storage.required_assets(0)
        for path in (hf0, actor0, critic0):
            write_bytes(path, 20)
        (actor0.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        (critic0.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        storage.complete("job-0", 0, reward=0.5)
    record0 = durable_io.read_json(storage._record_path(0))
    assert record0 is not None
    durable_io.write_json(storage._record_path(0), {**record0, "status": "DELETING"})
    tombstones = []
    for path in storage.asset_paths(0):
        tombstone = tombstone_path(path, 0, "job-0")
        os.replace(path, tombstone)
        tombstones.append(tombstone)
    deleting_plan = probe(make_storage(cap=200, free=200))
    assert not deleting_plan["blocked"], deleting_plan
    assert all(path.exists() for path in tombstones)
    assert not make_storage(cap=200, free=200).validate_capacity(reconcile=True)["blocked"]
    assert all(not path.exists() for path in tombstones)

    # Pending saved.json receipt is preserved and recognized without reconcile.
    with make_storage(cap=220, free=200).admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf0, actor0, critic0 = storage.required_assets(0)
        for path in (hf0, actor0, critic0):
            write_bytes(path, 20)
        (actor0.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        (critic0.parent / checkpoint_files.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        durable_io.write_json(
            storage.receipt_path,
            {
                "job_id": "job-0",
                "rollout_id": 0,
                "has_optimizer_state": True,
                "assets": storage.saved_assets(0, (hf0, actor0, critic0)),
                "reward": 0.5,
                "schedule_state": None,
            },
        )
    receipt_plan = probe(make_storage(cap=160, free=100))
    assert not receipt_plan["blocked"], receipt_plan
    assert storage.receipt_path.exists() and storage.intent_path.exists()
    assert not storage.check_rollout_owner("job-0", 0)
    assert not make_storage(cap=220, free=200).validate_capacity(reconcile=True)["blocked"]
    assert not storage.receipt_path.exists() and not storage.intent_path.exists()
    assert storage.check_rollout_owner("job-0", 0)

    # Case-3 terminal save exceeding capacity (60B kept plus an actor over 160B) passes non-destructive
    # preflight and cleans up on reconcile=True.
    durable_io.write_json(
        jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
    )
    with make_storage(cap=220, free=200).admit(rollout_id=1):
        storage.begin_save("job-owner", 1, reward=0.9, schedule_state=None)
        hf1, actor1, critic1 = storage.required_assets(1)
        write_bytes(hf1, 20)
        write_bytes(actor1, oversized)
        write_bytes(critic1, 20)
        (actor1.parent / checkpoint_files.MEGATRON_TRACKER).write_text("1", encoding="utf-8")
    case3_preflight = probe(make_storage(cap=220, free=0))
    assert not case3_preflight["blocked"], case3_preflight
    assert storage.intent_path.exists() and hf1.is_dir() and actor1.is_dir() and critic1.is_dir()
    case3_reconciled = make_storage(cap=220, free=160).validate_capacity(reconcile=True)
    assert not case3_reconciled["blocked"], case3_reconciled
    assert not storage.intent_path.exists() and not hf1.exists() and not actor1.exists() and not critic1.exists()
    assert checkpoint_files.latest_megatron_iteration(actor1.parent) == 0
