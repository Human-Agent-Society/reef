from __future__ import annotations

import fcntl
import multiprocessing
import os
from collections import namedtuple
from functools import partial
from multiprocessing.synchronize import Event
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
    read_root_id,
    write_published_start,
)
from reef.train.slime_backend.reef_adapters import preflight
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
from reef.train.slime_backend.reef_adapters.training_job import storage as checkpoint_storage
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    CheckpointStorage,
    CheckpointStorageError,
    RetentionSettings,
    critic_checkpoint_due,
)
from reef.train.slime_backend.single_job import SaveRoot, check_publication_start, publish_saved_checkpoint

Usage = namedtuple("Usage", "total used free")


def _logical_bytes(path: Path) -> int:
    if not path.exists() or path.is_symlink() or path.is_file():
        return path.lstat().st_size if path.exists() or path.is_symlink() else 0
    return sum(_logical_bytes(child) for child in path.iterdir())


def _write_bytes(path: Path, size: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "data").write_bytes(b"x" * size)


def _storage(
    tmp_path: Path,
    *,
    policy: str = "latest",
    cap: int = 1000,
    free: int = 1000,
    min_free: int = 0,
    lora: bool = False,
    critic: bool = False,
    critic_save_interval: int = 1,
    saves_optimizer: bool = True,
    jobs_root: Path | None = None,
) -> CheckpointStorage:
    root = tmp_path / "checkpoints"
    source_hf, source_megatron = tmp_path / "source-hf", tmp_path / "source-megatron"
    _write_bytes(source_hf, 10)
    _write_bytes(source_megatron / "iter_0000000", 90)
    (source_megatron / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")
    return CheckpointStorage(
        RetentionSettings(policy=policy, max_storage_bytes=cap, min_free_space_bytes=min_free),
        hf_template=str(root / "hf" / "{rollout_id}"),
        megatron_root=root / "megatron",
        source_hf=source_hf,
        source_megatron=source_megatron,
        measure=_logical_bytes,
        disk_usage=lambda path: Usage(1000, 1000 - free, free),
        lora=lora,
        critic_root=root / "megatron-critic" if critic else None,
        critic_save_interval=critic_save_interval,
        saves_optimizer=saves_optimizer,
        jobs_root=jobs_root,
    )


def enter_storage_lock(root: Path, attempting: Event, entered: Event) -> None:
    """Open the parent's checkpoint paths in a fresh process and signal lock acquisition."""
    storage = CheckpointStorage(
        RetentionSettings(), hf_template=str(root / "hf" / "{rollout_id}"), megatron_root=root / "megatron"
    )
    attempting.set()
    with storage._locked():
        entered.set()


def _complete(storage: CheckpointStorage, rollout_id: int, *, reward=None) -> None:
    with storage.admit(rollout_id=rollout_id) as plan:
        assert not plan["blocked"], plan
        for path, size in zip(storage.pair_paths(rollout_id), (40, 60), strict=True):
            _write_bytes(path, size)
        (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text(str(rollout_id), encoding="utf-8")
        storage.complete(f"job-{rollout_id}", rollout_id, reward=reward)


def _completed_storage(tmp_path: Path, rewards, **options) -> CheckpointStorage:
    storage = _storage(tmp_path, **options)
    for rollout_id, reward in enumerate(rewards):
        _complete(storage, rollout_id, reward=reward)
    return storage


@pytest.mark.integration
def test_complete_requires_the_critic_asset_only_on_its_save_commits(tmp_path: Path) -> None:
    # A critic checkpointed every second commit leaves nothing under its root
    # on the commits in between; completing those must not demand a critic
    # asset, while a commit on the cadence still refuses to record a durable
    # checkpoint without one.
    storage = _storage(tmp_path, critic=True, critic_save_interval=2)
    assert storage.critic_root is not None
    critic_root = storage.critic_root

    assert storage.required_assets(0) == storage.pair_paths(0)
    assert storage.asset_paths(0) == (*storage.pair_paths(0), critic_root / "iter_0000000")
    _complete(storage, 0, reward=1.0)

    with storage.admit(rollout_id=1) as plan:
        assert not plan["blocked"], plan
        for path, size in zip(storage.pair_paths(1), (40, 60), strict=True):
            _write_bytes(path, size)
        (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text("1", encoding="utf-8")
        with pytest.raises(CheckpointStorageError, match="missing or unsafe"):
            storage.complete("job-1", 1, reward=1.0)
        _write_bytes(critic_root / "iter_0000001", 30)
        (critic_root / "latest_checkpointed_iteration.txt").write_text("1", encoding="utf-8")
        storage.complete("job-1", 1, reward=1.0)

    assert storage.required_assets(1) == (*storage.pair_paths(1), critic_root / "iter_0000001")


@pytest.mark.integration
@pytest.mark.parametrize("saves_optimizer", [True, False])
def test_a_record_says_whether_its_checkpoint_holds_the_optimizer_state(tmp_path: Path, saves_optimizer: bool) -> None:
    storage = _storage(tmp_path, saves_optimizer=saves_optimizer)
    assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, 0) is None
    _complete(storage, 0)
    # The driver died before recording the rollout. A new save policy only applies to future saves.
    restarted = _storage(tmp_path, saves_optimizer=not saves_optimizer)
    restarted.complete("job-0", 0, reward=None)
    assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, 0) is saves_optimizer

    # A record written before records kept the field stays valid and cannot say.
    record = durable_io.read_json(storage._record_path(0)) or {}
    record.pop("has_optimizer_state")
    durable_io.write_json(storage._record_path(0), record)
    assert not storage.validate_capacity()["blocked"]
    assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, 0) is None

    durable_io.write_json(storage._record_path(0), {**record, "has_optimizer_state": "yes"})
    assert "invalid checkpoint catalog record" in " ".join(storage.validate_capacity()["reasons"])


@pytest.mark.integration
def test_critic_checkpoint_cadence_counts_from_the_first_commit(tmp_path: Path) -> None:
    for interval in (1, 3, 8):
        storage = _storage(tmp_path, critic=True, critic_save_interval=interval)
        assert storage.critic_root is not None
        for rollout_id in range(17):
            due = (rollout_id + 1) % interval == 0
            assert critic_checkpoint_due(rollout_id, interval) is due
            expected = storage.pair_paths(rollout_id)
            if due:
                expected = (*expected, storage.critic_root / f"iter_{rollout_id:07d}")
            assert storage.required_assets(rollout_id) == expected
    with pytest.raises(ValueError, match="critic_save_interval"):
        _storage(tmp_path, critic=True, critic_save_interval=0)


def complete_with_critic(storage, rollout_id: int, *, critic_bytes: int | None = 10) -> None:
    with storage.admit(rollout_id=rollout_id) as plan:
        assert not plan["blocked"], plan
        pair = storage.pair_paths(rollout_id)
        for path, size in zip(pair, (40, 60), strict=True):
            _write_bytes(path, size)
        (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text(str(rollout_id), encoding="utf-8")
        if critic_bytes is not None and storage.critic_root is not None:
            _write_bytes(storage.critic_root / f"iter_{rollout_id:07d}", critic_bytes)
            (storage.critic_root / "latest_checkpointed_iteration.txt").write_text(str(rollout_id), encoding="utf-8")
        storage.complete(f"job-{rollout_id}", rollout_id, reward=None)


@pytest.mark.integration
def test_storage_retention_deletes_the_critic_asset_with_its_pair(tmp_path) -> None:
    # cap 1000 with a 110-byte reservation and 110-byte groups: admitting
    # rollout 2 must reclaim rollout 0 — HF, Megatron, and critic assets alike
    # — while the newest group (recovery pair + critic) stays protected.
    storage = _storage(tmp_path, critic=True, cap=330)
    complete_with_critic(storage, 0)
    complete_with_critic(storage, 1)

    complete_with_critic(storage, 2)

    for path in storage.asset_paths(0):
        assert not path.exists(), path
    for path in storage.asset_paths(2):
        assert path.is_dir(), path


@pytest.mark.integration
def test_storage_records_from_before_the_critic_root_stay_valid(tmp_path) -> None:
    # Upgrade path: pairs recorded by an actor-only deployment have no critic
    # asset. They must stay valid (the recovery-pair invariant is about the HF
    # + Megatron pair) and reclaimable after a critic root is configured.
    plain = _storage(tmp_path)
    complete_with_critic(plain, 0)

    upgraded = _storage(tmp_path, critic=True, cap=330)
    complete_with_critic(upgraded, 1)
    complete_with_critic(upgraded, 2)
    complete_with_critic(upgraded, 3)

    # Rollout 0 (pair-only) was reclaimed without tripping on the missing
    # critic asset; the newest group survives whole.
    for path in upgraded.pair_paths(0):
        assert not path.exists(), path
    for path in upgraded.asset_paths(3):
        assert path.is_dir(), path


@pytest.mark.integration
def test_storage_flags_unknown_assets_in_the_critic_root(tmp_path) -> None:
    storage = _storage(tmp_path, critic=True)
    complete_with_critic(storage, 0)
    _write_bytes(storage.critic_root / "not-a-checkpoint", 5)

    plan = storage.validate_capacity()

    assert plan["blocked"]
    assert any("unowned" in reason for reason in plan["reasons"])


@pytest.mark.integration
class TestCheckpointStorage:
    def test_retention_settings_validates_fraction_budget(self) -> None:
        settings, unused = checkpoint_storage.retention_options(["--lr=0.1"])
        assert unused == ["--lr=0.1"]
        assert settings.capacity_bytes(1000) == 800
        assert settings.free_floor_bytes(1000) == 100
        capped, _ = checkpoint_storage.retention_options(["--reef-checkpoint-max-storage=950B"])
        assert capped.capacity_bytes(1000) == 900
        with pytest.raises(ValueError, match="must not exceed"):
            checkpoint_storage.retention_options(
                ["--reef-checkpoint-max-storage-fraction=0.9", "--reef-checkpoint-min-free-space-fraction=0.2"]
            )

    @pytest.mark.parametrize("saves_optimizer", [False, True])
    def test_reservation_blocks_exactly_when_either_budget_cannot_hold_the_sources(
        self, tmp_path: Path, saves_optimizer: bool
    ) -> None:
        root = tmp_path / "checkpoints"
        hf, native = tmp_path / "hf", tmp_path / "native"
        _write_bytes(hf, 10)
        _write_bytes(native / "iter_0000000", 90)
        (native / "latest_checkpointed_iteration.txt").write_text("0")
        # An HF-only boot needs the model plus its export. Adam additionally reserves
        # three fp32 tensors per half-precision weight. A measured native source sets a floor.
        full = 20 + (60 if saves_optimizer else 0)
        for source_hf, source_native, expected in ((hf, None, full), (None, native, 90), (hf, native, 100)):
            for cap, free in (
                (expected - 1, 1000),
                (1000, expected + 99),
                (expected, expected + 100),
                (expected + 1, expected + 101),
            ):
                storage = CheckpointStorage(
                    RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=100),
                    hf_template=str(root / "hf" / "{rollout_id}"),
                    megatron_root=root / "megatron",
                    source_hf=source_hf,
                    source_megatron=source_native,
                    measure=_logical_bytes,
                    disk_usage=lambda path, free=free: Usage(1000, 1000 - free, free),
                    saves_optimizer=saves_optimizer,
                )
                plan = storage.validate_capacity()
                assert plan["reservation_bytes"] == expected
                assert plan["blocked"] is (min(cap, free - 100) < expected), (cap, free, plan)
                assert plan["delete"] == []

    def test_initial_estimate_includes_adam_checkpoint_state(self, tmp_path: Path) -> None:
        # Change the dominant constraint by growing only the native source around the 8-copy estimate.
        for native in (10, 69, 70, 71, 90):
            storage = _storage(tmp_path)
            _write_bytes(storage._source_megatron_checkpoint, native)
            assert storage.validate_capacity()["reservation_bytes"] == max(80, native + 10)

    def test_lora_estimate_reserves_base_weights_plus_adapter_margin(self, tmp_path: Path) -> None:
        for hf, native in ((10, 90), (90, 10), (90, 90), (11, 7)):
            storage = _storage(tmp_path, lora=True)
            _write_bytes(storage.source_hf, hf)
            _write_bytes(storage._source_megatron_checkpoint, native)
            estimate = storage.validate_capacity()["reservation_bytes"]
            assert estimate == 6 * max(hf, native) // 5

    def test_capacity_refuses_only_when_no_source_can_size_a_pair(self, tmp_path: Path) -> None:
        root = tmp_path / "checkpoints"
        storage = CheckpointStorage(
            RetentionSettings(max_storage_bytes=1000, min_free_space_bytes=0),
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            source_hf=None,
            source_megatron=None,
            measure=_logical_bytes,
            disk_usage=lambda path: Usage(1000, 0, 1000),
        )

        with pytest.raises(ValueError, match="cannot estimate one paired checkpoint"):
            storage.validate_capacity()

    def test_source_measurement_follows_nested_symlinks(self, tmp_path: Path) -> None:
        # A Hugging Face snapshot holds links to blobs, and two names may share one blob.
        blob = tmp_path / "blob"
        blob.write_bytes(b"x" * 1_000_000)
        nested = tmp_path / "snapshot" / "nested"
        nested.mkdir(parents=True)
        for name in ("weights", "same-weights"):
            (nested / name).symlink_to(blob)
        measured = checkpoint_storage._allocated_bytes(nested.parent, follow_symlinks=True)
        blob_bytes = checkpoint_storage._allocated_bytes(blob)
        assert blob_bytes <= measured < 2 * blob_bytes

    @pytest.mark.parametrize("policy", ["latest", "best_reward"])
    def test_policy_ranks_pairs_but_always_protects_latest(self, tmp_path: Path, policy) -> None:
        # The newest pair has the worst reward. It must survive every amount of pressure.
        rewards = [9.0, None, 0.2, -1.0]
        _completed_storage(tmp_path, rewards)
        eligible = [0, 1, 2] if policy == "latest" else [1, 2, 0]
        for count in range(4):
            constrained = _storage(tmp_path, policy=policy, cap=100 * (5 - count))
            plan = constrained.validate_capacity(active_rollouts={3})
            assert not plan["blocked"]
            assert plan["delete"] == sorted(eligible[:count])
        # Apply the final plan and check the on-disk pairs as well as the dry-run order.
        with constrained.admit(rollout_id=4, active_rollouts={3}):
            for index in range(4):
                for path in constrained.pair_paths(index):
                    assert path.exists() is (index == 3)

    @pytest.mark.parametrize("protection", ["tracker", "source"])
    def test_recovery_pair_is_never_eligible_for_deletion(self, tmp_path: Path, protection: str) -> None:
        storage = _completed_storage(tmp_path, (None,) * 3)
        constrained = _storage(tmp_path, cap=300)
        if protection == "tracker":
            (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")
        else:
            constrained.source_hf, constrained.source_megatron = storage.pair_paths(0)

        plan = constrained.validate_capacity(active_rollouts={2})

        assert plan["delete"] == [1]

    def test_tracker_symlink_target_is_protected(self, tmp_path: Path) -> None:
        storage = _completed_storage(tmp_path, (None,) * 3)
        source = tmp_path / "tracker-source"
        source.mkdir()
        (source / "iter_0000000").symlink_to(storage.pair_paths(0)[1], target_is_directory=True)
        (source / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")
        constrained = _storage(tmp_path, cap=300)
        constrained.source_megatron = source.resolve()

        assert constrained.validate_capacity(active_rollouts={2})["delete"] == [1]

    def test_free_space_floor_reclaims_an_eligible_pair(self, tmp_path: Path) -> None:
        _completed_storage(tmp_path, (None,) * 2)

        constrained = _storage(tmp_path, free=150, min_free=100)
        plan = constrained.validate_capacity(active_rollouts={1})

        assert not plan["blocked"]
        assert plan["delete"] == [0]

    def test_admission_finishes_followup_reclamation(self, tmp_path: Path) -> None:
        storage = _completed_storage(tmp_path, (None,) * 3, min_free=100)
        frees = iter((150, 150, 250))

        def disk_usage(_path: Path) -> Usage:
            free = next(frees)
            return Usage(1000, 1000 - free, free)

        storage._disk_usage = disk_usage
        with storage.admit(rollout_id=3, active_rollouts={2}) as plan:
            assert not plan["blocked"] and plan["delete"] == []
        assert [int(record["rollout_id"]) for record in storage._records()[0]] == [2]

    def test_cataloged_pairs_are_not_recursively_remeasured(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path)
        _complete(storage, 0)
        storage._measure = lambda path: pytest.fail(f"unexpected measurement: {path}")
        assert not storage.validate_capacity(active_rollouts={0})["blocked"]

    def test_atomic_json_temp_cannot_clobber_symlink(self, tmp_path: Path) -> None:
        path, victim = tmp_path / "state.json", tmp_path / "victim"
        victim.write_text("safe", encoding="utf-8")
        predictable = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        predictable.symlink_to(victim)
        durable_io.write_json(path, {"ok": True})
        assert victim.read_text(encoding="utf-8") == "safe"
        assert durable_io.read_json(path) == {"ok": True}

    def test_tracker_temp_from_crash_is_ignored(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path)
        _complete(storage, 0)
        (storage.megatron_root / ".latest_checkpointed_iteration.txt.crash.tmp").write_text("0", encoding="utf-8")
        assert not _storage(tmp_path).validate_capacity(active_rollouts={0})["blocked"]

    def test_symlinked_checkpoint_root_is_rejected(self, tmp_path: Path) -> None:
        root, outside = tmp_path / "checkpoints", tmp_path / "outside"
        root.mkdir()
        outside.mkdir()
        (root / "hf").symlink_to(outside, target_is_directory=True)
        with pytest.raises(ValueError, match="under one checkpoint root"):
            CheckpointStorage(
                RetentionSettings(),
                hf_template=str(root / "hf" / "{rollout_id}"),
                megatron_root=root / "megatron",
            )

    def test_symlinked_storage_lock_is_rejected(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path)
        durable_io.mkdir_durable(storage.meta_root)
        storage.lock_path.symlink_to(tmp_path / "victim")
        with pytest.raises(OSError):
            storage.validate_capacity()

    def test_storage_lock_serializes_processes(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path)
        # Pytest workers have background threads; fork can inherit their locked synchronization state.
        context = multiprocessing.get_context("spawn")
        attempting, entered = (context.Event() for _ in range(2))
        process = context.Process(target=enter_storage_lock, args=(storage.root, attempting, entered))
        try:
            with storage._locked():
                process.start()
                assert attempting.wait(30)
                assert not entered.wait(0.1)
            assert entered.wait(30)
            process.join(30)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join(10)

    def test_unknown_and_symlinked_entries_are_protected_and_never_deleted(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path)
        _complete(storage, 0)
        unknown = storage.hf_root / "operator-copy"
        _write_bytes(unknown, 20)
        target = tmp_path / "outside"
        _write_bytes(target, 30)
        symlink = storage.megatron_root / "iter_0000009"
        symlink.symlink_to(target, target_is_directory=True)
        orphan = storage.hf_root / ".reef-delete-4-unowned"
        _write_bytes(orphan, 10)

        plan = _storage(tmp_path, cap=500).validate_capacity(active_rollouts={0})

        assert plan["blocked"]
        assert all(name in " ".join(plan["reasons"]) for name in (unknown.name, symlink.name, orphan.name))
        assert unknown.is_dir() and symlink.is_symlink() and target.is_dir()
        hf_target, _ = storage.pair_paths(1)
        hf_target.symlink_to(target, target_is_directory=True)
        with (
            pytest.raises(RuntimeError, match="target already exists"),
            storage.admit(rollout_id=1),
        ):
            pass

    def test_protected_pair_blocks_before_any_new_checkpoint_can_fit(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path)
        _complete(storage, 0)

        with _storage(tmp_path, cap=150).admit(rollout_id=1, active_rollouts={0}) as plan:
            assert plan["blocked"]
            assert "protected checkpoints" in " ".join(plan["reasons"])

    def test_oversized_completed_pair_stays_protected_and_blocks_later_jobs(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path, cap=250)
        with storage.admit(rollout_id=0) as plan:
            assert not plan["blocked"]
            hf, megatron = storage.pair_paths(0)
            _write_bytes(hf, 150)
            _write_bytes(megatron, 150)
            storage.complete("large", 0, reward=1.0)

        plan = storage.validate_capacity(active_rollouts={0})

        assert plan["blocked"]
        assert plan["delete"] == []

    @pytest.mark.parametrize("fault", ["rename", "remove"])
    def test_deletion_fault_is_reconciled_on_restart(self, tmp_path: Path, monkeypatch, fault: str) -> None:
        _completed_storage(tmp_path, (0.0, 1.0))
        crashing = _storage(tmp_path, cap=250)
        hf, megatron = crashing.pair_paths(0)

        if fault == "rename":
            replace = checkpoint_storage.os.replace

            def fail(source, target) -> None:
                if Path(source) == megatron:
                    raise OSError("crash during deletion")
                replace(source, target)

            monkeypatch.setattr(checkpoint_storage.os, "replace", fail)
        else:
            monkeypatch.setattr(
                checkpoint_storage.shutil,
                "rmtree",
                lambda path: (_ for _ in ()).throw(OSError("crash during deletion")),
            )
        with (
            pytest.raises(OSError, match="crash during deletion"),
            crashing.admit(rollout_id=2, active_rollouts={1}),
        ):
            pass

        record = checkpoint_storage.read_json(crashing._record_path(0))
        tombstone = crashing._tombstone_path(hf, 0, record["job_id"])
        assert record["status"] == "DELETING"
        assert tombstone.exists()
        assert fault != "rename" or megatron.exists()

        monkeypatch.undo()
        recovered = _storage(tmp_path, cap=250)
        plan = recovered.validate_capacity(active_rollouts={1})
        assert not recovered._record_path(0).exists()
        assert not tombstone.exists()
        assert not megatron.exists()
        assert not plan["blocked"]

    def test_reclamation_never_touches_unowned_sibling_storage(self, tmp_path: Path) -> None:
        storage = _completed_storage(tmp_path, (None,) * 2)
        artifacts = storage.root / "artifacts.git"
        _write_bytes(artifacts, 50)

        constrained = _storage(tmp_path, cap=250)
        with constrained.admit(rollout_id=2, active_rollouts={1}) as plan:
            assert not plan["blocked"]
            assert not constrained._record_path(0).exists()
            assert artifacts.is_dir()

    def test_corrupt_catalog_fails_closed(self, tmp_path: Path) -> None:
        storage = _storage(tmp_path)
        storage.records_root.mkdir(parents=True)
        (storage.records_root / "broken.json").write_text("{", encoding="utf-8")

        plan = storage.validate_capacity()

        assert plan["blocked"]
        assert "invalid checkpoint catalog" in " ".join(plan["reasons"])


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


@pytest.mark.integration
@pytest.mark.parametrize("free_bytes", [1 << 30, 0])
def test_preflight_checks_free_space_and_pins_actor_and_critic_paths(
    tmp_path: Path, monkeypatch, free_bytes: int
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        preflight,
        "CheckpointStorage",
        partial(CheckpointStorage, disk_usage=lambda path: Usage(1 << 30, (1 << 30) - free_bytes, free_bytes)),
    )
    _write_bytes(tmp_path / "source-hf", 10)
    args = slime_args(
        tmp_path,
        save="checkpoints/megatron",
        save_hf="~/checkpoints/hf/{rollout_id}",
        use_critic=True,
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
    assert args.critic_save == str(storage.critic_root) == f"{args.save}-critic"


@pytest.mark.integration
def test_a_deployment_that_names_no_model_pins_its_paths_without_a_capacity_check(tmp_path: Path) -> None:
    """Nothing estimates its checkpoint: each job's driver checks the storage with its scenario's model."""
    args = slime_args(tmp_path)
    with pytest.raises(ValueError, match="cannot estimate one paired checkpoint"):
        prepare_checkpoint_storage(args, RetentionSettings())
    storage = prepare_checkpoint_storage(args, RetentionSettings(), check_capacity=False)
    assert args.save == str(storage.megatron_root) == str(tmp_path / "checkpoints" / "megatron")


@pytest.mark.integration
@pytest.mark.parametrize("no_save_optim", [False, True])
def test_the_storage_of_a_run_records_whether_it_saves_the_optimizer_state(
    tmp_path: Path, monkeypatch, no_save_optim: bool
) -> None:
    monkeypatch.setattr(
        preflight, "CheckpointStorage", partial(CheckpointStorage, disk_usage=lambda path: Usage(1 << 30, 0, 1 << 30))
    )
    _write_bytes(tmp_path / "source-hf", 10)
    args = slime_args(tmp_path, hf_checkpoint=str(tmp_path / "source-hf"), no_save_optim=no_save_optim)
    storage = prepare_checkpoint_storage(args, RetentionSettings())
    _complete(storage, 0)
    assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, 0) is (not no_save_optim)


@pytest.mark.integration
def test_preflight_refuses_a_storage_that_cannot_hold_the_next_checkpoint(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    _complete(storage, 0)
    unknown = storage.hf_root / "operator-copy"
    _write_bytes(unknown, 20)
    args = slime_args(tmp_path, save_hf=storage.hf_template, save=str(storage.megatron_root))
    with pytest.raises(RuntimeError, match=r"checkpoint storage preflight blocked Slime's start: .*operator-copy"):
        prepare_checkpoint_storage(args, RetentionSettings())


@pytest.mark.integration
@pytest.mark.parametrize("corruption", ["missing", "other count", "other critic"])
def test_a_published_schedule_cannot_fall_back_to_a_rollout_estimate(tmp_path, corruption):
    from types import SimpleNamespace

    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import restore_scheduler_progress

    storage = _storage(tmp_path, critic=True, saves_optimizer=False)
    hf, actor, critic = storage.required_assets(3)
    for path in (hf, actor, critic):
        _write_bytes(path, 10)
    # The actor skipped an update. The critic trained a partial final batch.
    (actor / "reef_scheduler_samples.txt").write_text("0\n")
    (critic / "reef_scheduler_samples.txt").write_text("49\n")
    storage.complete("job", 3, reward=None)
    for path, count in [(actor, 0), (critic, 49)]:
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
        record.write_text("0\n" if path == critic else "49\n")
    args.load = str(path.parent)
    increments.clear()
    with pytest.raises(ValueError, match="scheduler"):
        restore_scheduler_progress(args, 4, scheduler)
    assert not increments
    with pytest.raises(ValueError, match="scheduler"):
        storage.complete("job", 3, reward=None)


@pytest.mark.integration
@pytest.mark.parametrize("retry_samples", [None, 0])
def test_staging_scheduler_progress_leaves_a_failed_native_save_retryable(tmp_path, retry_samples):
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = _completed_storage(tmp_path, [None], saves_optimizer=False)
    root = storage.megatron_root
    with storage.admit(rollout_id=1):
        save_scheduler_progress(root, 1, 16)
        # The writer stops before Megatron creates its iteration directory.
    with storage.admit(rollout_id=1) as plan:
        assert not plan["blocked"]
        # Some writers, including stateless Adam, do not stage a scheduler count.
        if retry_samples is not None:
            save_scheduler_progress(root, 1, retry_samples)
        hf, iteration = storage.pair_paths(1)
        _write_bytes(hf, 10)
        _write_bytes(iteration, 10)
        if retry_samples is not None:
            with pytest.raises(ValueError, match="tracker"):
                storage.complete("job", 1, reward=None)
            assert not storage.check_rollout_owner("job", 1)
        (root / checkpoint_storage.MEGATRON_TRACKER).write_text("1")
        # A fresh worker can load the native save before the driver records its completion.
        assert checkpoint_storage.saved_progress(root, 1) == (retry_samples, {})
        storage.complete("job", 1, reward=None)
        assert storage.check_rollout_owner("job", 1)
        assert checkpoint_storage.saved_progress(root, 1)[0] == retry_samples
    assert not storage.validate_capacity()["blocked"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("failure", "actor_samples", "critic_samples"),
    [
        ("tracker", 0, 17),
        ("critic count", 0, 17),
        ("lost acknowledgment", 0, 17),
        ("lost acknowledgment", None, 17),
        ("lost acknowledgment", 0, None),
    ],
)
def test_recovery_checks_the_save_receipt_before_admitting_another_rollout(
    tmp_path, monkeypatch, failure, actor_samples, critic_samples
):
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = _storage(tmp_path, critic=True)
    complete = storage.complete

    def interrupt(*args, **kwargs):
        if failure == "lost acknowledgment":
            complete(*args, **kwargs)
        raise OSError("interrupted publication")

    with storage.admit(rollout_id=1):
        hf, actor, critic = storage.required_assets(1)
        _write_bytes(hf, 10)
        for path, samples in ((actor, actor_samples), (critic, critic_samples)):
            if samples is not None:
                save_scheduler_progress(path.parent, 1, samples)
            _write_bytes(path, 10)
            (path.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("1")
        monkeypatch.setattr(storage, "complete", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            storage.record_saved("job", 1, reward=0.75, schedule_state=None)

    restarted = _storage(tmp_path, critic=True)
    if failure == "lost acknowledgment":
        record_path = storage._record_path(1)
        record = durable_io.read_json(record_path)
        for change in ({"has_optimizer_state": False}, {"schedule_state": {"completed_steps": 1}}):
            durable_io.write_json(record_path, {**record, **change})
            with pytest.raises(CheckpointStorageError, match="receipt"):
                restarted.validate_capacity()
        durable_io.write_json(record_path, record)
    if failure == "tracker":
        tracker = actor.parent / checkpoint_storage.MEGATRON_TRACKER
        tracker.write_text("2")
        with pytest.raises(CheckpointStorageError, match="tracker"):
            restarted.validate_capacity()
        tracker.write_text("1")
    if failure == "critic count":
        save_scheduler_progress(critic.parent, 1, 18)
        with pytest.raises(CheckpointStorageError, match="receipt"):
            restarted.validate_capacity()
        save_scheduler_progress(critic.parent, 1, 17)
    assert not restarted.validate_capacity()["blocked"]
    assert restarted.check_rollout_owner("job", 1)
    assert checkpoint_storage.saved_progress(actor.parent, 1)[0] == actor_samples
    count, record = checkpoint_storage.saved_progress(critic.parent, 1)
    assert count == critic_samples and record["reward"] == 0.75
    assert not restarted.validate_capacity()["blocked"]

    # A role that published no count cannot acquire one after the receipt was cleared.
    if actor_samples is None or critic_samples is None:
        missing = actor if actor_samples is None else critic
        (missing / "reef_scheduler_samples.txt").write_text("0\n")
        with pytest.raises(ValueError, match="scheduler"):
            checkpoint_storage.saved_progress(missing.parent, 1)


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

    storage = _storage(tmp_path, **before)
    complete = storage.complete

    def interrupt(*args, **kwargs):
        if published:
            complete(*args, **kwargs)
        raise OSError("interrupted publication")

    with storage.admit(rollout_id=1):
        hf, *iterations = storage.required_assets(1)
        _write_bytes(hf, 10)
        for path in iterations:
            save_scheduler_progress(path.parent, 1, 16)
            _write_bytes(path, 10)
            (path.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("1")
        monkeypatch.setattr(storage, "complete", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            storage.record_saved("job", 1, reward=0.75, schedule_state=None)

    restarted = _storage(tmp_path, **after)
    assert not restarted.validate_capacity()["blocked"]
    assert not restarted.receipt_path.exists()
    record = durable_io.read_json(storage._record_path(1))
    assert record["has_optimizer_state"] is before.get("saves_optimizer", True)
    # The record covers every role that the earlier driver saved, also one that this driver does not train.
    assert record["scheduler_samples"] == {path.parent.name: 16 for path in iterations}
    assert record["bytes"] == sum(_logical_bytes(path) for path in (hf, *iterations))
    # A further restart with the original settings must not republish or reinterpret that receipt.
    assert not _storage(tmp_path, **before).validate_capacity()["blocked"]
    assert durable_io.read_json(storage._record_path(1)) == record


@pytest.mark.integration
@pytest.mark.parametrize("name", ["other/iter_0000002", "../iter_0000001", "iter_0000001"])
def test_a_save_receipt_cannot_name_an_asset_outside_the_rollout(tmp_path, name):
    storage = _storage(tmp_path)
    with storage.admit(rollout_id=1):
        hf, actor = storage.pair_paths(1)
        _write_bytes(hf, 10)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("1")
    receipt = {
        "job_id": "job",
        "rollout_id": 1,
        "has_optimizer_state": True,
        "assets": {**storage.saved_assets(1, (hf, actor)), name: None},
        "reward": None,
        "schedule_state": None,
    }
    durable_io.write_json(storage.receipt_path, receipt)
    with pytest.raises(CheckpointStorageError, match="receipt"):
        storage.validate_capacity()
    assert not storage.check_rollout_owner("job", 1)


@pytest.mark.integration
@pytest.mark.parametrize("with_critic", [False, True])
def test_intent_case1_cleans_partial_save_before_megatron_tracker_updates(tmp_path: Path, with_critic: bool) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = _storage(tmp_path, critic=with_critic)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf, actor, *critics = storage.required_assets(0)
        _write_bytes(hf, 10)
        _write_bytes(storage.hf_root / ".reef-staging-0", 5)
        _write_bytes(storage.hf_root / f".{hf.name}.{'a' * 32}.tmp", 5)
        _write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, 8)
        for critic in critics:
            _write_bytes(critic, 10)
            save_scheduler_progress(critic.parent, 0, 4)

    restarted = _storage(tmp_path, critic=with_critic)
    plan = restarted.validate_capacity()
    assert not plan["blocked"], plan
    assert not restarted.intent_path.exists()
    for path in storage.required_assets(0):
        assert not path.exists(), path
    assert list(storage.hf_root.iterdir()) == []
    assert not checkpoint_storage.pending_scheduler_path(storage.megatron_root, 0).exists()
    if with_critic:
        assert storage.critic_root is not None
        assert not checkpoint_storage.pending_scheduler_path(storage.critic_root, 0).exists()
    with restarted.admit(rollout_id=0) as retry_plan:
        assert not retry_plan["blocked"], retry_plan


@pytest.mark.integration
def test_intent_case1_finishes_cleanup_when_tombstone_survived_crash(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None)
        hf, actor = storage.pair_paths(0)
        _write_bytes(hf, 10)
        _write_bytes(actor, 10)
        tombstone = storage._tombstone_path(hf, 0, "job-0")
        os.replace(hf, tombstone)

    restarted = _storage(tmp_path)
    assert not restarted.validate_capacity()["blocked"]
    assert not restarted.intent_path.exists()
    assert not tombstone.exists()
    assert not actor.exists()


@pytest.mark.integration
@pytest.mark.parametrize("saves_optimizer", [True, False])
@pytest.mark.parametrize("with_critic", [False, True])
def test_intent_case2_promotes_complete_save_before_saved_receipt(
    tmp_path: Path, saves_optimizer: bool, with_critic: bool
) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = _storage(tmp_path, saves_optimizer=saves_optimizer, critic=with_critic)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.75, schedule_state={"completed_steps": 1})
        hf, *iterations = storage.required_assets(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        for path in iterations:
            save_scheduler_progress(path.parent, 0, 12)
            _write_bytes(path, 10)
            (path.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    # Restart with opposite optimizer and critic settings; the pre-save intent stays authoritative.
    # Without jobs_root (constructor preflight), Case-2 stays pending rather than publishing prematurely.
    preflight_storage = _storage(tmp_path, saves_optimizer=not saves_optimizer, critic=False)
    preflight_plan = preflight_storage.validate_capacity()
    assert not preflight_plan["blocked"], preflight_plan
    assert preflight_storage.intent_path.exists()
    assert not preflight_storage.check_rollout_owner("job-0", 0)

    # With jobs_root and a resumable owner (no result.json), reconciliation publishes Case-2.
    restarted = _storage(tmp_path, saves_optimizer=not saves_optimizer, critic=False, jobs_root=tmp_path / "jobs")
    plan = restarted.validate_capacity()
    assert not plan["blocked"], plan
    assert not restarted.intent_path.exists()
    assert restarted.check_rollout_owner("job-0", 0)
    assert checkpoint_storage.checkpoint_has_optimizer_state(restarted.megatron_root, 0) is saves_optimizer
    record = durable_io.read_json(restarted._record_path(0))
    assert record["reward"] == 0.75
    assert record["schedule_state"] == {"completed_steps": 1}
    assert record["scheduler_samples"] == {path.parent.name: 12 for path in iterations}


@pytest.mark.integration
@pytest.mark.parametrize("hf_state", ["missing", "unmarked", "corrupt_marker"])
@pytest.mark.parametrize("saves_optimizer", [True, False])
def test_intent_case3_keeps_committed_actor_and_cleans_incomplete_hf(
    tmp_path: Path, hf_state: str, saves_optimizer: bool
) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = _storage(tmp_path, critic=True, saves_optimizer=saves_optimizer)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.25, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        _write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, 16)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        _write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, 0, 16)
        _write_bytes(storage.hf_root / ".reef-staging-0", 5)
        if hf_state != "missing":
            _write_bytes(hf, 10)
        if hf_state == "corrupt_marker":
            (hf / checkpoint_storage.HF_COMPLETE_MARKER).write_text("{", encoding="utf-8")

    restarted = _storage(tmp_path, critic=True, saves_optimizer=not saves_optimizer)
    plan = restarted.validate_capacity()
    assert not plan["blocked"], plan
    assert restarted.intent_path.exists()
    assert not hf.exists()
    assert not (storage.hf_root / ".reef-staging-0").exists()
    assert actor.is_dir()
    assert not critic.exists()
    assert not checkpoint_storage.pending_scheduler_path(critic.parent, 0).exists()
    assert checkpoint_storage.checkpoint_has_optimizer_state(restarted.megatron_root, 0) is saves_optimizer
    assert checkpoint_storage.is_optimizer_state_loaded(restarted.megatron_root, 0, saves_optimizer) is saves_optimizer
    with (
        pytest.raises(CheckpointStorageError, match=r"rollout 0 of job job-0.*incomplete"),
        restarted.admit(rollout_id=1),
    ):
        pass
    with pytest.raises(CheckpointStorageError, match="incomplete"):
        restarted.finish_pending_save("job-0", 0)

    _write_bytes(hf, 10)
    checkpoint_storage.write_hf_export_marker(hf, 0)
    restarted.finish_pending_save("job-0", 0)
    assert not restarted.intent_path.exists()
    assert restarted.check_rollout_owner("job-0", 0)
    assert checkpoint_storage.checkpoint_has_optimizer_state(restarted.megatron_root, 0) is saves_optimizer
    assert checkpoint_storage.saved_progress(actor.parent, 0)[0] == 16


@pytest.mark.integration
def test_intent_case2_omits_uncommitted_critic_without_blocking(tmp_path: Path) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    storage = _storage(tmp_path, critic=True)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        _write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        # Critic save started but never updated its tracker.
        _write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, 0, 10)

    restarted = _storage(tmp_path, critic=True, jobs_root=tmp_path / "jobs")
    assert not restarted.validate_capacity()["blocked"]
    assert not restarted.intent_path.exists()
    assert restarted.check_rollout_owner("job-0", 0)
    assert not critic.exists()
    assert not checkpoint_storage.pending_scheduler_path(critic.parent, 0).exists()
    record = durable_io.read_json(restarted._record_path(0))
    assert record["scheduler_samples"] == {actor.parent.name: 10}


@pytest.mark.integration
def test_record_saved_refuses_unmarked_hf_when_intent_is_active(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None)
        hf, actor = storage.pair_paths(0)
        _write_bytes(hf, 10)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        with pytest.raises(CheckpointStorageError, match="incomplete"):
            storage.record_saved("job-0", 0, reward=None, schedule_state=None)


@pytest.mark.integration
@pytest.mark.parametrize("recover", [False, True])
def test_receipt_replay_also_clears_stale_save_intent(tmp_path: Path, monkeypatch, recover: bool) -> None:
    schedule = {"completed_steps": 2}
    publication = {"step": 2, "metrics": {"loss": 0.5}, "objective": "sft", "algorithm_state": {"steps": 1}}
    storage = _storage(tmp_path)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=1.0, schedule_state=schedule, publication=publication)
        hf, actor = storage.pair_paths(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        monkeypatch.setattr(storage, "complete", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError, match="crash"):
            if recover:
                storage.finish_pending_save("job-0", 0)
            else:
                storage.record_saved("job-0", 0, reward=1.0, schedule_state=schedule)

    assert storage.receipt_path.exists() and storage.intent_path.exists()
    restarted = _storage(tmp_path)
    assert not restarted.validate_capacity()["blocked"]
    assert not restarted.receipt_path.exists()
    assert not restarted.intent_path.exists()
    assert restarted.check_rollout_owner("job-0", 0)
    record = restarted.completed_record("job-0", 0)
    assert record["reward"] == 1.0
    assert record["schedule_state"] == schedule
    assert record["publication"] == publication
    assert "publication_result" not in record


@pytest.mark.integration
@pytest.mark.parametrize("bad_asset", ["../iter_0000000", "other/iter_0000001", "megatron/iter_0000000"])
def test_save_intent_rejects_unsafe_or_duplicate_assets(tmp_path: Path, bad_asset: str) -> None:
    storage = _storage(tmp_path)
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
    with pytest.raises(CheckpointStorageError, match="save intent"):
        storage.validate_capacity()


@pytest.mark.integration
def test_legacy_complete_record_without_hf_marker_remains_valid(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    _complete(storage, 0)
    assert not (storage.pair_paths(0)[0] / checkpoint_storage.HF_COMPLETE_MARKER).exists()
    assert not storage.validate_capacity()["blocked"]


@pytest.mark.integration
def test_symlinked_save_intent_and_hf_marker_fail_closed(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    durable_io.mkdir_durable(storage.meta_root)
    storage.intent_path.symlink_to(tmp_path / "victim")
    with pytest.raises(CheckpointStorageError, match="save intent"):
        storage.validate_capacity()
    storage.intent_path.unlink()

    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None)
        hf, actor = storage.pair_paths(0)
        _write_bytes(hf, 10)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        (hf / checkpoint_storage.HF_COMPLETE_MARKER).symlink_to(tmp_path / "victim")
    with pytest.raises(CheckpointStorageError, match="missing or unsafe"):
        storage.validate_capacity()


@pytest.mark.integration
def test_hf_export_complete_rejects_marker_copied_from_another_directory(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    # Keep the marker in a separate directory so _source_estimate stays unchanged.
    origin_hf = tmp_path / "origin-hf"
    _write_bytes(origin_hf, 10)
    checkpoint_storage.write_hf_export_marker(origin_hf, 0)
    assert checkpoint_storage.hf_export_complete(origin_hf, 0)

    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf, actor = storage.pair_paths(0)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        _write_bytes(hf, 10)
        (hf / checkpoint_storage.HF_COMPLETE_MARKER).write_text(
            (origin_hf / checkpoint_storage.HF_COMPLETE_MARKER).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    assert not checkpoint_storage.hf_export_complete(hf, 0)
    restarted = _storage(tmp_path)
    assert not restarted.validate_capacity()["blocked"]
    assert restarted.intent_path.exists()
    assert not hf.exists()
    assert actor.is_dir()

    # A legacy marker with no directory field is also rejected rather than trusting a partial export.
    _write_bytes(hf, 10)
    durable_io.write_json(hf / checkpoint_storage.HF_COMPLETE_MARKER, {"version": 1, "rollout_id": 0})
    assert not checkpoint_storage.hf_export_complete(hf, 0)


@pytest.mark.integration
def test_intent_case3_credits_committed_pending_assets_in_free_space(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    source_hf = tmp_path / "source-hf"
    # Non-LoRA with optimizer state reserves 8 * source_hf = 1,000 bytes.
    _write_bytes(source_hf, 125)

    def make_storage(*, cap: int, free: int) -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=0),
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            source_hf=source_hf,
            measure=_logical_bytes,
            disk_usage=lambda path: Usage(2000, 2000 - free, free),
            saves_optimizer=True,
        )

    storage = make_storage(cap=1000, free=1000)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf, actor = storage.pair_paths(0)
        _write_bytes(actor, 800)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    # Free-space floor still blocks when free space is below the remaining 200B reservation.
    tight_short = make_storage(cap=1000, free=199).validate_capacity()
    assert tight_short["blocked"]
    assert "checkpoint reservation would violate the filesystem free-space floor" in tight_short["reasons"]

    # Managed cap still enforces the full 1,000B reservation even with 800B already committed.
    cap_short = make_storage(cap=999, free=200).validate_capacity()
    assert cap_short["blocked"]
    assert "protected checkpoints plus reservation exceed the managed storage cap" in cap_short["reasons"]

    # 800B actor is already committed on disk, leaving 200B free to match the remaining 200B reservation.
    restarted = make_storage(cap=1000, free=200)
    plan = restarted.validate_capacity()
    assert not plan["blocked"], plan
    assert plan["reservation_bytes"] == 1000

    # Writing the remaining 100B HF export and publishing succeeds.
    _write_bytes(hf, 100)
    checkpoint_storage.write_hf_export_marker(hf, 0)
    restarted.finish_pending_save("job-0", 0)
    assert not restarted.intent_path.exists()
    assert restarted.check_rollout_owner("job-0", 0)

    # Verify the eviction budget credits committed pending assets without weakening the managed cap.
    root2 = tmp_path / "checkpoints-bounds"
    source_hf2 = tmp_path / "source-hf-2"
    _write_bytes(source_hf2, 125)

    def make_storage2(*, cap: int, free: int) -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=0),
            hf_template=str(root2 / "hf" / "{rollout_id}"),
            megatron_root=root2 / "megatron",
            source_hf=source_hf2,
            measure=_logical_bytes,
            disk_usage=lambda path: Usage(4000, 4000 - free, free),
            saves_optimizer=True,
        )

    storage2 = make_storage2(cap=3000, free=3000)
    for rollout_id, reward in ((0, 0.1), (1, 0.2)):
        with storage2.admit(rollout_id=rollout_id):
            hf_i, actor_i = storage2.pair_paths(rollout_id)
            _write_bytes(hf_i, 100)
            checkpoint_storage.write_hf_export_marker(hf_i, rollout_id)
            _write_bytes(actor_i, 400)
            (actor_i.parent / checkpoint_storage.MEGATRON_TRACKER).write_text(str(rollout_id), encoding="utf-8")
            storage2.complete("job-0", rollout_id, reward=reward)
    kept_size = int(durable_io.read_json(storage2._record_path(1))["bytes"])
    with storage2.admit(rollout_id=2):
        storage2.begin_save("job-0", 2, reward=0.3, schedule_state=None)
        _hf2, actor2 = storage2.pair_paths(2)
        _write_bytes(actor2, 800)
        (actor2.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("2", encoding="utf-8")

    cap_short2 = make_storage2(cap=kept_size + 1000 - 1, free=200).validate_capacity()
    assert cap_short2["blocked"]
    assert "protected checkpoints plus reservation exceed the managed storage cap" in cap_short2["reasons"]

    # budget = min(3000 - 1000, 200 + live_bytes - 200 - 0) = live_bytes, so unprotected rollout 0 is kept.
    budget_ok = make_storage2(cap=3000, free=200).validate_capacity()
    assert not budget_ok["blocked"], budget_ok
    assert budget_ok["delete"] == []


@pytest.mark.integration
def test_write_hf_export_marker_fsyncs_files_and_dirs_before_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "nt":
        pytest.skip("POSIX fsync test")
    output = tmp_path / "hf" / "0"
    nested = output / "nested"
    nested.mkdir(parents=True)
    shard = output / "model.safetensors"
    index = output / "model.safetensors.index.json"
    nested_file = nested / "config.json"
    shard.write_bytes(b"weights")
    index.write_text("{}", encoding="utf-8")
    nested_file.write_text("{}", encoding="utf-8")
    marker = output / checkpoint_storage.HF_COMPLETE_MARKER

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

    checkpoint_storage.write_hf_export_marker(output, 0)

    assert checkpoint_storage.hf_export_complete(output, 0)
    assert [path for path in synced_before_marker if not path.name.startswith(".reef-complete.")] == [
        nested_file,
        nested,
        shard,
        index,
        output,
        output.parent,
    ]


@pytest.mark.integration
def test_intent_case3_charges_measured_pending_bytes_against_managed_cap(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    source_hf = tmp_path / "source-hf"
    # Non-LoRA with optimizer state reserves 8 * source_hf = 1,000 bytes.
    _write_bytes(source_hf, 125)

    def make_storage(*, cap: int, free: int) -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=0),
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            source_hf=source_hf,
            measure=_logical_bytes,
            disk_usage=lambda path: Usage(2000, 2000 - free, free),
            saves_optimizer=True,
        )

    storage = make_storage(cap=2000, free=2000)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        _hf, actor = storage.pair_paths(0)
        _write_bytes(actor, 1500)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    # 1,500B already committed exceeds a 1,000B cap even with 0B remaining free-space reservation.
    over_cap = make_storage(cap=1000, free=0).validate_capacity()
    assert over_cap["blocked"]
    assert "protected checkpoints plus reservation exceed the managed storage cap" in over_cap["reasons"]
    assert "checkpoint reservation would violate the filesystem free-space floor" not in over_cap["reasons"]

    at_cap = make_storage(cap=1500, free=0).validate_capacity()
    assert not at_cap["blocked"], at_cap


@pytest.mark.integration
@pytest.mark.parametrize("with_prior_complete", [True, False])
def test_intent_case3_terminal_owner_discards_assets_and_restores_trackers(
    tmp_path: Path, with_prior_complete: bool
) -> None:
    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    jobs_root = tmp_path / "jobs"
    root = tmp_path / "checkpoints"
    source_hf = tmp_path / "source-hf"
    _write_bytes(source_hf, 125)

    def make_storage() -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=100_000, min_free_space_bytes=0),
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            critic_root=root / "critic",
            source_hf=source_hf,
            measure=_logical_bytes,
            disk_usage=lambda path: Usage(200_000, 0, 200_000),
            critic_save_interval=2,
            saves_optimizer=True,
            jobs_root=jobs_root,
        )

    storage = make_storage()
    if with_prior_complete:
        # With critic_save_interval=2, rollouts 0 and 2 save actor only while rollout 1 also saves critic.
        for rollout_id in (0, 1, 2):
            with storage.admit(rollout_id=rollout_id):
                assets = storage.required_assets(rollout_id)
                _write_bytes(assets[0], 10)
                checkpoint_storage.write_hf_export_marker(assets[0], rollout_id)
                for iteration in assets[1:]:
                    _write_bytes(iteration, 10)
                    (iteration.parent / checkpoint_storage.MEGATRON_TRACKER).write_text(
                        str(rollout_id), encoding="utf-8"
                    )
                storage.complete("job-0", rollout_id, reward=0.1 * (rollout_id + 1))
        abandoned = 3
    else:
        abandoned = 0

    # Force a critic asset on the abandoned rollout so both actor and critic trackers advance.
    critic_storage = CheckpointStorage(
        RetentionSettings(max_storage_bytes=100_000, min_free_space_bytes=0),
        hf_template=str(root / "hf" / "{rollout_id}"),
        megatron_root=root / "megatron",
        critic_root=root / "critic",
        source_hf=source_hf,
        measure=_logical_bytes,
        disk_usage=lambda path: Usage(200_000, 0, 200_000),
        critic_save_interval=1,
        saves_optimizer=True,
        jobs_root=jobs_root,
    )
    with critic_storage.admit(rollout_id=abandoned):
        critic_storage.begin_save("job-owner", abandoned, reward=0.9, schedule_state=None)
        hf, actor, critic = critic_storage.required_assets(abandoned)
        _write_bytes(hf, 10)
        _write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, abandoned, 12)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text(str(abandoned), encoding="utf-8")
        _write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, abandoned, 12)
        (critic.parent / checkpoint_storage.MEGATRON_TRACKER).write_text(str(abandoned), encoding="utf-8")
        _write_bytes(storage.hf_root / f".reef-staging-{abandoned}", 5)

    # Non-terminal (resumable) owner keeps committed assets and intent protected.
    resumable = make_storage()
    assert not resumable.validate_capacity()["blocked"]
    assert resumable.intent_path.exists()
    assert not hf.exists()
    assert actor.is_dir()
    assert critic.is_dir()
    assert checkpoint_storage.latest_megatron_iteration(actor.parent) == abandoned
    assert checkpoint_storage.latest_megatron_iteration(critic.parent) == abandoned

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
    assert not checkpoint_storage.pending_scheduler_path(actor.parent, abandoned).exists()
    assert not checkpoint_storage.pending_scheduler_path(critic.parent, abandoned).exists()

    if with_prior_complete:
        assert checkpoint_storage.latest_megatron_iteration(actor.parent) == 2
        assert checkpoint_storage.latest_megatron_iteration(critic.parent) == 1
        assert reconciled.check_rollout_owner("job-0", 0)
        assert reconciled.check_rollout_owner("job-0", 1)
        assert reconciled.check_rollout_owner("job-0", 2)
    else:
        assert checkpoint_storage.latest_megatron_iteration(actor.parent) is None
        assert checkpoint_storage.latest_megatron_iteration(critic.parent) is None
        assert not (actor.parent / checkpoint_storage.MEGATRON_TRACKER).exists()
        assert not (critic.parent / checkpoint_storage.MEGATRON_TRACKER).exists()

    with reconciled.admit(rollout_id=abandoned) as admit_plan:
        assert not admit_plan["blocked"], admit_plan


@pytest.mark.integration
def test_intent_case2_terminal_owner_discards_assets_and_allows_base_start(tmp_path: Path) -> None:
    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.reef_adapters.startup import check_start_in_save_root

    jobs_root = tmp_path / "jobs"
    storage = _storage(tmp_path, critic=True, saves_optimizer=True, jobs_root=jobs_root)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-owner", 0, reward=0.8, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        _write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, 8)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        _write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, 0, 8)
        (critic.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    durable_io.write_json(
        jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
    )

    # Without jobs_root, ownership cannot be checked, so Case-2 stays pending and nothing is published or deleted.
    preflight_storage = _storage(tmp_path, critic=True, saves_optimizer=True)
    preflight_plan = preflight_storage.validate_capacity()
    assert not preflight_plan["blocked"], preflight_plan
    assert preflight_storage.intent_path.exists()
    assert not preflight_storage.check_rollout_owner("job-owner", 0)
    assert hf.is_dir()
    assert actor.is_dir()
    assert critic.is_dir()
    assert checkpoint_storage.latest_megatron_iteration(actor.parent) == 0

    # With jobs_root set and terminal owner, reconciliation discards the HF export, native checkpoints, and tracker.
    reconciled = _storage(tmp_path, critic=True, saves_optimizer=True, jobs_root=jobs_root)
    assert reconciled.terminal_intent_clears_tracker()
    plan = reconciled.validate_capacity()
    assert not plan["blocked"], plan
    assert not reconciled.intent_path.exists()
    assert not reconciled.check_rollout_owner("job-owner", 0)
    assert not hf.exists()
    assert not actor.exists()
    assert not critic.exists()
    assert not checkpoint_storage.pending_scheduler_path(actor.parent, 0).exists()
    assert not checkpoint_storage.pending_scheduler_path(critic.parent, 0).exists()
    assert checkpoint_storage.latest_megatron_iteration(actor.parent) is None
    assert checkpoint_storage.latest_megatron_iteration(critic.parent) is None
    assert not (actor.parent / checkpoint_storage.MEGATRON_TRACKER).exists()
    assert not (critic.parent / checkpoint_storage.MEGATRON_TRACKER).exists()
    assert check_start_in_save_root(actor.parent, None, None) is False


@pytest.mark.integration
@pytest.mark.parametrize("state", ["unpublished_case2", "unpublished_case3", "published_complete", "deleting_record"])
def test_terminal_intent_clears_tracker_rejects_published_tracked_rollout(tmp_path: Path, state: str) -> None:
    from reef.train.local_jobs import RESULT_FILE

    jobs_root = tmp_path / "jobs"
    storage = _storage(tmp_path, saves_optimizer=True, jobs_root=jobs_root)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-owner", 0, reward=0.5, schedule_state=None)
        hf, actor = storage.pair_paths(0)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        if state != "unpublished_case3":
            _write_bytes(hf, 10)
            checkpoint_storage.write_hf_export_marker(hf, 0)
        if state in {"published_complete", "deleting_record"}:
            storage.complete("job-owner", 0, reward=0.5)
        if state == "deleting_record":
            record = durable_io.read_json(storage._record_path(0))
            assert record is not None
            durable_io.write_json(storage._record_path(0), {**record, "status": "DELETING"})

    durable_io.write_json(
        jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
    )
    expected = state in {"unpublished_case2", "unpublished_case3"}
    assert storage.terminal_intent_clears_tracker() is expected

    if state == "published_complete":
        plan = storage.validate_capacity()
        assert not plan["blocked"], plan
        assert not storage.intent_path.exists()
        assert actor.is_dir()
        assert checkpoint_storage.latest_megatron_iteration(actor.parent) == 0


@pytest.mark.integration
def test_validate_capacity_without_reconcile_preserves_pending_and_defers_pending_space(tmp_path: Path) -> None:
    import shutil

    from reef.train.local_jobs import RESULT_FILE
    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress

    jobs_root = tmp_path / "jobs"
    source_hf = tmp_path / "source-hf"
    _write_bytes(source_hf, 10)  # non-LoRA w/ critic & optimizer reserves 8 * 10 * 2 = 160 bytes
    root = tmp_path / "checkpoints"

    def make_storage(*, cap: int = 200, free: int = 100, min_free: int = 0) -> CheckpointStorage:
        return CheckpointStorage(
            RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=min_free),
            hf_template=str(root / "hf" / "{rollout_id}"),
            megatron_root=root / "megatron",
            critic_root=root / "critic",
            source_hf=source_hf,
            measure=_logical_bytes,
            disk_usage=lambda _path: Usage(1000, 1000 - free, free),
            critic_save_interval=1,
            saves_optimizer=True,
            jobs_root=jobs_root,
        )

    storage = make_storage()
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        _write_bytes(hf, 30)
        _write_bytes(actor, 30)
        _write_bytes(critic, 80)
        staging = storage.hf_root / ".reef-staging-0"
        _write_bytes(staging, 10)
        tmp_export = storage.hf_root / f".0.{'a' * 32}.tmp"
        _write_bytes(tmp_export, 10)
        save_scheduler_progress(actor.parent, 0, 4)
        pending_file = checkpoint_storage.pending_scheduler_path(actor.parent, 0)

    # Free=0 would fail reservation=160, except 160 bytes belong to pending save files.
    plan = make_storage(cap=160, free=0).validate_capacity(reconcile=False)
    assert not plan["blocked"], plan
    assert storage.intent_path.exists()
    assert hf.is_dir() and actor.is_dir() and critic.is_dir()
    assert staging.is_dir() and tmp_export.is_dir() and pending_file.is_file()

    # Genuine free-space deficit beyond pending save bytes still blocks.
    short = make_storage(cap=160, free=0, min_free=1).validate_capacity(reconcile=False)
    assert short["blocked"]
    assert "filesystem free-space floor" in "; ".join(short["reasons"])

    # Unrelated unowned assets still block non-destructive preflight.
    unknown = storage.hf_root / "operator-copy"
    _write_bytes(unknown, 5)
    with_unknown = make_storage(cap=200, free=100).validate_capacity(reconcile=False)
    assert with_unknown["blocked"]
    assert "operator-copy" in "; ".join(with_unknown["reasons"])
    shutil.rmtree(unknown)

    # Symlinked pending asset is not silently ignored.
    real_hf = tmp_path / "external-hf"
    _write_bytes(real_hf, 5)
    shutil.rmtree(hf)
    hf.symlink_to(real_hf)
    symlink_plan = make_storage(cap=200, free=100).validate_capacity(reconcile=False)
    assert symlink_plan["blocked"]
    assert str(hf) in "; ".join(symlink_plan["reasons"])
    hf.unlink()
    _write_bytes(hf, 30)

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
            _write_bytes(path, 20)
        (actor0.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        (critic0.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        storage.complete("job-0", 0, reward=0.5)
    record0 = durable_io.read_json(storage._record_path(0))
    assert record0 is not None
    durable_io.write_json(storage._record_path(0), {**record0, "status": "DELETING"})
    tombstones = []
    for path in storage.asset_paths(0):
        tombstone = storage._tombstone_path(path, 0, "job-0")
        os.replace(path, tombstone)
        tombstones.append(tombstone)
    deleting_plan = make_storage(cap=200, free=200).validate_capacity(reconcile=False)
    assert not deleting_plan["blocked"], deleting_plan
    assert all(path.exists() for path in tombstones)
    assert not make_storage(cap=200, free=200).validate_capacity(reconcile=True)["blocked"]
    assert all(not path.exists() for path in tombstones)

    # Pending saved.json receipt is preserved and recognized without reconcile.
    with make_storage(cap=220, free=200).admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf0, actor0, critic0 = storage.required_assets(0)
        for path in (hf0, actor0, critic0):
            _write_bytes(path, 20)
        (actor0.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        (critic0.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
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
    receipt_plan = make_storage(cap=160, free=100).validate_capacity(reconcile=False)
    assert not receipt_plan["blocked"], receipt_plan
    assert storage.receipt_path.exists() and storage.intent_path.exists()
    assert not storage.check_rollout_owner("job-0", 0)
    assert not make_storage(cap=220, free=200).validate_capacity(reconcile=True)["blocked"]
    assert not storage.receipt_path.exists() and not storage.intent_path.exists()
    assert storage.check_rollout_owner("job-0", 0)

    # Case-3 terminal save exceeding capacity (60B kept + 190B actor > 220B cap) passes non-destructive
    # preflight and cleans up on reconcile=True.
    durable_io.write_json(
        jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
    )
    with make_storage(cap=220, free=200).admit(rollout_id=1):
        storage.begin_save("job-owner", 1, reward=0.9, schedule_state=None)
        hf1, actor1, critic1 = storage.required_assets(1)
        _write_bytes(hf1, 20)
        _write_bytes(actor1, 190)
        _write_bytes(critic1, 20)
        (actor1.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("1", encoding="utf-8")
    case3_preflight = make_storage(cap=220, free=0).validate_capacity(reconcile=False)
    assert not case3_preflight["blocked"], case3_preflight
    assert storage.intent_path.exists() and hf1.is_dir() and actor1.is_dir() and critic1.is_dir()
    case3_reconciled = make_storage(cap=220, free=160).validate_capacity(reconcile=True)
    assert not case3_reconciled["blocked"], case3_reconciled
    assert not storage.intent_path.exists() and not hf1.exists() and not actor1.exists() and not critic1.exists()
    assert checkpoint_storage.latest_megatron_iteration(actor1.parent) == 0


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    steps=st.integers(0, 1),
    objective=st.sampled_from(["sft", "grpo", "opd"]),
    mutation=st.sampled_from(["type_bool", "steps", "objective", "schedule", "symlink"]),
)
def test_publish_saved_checkpoint_rejects_mutated_or_type_confused_start_before_acknowledging(
    steps: int, objective: str, mutation: str
) -> None:
    """Retry publication refuses a mutated, type-confused, or symlinked start before acknowledging it."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        storage = _storage(root)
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
            _write_bytes(hf, 10)
            checkpoint_storage.write_hf_export_marker(hf, 0)
            _write_bytes(actor, 90)
            (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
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
        publish_saved_checkpoint(
            storage,
            "job-0",
            0,
            2,
            publish_checkpoint=lambda job_id, _checkpoint: (offered.append(job_id), None)[1],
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
        storage = _storage(Path(directory), critic=True)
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
            _write_bytes(hf, 10)
            checkpoint_storage.write_hf_export_marker(hf, 0)
            for path in (actor, critic):
                _write_bytes(path, 10)
                (path.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0")
                (path / checkpoint_storage.SCHEDULER_SAMPLES).write_text(str(samples))
            patch.setattr(storage, "complete", interrupt)
            with pytest.raises(InterruptedError, match="before receipt cleanup"):
                storage.record_saved("job", 0, reward=0.5, schedule_state=None)

        receipt = storage.receipt_path.read_bytes()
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
        storage = _storage(tmp_path)
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        schedule = LearningRateScheduleState(LearningRateSchedule("warmup", 0.1), completed_steps=steps)
        hf, actor = storage.pair_paths(0)
        for path in (hf, actor):
            _write_bytes(path, 10)
        (actor / checkpoint_storage.SCHEDULER_SAMPLES).write_text("0")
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
        storage = _storage(Path(directory))
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        publication = {"step": 2, "metrics": {}, "objective": None, "algorithm_state": {}}
        with storage.admit(rollout_id=0):
            storage.begin_save("job", 0, reward=None, schedule_state=None, publication=publication)
            hf, actor = storage.pair_paths(0)
            _write_bytes(hf, 10)
            checkpoint_storage.write_hf_export_marker(hf, 0)
            _write_bytes(actor, 10)
            (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0")
            (actor / checkpoint_storage.SCHEDULER_SAMPLES).write_text(str(samples))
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


@pytest.mark.unit
@settings(max_examples=12, deadline=None)
@given(
    rollout_id=st.integers(0, 5),
    link_case=st.sampled_from(["invalid_json", "not_absolute", "wrong_rollout", "foreign_root", "tampered_mount"]),
    has_root_id=st.booleans(),
)
def test_hf_export_complete_rejects_corrupt_or_mismatched_links_without_raising(
    rollout_id: int, link_case: str, has_root_id: bool
) -> None:
    with TemporaryDirectory() as directory:
        base = Path(directory).resolve()
        first = base / "first"
        second = base / "second"
        root_id = ensure_root_id(first)
        export_first = first / "hf" / str(rollout_id)
        _write_bytes(export_first, 10)
        checkpoint_storage.write_hf_export_marker(export_first, rollout_id)
        marker_path = export_first / checkpoint_storage.HF_COMPLETE_MARKER
        payload = durable_io.read_json(marker_path)
        assert payload is not None and payload["root_id"] == root_id
        if not has_root_id:
            payload.pop("root_id")
            durable_io.write_json(marker_path, payload)
        first.rename(second)
        export = second / "hf" / str(rollout_id)
        if has_root_id:
            assert not checkpoint_storage.hf_export_complete(
                export, rollout_id, written_at=Path(f"/wrong-mount/hf/{rollout_id}")
            )
            assert checkpoint_storage.hf_export_complete(export, rollout_id, written_at=export_first)
            assert checkpoint_storage.hf_export_complete(export, rollout_id, written_at=export)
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
        assert not checkpoint_storage.hf_export_complete(export, rollout_id)
        write_published_start(export, first / rel_start, root_id=root_id, relative_start=rel_start)
        assert checkpoint_storage.hf_export_complete(export, rollout_id)


@pytest.mark.unit
def test_finish_publication_checks_record_lock_before_recovering_journals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = _storage(tmp_path)
    save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
    publication = {"step": 3, "metrics": {}, "objective": None, "algorithm_state": {}}
    real_complete = storage.complete

    def interrupt_after_complete(*args, **kwargs):
        real_complete(*args, **kwargs)
        raise InterruptedError("after catalog")

    monkeypatch.setattr(storage, "complete", interrupt_after_complete)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None, publication=publication)
        hf, actor = storage.pair_paths(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        with pytest.raises(InterruptedError, match="after catalog"):
            storage.record_saved("job-0", 0, reward=None, schedule_state=None)

    before = (durable_io.read_json(storage.intent_path), durable_io.read_json(storage.receipt_path))
    assert before[0] is not None and before[1] is not None
    with save.checkpoint_record(0).open("r+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(CheckpointStorageError, match="in progress"):
            save.abandon_publication("job-0", 0, 3)
        with pytest.raises(CheckpointStorageError, match="in progress"):
            save.retry_publication("job-0", 0, 3, publish_checkpoint=lambda *_: None)
        assert (durable_io.read_json(storage.intent_path), durable_io.read_json(storage.receipt_path)) == before

    save.abandon_publication("job-0", 0, 3)
    assert storage.completed_record("job-0", 0)["publication_result"] == "abandoned"
    assert not storage.receipt_path.exists() and not storage.intent_path.exists()


@pytest.mark.unit
def test_reconcile_finishes_stale_receipt_for_already_abandoned_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = _storage(tmp_path)
    save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
    publication = {"step": 3, "metrics": {}, "objective": None, "algorithm_state": {}}
    real_complete = storage.complete

    def interrupt_after_complete(*args, **kwargs):
        real_complete(*args, **kwargs)
        raise InterruptedError("after catalog")

    monkeypatch.setattr(storage, "complete", interrupt_after_complete)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None, publication=publication)
        hf, actor = storage.pair_paths(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        with pytest.raises(InterruptedError, match="after catalog"):
            storage.record_saved("job-0", 0, reward=None, schedule_state=None)

    record_path = save.checkpoint_record(0)
    durable_io.write_json(record_path, {**durable_io.read_json(record_path), "publication_result": "abandoned"})
    (hf / checkpoint_storage.HF_COMPLETE_MARKER).unlink()

    original_receipt = storage.receipt_path.read_bytes()
    tampered = durable_io.read_json(storage.receipt_path)
    assert tampered is not None
    durable_io.write_json(storage.receipt_path, {**tampered, "reward": 0.5})
    with pytest.raises(CheckpointStorageError, match="disagrees"):
        _storage(tmp_path).validate_capacity()
    assert storage.receipt_path.exists() and storage.intent_path.exists()

    storage.receipt_path.write_bytes(original_receipt)
    restarted = _storage(tmp_path)
    assert not restarted.validate_capacity()["blocked"]
    assert not restarted.receipt_path.exists() and not restarted.intent_path.exists()
    assert restarted.completed_record("job-0", 0)["publication_result"] == "abandoned"


@pytest.mark.unit
def test_marker_and_start_checks_reject_symlinks_and_corrupt_legacy_links(tmp_path: Path) -> None:
    storage = _storage(tmp_path, jobs_root=tmp_path / "jobs")
    root = storage.root
    hf, actor = storage.pair_paths(0)
    _write_bytes(hf, 10)
    _write_bytes(actor, 10)
    (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
    victim = tmp_path / "victim.json"
    durable_io.write_json(victim, {"root_id": "fake"})

    root_id_path = root / ROOT_ID_FILE
    root.mkdir(parents=True, exist_ok=True)
    root_id_path.symlink_to(victim)
    with pytest.raises(CheckpointStorageError, match="unsafe checkpoint root id"):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None)
    with pytest.raises(CheckpointStorageError, match="unsafe checkpoint root id"):
        checkpoint_storage.write_hf_export_marker(hf, 0)
    with pytest.raises(ValueError, match="unsafe checkpoint root id"):
        read_root_id(root)
    with pytest.raises(ValueError, match="unsafe checkpoint start"):
        check_publication_start(
            root / "reef-starts" / "rollout_0", hf, SlimeStart(0, None, {}, None), allow_missing=True
        )
    durable_io.write_json(
        hf / checkpoint_storage.HF_COMPLETE_MARKER, {"version": 1, "rollout_id": 0, "directory": str(hf.resolve())}
    )
    with pytest.raises(CheckpointStorageError, match="unsafe checkpoint root id"):
        checkpoint_storage.hf_export_complete(hf, 0)

    root_id_path.unlink()
    ensure_root_id(root)
    marker = hf / checkpoint_storage.HF_COMPLETE_MARKER
    durable_io.write_json(marker, {"version": 1, "rollout_id": 0, "directory": "/old-mount/hf/0"})
    link = hf / PUBLISHED_START
    link.symlink_to(victim)
    with pytest.raises(CheckpointStorageError, match="missing or unsafe"):
        checkpoint_storage.hf_export_complete(hf, 0)

    link.unlink()
    link.write_text("{broken", encoding="utf-8")
    assert not checkpoint_storage.hf_export_complete(hf, 0)
    storage.begin_save(
        "job-0",
        0,
        reward=None,
        schedule_state=None,
        publication={"step": 2, "metrics": {}, "objective": None, "algorithm_state": {}},
    )
    job_dir = tmp_path / "jobs" / "job-0"
    durable_io.write_json(job_dir / "result.json", {"state": "failed", "metrics": {}, "error": "cancelled"})
    assert storage.terminal_intent_clears_tracker()
    restarted = _storage(tmp_path, jobs_root=tmp_path / "jobs")
    assert not restarted.validate_capacity()["blocked"]
    assert not hf.exists() and not restarted.intent_path.exists()


@pytest.mark.unit
def test_standalone_storage_begin_save_binds_marker_for_relocated_receipt_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    storage = _storage(first)
    publication = {"step": 2, "metrics": {}, "objective": None, "algorithm_state": {}}
    real_complete = storage.complete

    def interrupt_after_complete(*args, **kwargs):
        real_complete(*args, **kwargs)
        raise InterruptedError("after catalog")

    monkeypatch.setattr(storage, "complete", interrupt_after_complete)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=None, schedule_state=None, publication=publication)
        hf, actor = storage.pair_paths(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        _write_bytes(actor, 10)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        with pytest.raises(InterruptedError, match="after catalog"):
            storage.record_saved("job-0", 0, reward=None, schedule_state=None)

    root_id = read_root_id(storage.root)
    payload = durable_io.read_json(hf / checkpoint_storage.HF_COMPLETE_MARKER)
    assert root_id is not None and payload is not None and payload["root_id"] == root_id
    first.rename(second)
    restarted = CheckpointStorage(
        RetentionSettings(max_storage_bytes=1000, min_free_space_bytes=0),
        hf_template=str(second / "checkpoints" / "hf" / "{rollout_id}"),
        megatron_root=second / "checkpoints" / "megatron",
        source_hf=second / "source-hf",
        source_megatron=second / "source-megatron",
        measure=_logical_bytes,
        disk_usage=lambda path: Usage(1000, 0, 1000),
    )
    assert not restarted.validate_capacity()["blocked"]
    assert not restarted.receipt_path.exists() and not restarted.intent_path.exists()
    assert restarted.completed_record("job-0", 0)["publication"] == publication


@pytest.mark.unit
@settings(deadline=None, max_examples=12)
@given(st.integers(min_value=0, max_value=1000000))
def test_export_and_recovered_start_can_come_from_different_mounts(rollout: int) -> None:
    with TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        first, second, third = (tmp_path / name for name in ("first", "second", "third"))
        root_id = ensure_root_id(first)
        relative = Path(f"hf/{rollout}")
        _write_bytes(first / relative, 10)
        checkpoint_storage.write_hf_export_marker(first / relative, rollout)
        first.rename(second)
        start = f"reef-starts/rollout_{rollout}"
        recovered = checkpoint_storage.recovered_start_path(second / relative, second / start)
        assert recovered == first / start
        write_published_start(second / relative, recovered, root_id=root_id, relative_start=start)
        second.rename(third)
        export = third / relative
        writer = checkpoint_storage.published_export_directory(export, third / start)
        assert checkpoint_storage.hf_export_complete(export, rollout, written_at=writer)
        assert not checkpoint_storage.hf_export_complete(export, rollout, written_at=tmp_path / "wrong" / relative)


@pytest.mark.unit
@settings(deadline=None, max_examples=10)
@given(st.integers(0, 10000))
def test_a_link_on_an_unrelated_mount_cannot_validate_itself(rollout):
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        root_id = ensure_root_id(root)
        export = root / "hf" / str(rollout)
        _write_bytes(export, 10)
        checkpoint_storage.write_hf_export_marker(export, rollout)
        relative = f"reef-starts/rollout_{rollout}"
        write_published_start(export, Path("/wrong") / relative, root_id=root_id, relative_start=relative)
        writer = checkpoint_storage.published_export_directory(export, root / relative)
        assert not checkpoint_storage.hf_export_complete(export, rollout, written_at=writer)
