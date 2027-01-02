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
from reef.train.slime_backend.publication import check_publication_start, publish_saved_checkpoint
from reef.train.slime_backend.reef_adapters import preflight
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
from reef.train.slime_backend.reef_adapters.training_job import storage as checkpoint_storage
from reef.train.slime_backend.reef_adapters.training_job.retention import retention_options
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    CheckpointStorage,
    CheckpointStorageError,
    RetentionSettings,
    critic_checkpoint_due,
)
from reef.train.slime_backend.single_job import SaveRoot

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
    with storage.lock_path.open("rb") as lock, pytest.raises(BlockingIOError):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempting.set()
    with storage._locked():
        assert storage.check_rollout_owner("job-0", 0)
        assert [(path / "data").stat().st_size for path in storage.pair_paths(0)] == [40, 60]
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


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(interval=st.integers(1, 6), periods=st.integers(1, 2))
@example(interval=2, periods=1)
def test_critic_assets_are_required_exactly_on_commit_boundaries_and_retries_are_safe(interval, periods):
    with TemporaryDirectory() as directory:
        storage = _storage(Path(directory), critic=True, critic_save_interval=interval, cap=1000)
        assert storage.critic_root is not None
        for rollout in range(interval * periods):
            critic = storage.critic_root / f"iter_{rollout:07d}"
            pair = storage.pair_paths(rollout)
            assert storage.asset_paths(rollout) == (*pair, critic)
            if (rollout + 1) % interval:
                assert storage.required_assets(rollout) == pair
                _complete(storage, rollout, reward=1.0)
                assert not critic.exists()
            else:
                assert storage.required_assets(rollout) == (*pair, critic)
                with storage.admit(rollout_id=rollout) as plan:
                    assert not plan["blocked"], plan
                    for path, size in zip(pair, (40, 60), strict=True):
                        _write_bytes(path, size)
                    (storage.megatron_root / checkpoint_storage.MEGATRON_TRACKER).write_text(str(rollout))
                    with pytest.raises(CheckpointStorageError, match="missing or unsafe"):
                        storage.complete(f"job-{rollout}", rollout, reward=1.0)
                    assert not storage._record_path(rollout).exists()
                    _write_bytes(critic, 30)
                    (storage.critic_root / checkpoint_storage.MEGATRON_TRACKER).write_text(str(rollout))
                    storage.complete(f"job-{rollout}", rollout, reward=1.0)
            assert storage.check_rollout_owner(f"job-{rollout}", rollout)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    saves_optimizer=st.booleans(), invalid=st.one_of(st.integers(), st.text(max_size=8)), rollout=st.integers(0, 100)
)
@example(saves_optimizer=True, invalid="yes", rollout=0)
@example(saves_optimizer=False, invalid="yes", rollout=0)
@example(saves_optimizer=True, invalid=1, rollout=2)
def test_recorded_optimizer_policy_survives_restart_but_legacy_and_corrupt_fields_stay_distinct(
    saves_optimizer, invalid, rollout
):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _storage(tmp_path, saves_optimizer=saves_optimizer)
        assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, rollout) is None
        _complete(storage, rollout)
        # The driver died before recording the rollout. A new save policy only applies to future saves.
        restarted = _storage(tmp_path, saves_optimizer=not saves_optimizer)
        restarted.complete(f"job-{rollout}", rollout, reward=None)
        assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, rollout) is saves_optimizer

        # A record written before records kept the field stays valid and cannot say.
        record = durable_io.read_json(storage._record_path(rollout)) or {}
        record.pop("has_optimizer_state")
        durable_io.write_json(storage._record_path(rollout), record)
        assert not storage.validate_capacity()["blocked"]
        assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, rollout) is None

        durable_io.write_json(storage._record_path(rollout), {**record, "has_optimizer_state": invalid})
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


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(legacy=st.booleans(), count=st.integers(3, 7))
@example(legacy=False, count=3)
@example(legacy=True, count=4)
def test_critic_retention_reclaims_whole_groups_across_actor_only_upgrades(legacy, count):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        if legacy:
            complete_with_critic(_storage(root), 0)
        storage = _storage(root, critic=True, cap=330)
        for rollout in range(int(legacy), count):
            complete_with_critic(storage, rollout)
            assert all(p.is_dir() for p in storage.asset_paths(rollout))
            assert storage.check_rollout_owner(f"job-{rollout}", rollout)
        for rollout in range(count):
            retained = rollout >= count - 2
            for path in storage.asset_paths(rollout):
                assert path.exists() is retained
            assert storage._record_path(rollout).exists() is retained


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(name=st.text("abcxyz", min_size=1, max_size=12), size=st.integers(1, 100))
@example(name="not-a-checkpoint", size=5)
def test_a_foreign_critic_asset_blocks_reclamation_until_removed(name, size):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _storage(tmp_path, critic=True)
        complete_with_critic(storage, 0)
        foreign = storage.critic_root / name
        _write_bytes(foreign, size)

        plan = storage.validate_capacity()

        assert plan["blocked"]
        assert any("unowned" in reason for reason in plan["reasons"])
        assert (foreign / "data").read_bytes() == b"x" * size
        (foreign / "data").unlink()
        foreign.rmdir()
        assert not storage.validate_capacity()["blocked"]


@pytest.mark.property
@given(total=st.integers(10, 1000000), cap=st.integers(1, 1000000), excess=st.integers(11, 99))
@example(total=1000, cap=950, excess=20)
def test_retention_arguments_enforce_the_free_floor_even_for_an_explicit_cap(total, cap, excess):
    default, unused = retention_options(["--lr=0.1"])
    assert unused == ["--lr=0.1"]
    assert default.capacity_bytes(total) == total * 8 // 10
    assert default.free_floor_bytes(total) == total // 10
    capped, unused = retention_options([f"--reef-checkpoint-max-storage={cap}B", "--lr=0.1"])
    assert unused == ["--lr=0.1"]
    assert capped.capacity_bytes(total) == min(cap, total - total // 10)
    with pytest.raises(ValueError, match="must not exceed"):
        retention_options(
            ["--reef-checkpoint-max-storage-fraction=0.9", f"--reef-checkpoint-min-free-space-fraction={excess / 100}"]
        )


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(hf=st.integers(1, 90), native=st.integers(1, 100), saves_optimizer=st.booleans(), lora=st.booleans())
@example(hf=10, native=90, saves_optimizer=False, lora=False)
@example(hf=10, native=90, saves_optimizer=True, lora=False)
@example(hf=10, native=10, saves_optimizer=True, lora=False)
@example(hf=10, native=69, saves_optimizer=True, lora=False)
@example(hf=10, native=70, saves_optimizer=True, lora=False)
@example(hf=10, native=71, saves_optimizer=True, lora=False)
@example(hf=10, native=90, saves_optimizer=True, lora=True)
@example(hf=90, native=10, saves_optimizer=True, lora=True)
@example(hf=90, native=90, saves_optimizer=True, lora=True)
@example(hf=11, native=7, saves_optimizer=True, lora=True)
def test_source_sizes_and_optimizer_policy_determine_both_admission_boundaries(hf, native, saves_optimizer, lora):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        model, checkpoint = root / "hf", root / "native"
        _write_bytes(model, hf)
        _write_bytes(checkpoint / "iter_0000000", native)
        (checkpoint / checkpoint_storage.MEGATRON_TRACKER).write_text("0")
        # A full save includes the model plus export and optionally the fp32 master and Adam moments.
        for actor, training in ((model, None), (None, checkpoint), (model, checkpoint)):
            weights = hf if actor else 0
            state = native if training else 0
            expected = (
                6 * max(weights, state) // 5 if lora else max(weights + state, weights * (8 if saves_optimizer else 2))
            )
            for cap, free in (
                (expected - 1, 1000),
                (1000, expected + 99),
                (expected, expected + 100),
                (expected + 1, expected + 101),
            ):
                if cap == 0:
                    continue
                storage = CheckpointStorage(
                    RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=100),
                    hf_template=str(root / "checkpoints" / "hf" / "{rollout_id}"),
                    megatron_root=root / "checkpoints" / "megatron",
                    source_hf=actor,
                    source_megatron=training,
                    measure=_logical_bytes,
                    disk_usage=lambda path, free=free: Usage(1000, 1000 - free, free),
                    saves_optimizer=saves_optimizer,
                    lora=lora,
                )
                plan = storage.validate_capacity()
                assert plan["reservation_bytes"] == expected
                assert plan["blocked"] is (min(cap, free - 100) < expected), (cap, free, plan)
                assert not plan["delete"]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(size=st.integers(131072, 1000000), aliases=st.integers(2, 8))
@example(size=1000000, aliases=2)
def test_nested_snapshot_symlinks_count_a_shared_blob_once_regardless_of_alias_count(size, aliases):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        blob = tmp_path / "blob"
        blob.write_bytes(b"x" * size)
        nested = tmp_path / "snapshot" / "nested"
        nested.mkdir(parents=True)
        for name in ["weights", "same-weights", *[str(i) for i in range(2, aliases)]]:
            (nested / name).symlink_to(blob)
        measured = checkpoint_storage._allocated_bytes(nested.parent, follow_symlinks=True)
        blob_bytes = checkpoint_storage._allocated_bytes(blob)
        assert blob_bytes <= measured < 2 * blob_bytes
        (nested / "same-weights").unlink()
        assert checkpoint_storage._allocated_bytes(nested.parent, follow_symlinks=True) == measured


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    rewards=st.lists(st.one_of(st.none(), st.integers(-5, 5).map(float)), min_size=2, max_size=6),
    policy=st.sampled_from(["latest", "best_reward"]),
)
@example(rewards=[9.0, None, 0.2, -1.0], policy="latest")
@example(rewards=[9.0, None, 0.2, -1.0], policy="best_reward")
@example(rewards=[1.0, 1.0, None, None, 0.0], policy="best_reward")
def test_reclamation_matches_reward_or_age_order_and_preserves_unowned_siblings(rewards, policy):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        storage = _completed_storage(root, rewards)
        artifacts = storage.root / "artifacts.git"
        _write_bytes(artifacts, 50)
        latest = len(rewards) - 1
        eligible = list(range(latest))
        if policy == "best_reward":
            eligible.sort(key=lambda index: float("-inf") if rewards[index] is None else rewards[index])
        for count in range(len(rewards)):
            constrained = _storage(root, policy=policy, cap=100 * (len(rewards) + 1 - count))
            plan = constrained.validate_capacity(active_rollouts={latest})
            assert not plan["blocked"]
            assert plan["delete"] == sorted(eligible[:count])
        with constrained.admit(rollout_id=latest + 1, active_rollouts={latest}) as plan:
            assert not plan["blocked"]
            for index in range(len(rewards)):
                assert constrained._record_path(index).exists() is (index == latest)
                for path in constrained.pair_paths(index):
                    assert path.exists() is (index == latest)
            assert (artifacts / "data").read_bytes() == b"x" * 50


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(protection=st.sampled_from(["tracker", "source", "alias"]), protected=st.integers(0, 3))
@example(protection="tracker", protected=0)
@example(protection="source", protected=0)
@example(protection="alias", protected=0)
def test_tracker_sources_and_resolved_aliases_protect_the_same_recovery_pair(protection, protected):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _completed_storage(tmp_path, (None,) * (protected + 3))
        constrained = _storage(tmp_path, cap=300)
        if protection == "tracker":
            (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text(str(protected), encoding="utf-8")
        elif protection == "alias":
            source = tmp_path / "tracker-source"
            source.mkdir()
            (source / f"iter_{protected:07d}").symlink_to(storage.pair_paths(protected)[1], target_is_directory=True)
            (source / checkpoint_storage.MEGATRON_TRACKER).write_text(str(protected))
            constrained.source_megatron = source.resolve()
        else:
            constrained.source_hf, constrained.source_megatron = storage.pair_paths(protected)

        plan = constrained.validate_capacity(active_rollouts={protected + 2})

        assert plan["delete"] == [*range(protected), protected + 1]
        if plan["blocked"]:
            # Using a saved HF export as a source also increases the next Adam reservation.
            assert protection == "source"
            assert plan["reservation_bytes"] == 320
            assert all(p.exists() for p in constrained.pair_paths(protected + 1))
            constrained.config = RetentionSettings(max_storage_bytes=520, min_free_space_bytes=0)
        with constrained.admit(rollout_id=protected + 3, active_rollouts={protected + 2}) as admitted:
            assert not admitted["blocked"], admitted
            assert all(p.exists() for p in constrained.pair_paths(protected))
            assert not any(p.exists() for p in constrained.pair_paths(protected + 1))


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(reclaims=st.integers(1, 5), shortfall=st.integers(1, 99))
@example(reclaims=1, shortfall=50)
@example(reclaims=2, shortfall=50)
def test_free_space_is_rechecked_after_every_reclamation_until_the_floor_is_met(reclaims, shortfall):
    with TemporaryDirectory() as directory:
        storage = _completed_storage(Path(directory), (None,) * (reclaims + 1), min_free=100)
        storage._disk_usage = lambda path: Usage(1000, 800 + shortfall, 200 - shortfall)
        plan = storage.validate_capacity(active_rollouts={reclaims})
        assert not plan["blocked"] and plan["delete"] == [0]
        frees = iter([200 - shortfall] * reclaims + [200 + shortfall])

        def usage(_path):
            free = next(frees)
            return Usage(1000, 1000 - free, free)

        storage._disk_usage = usage
        with storage.admit(rollout_id=reclaims + 1, active_rollouts={reclaims}) as plan:
            assert not plan["blocked"] and not plan["delete"]
        assert [int(record["rollout_id"]) for record in storage._records()[0]] == [reclaims]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(count=st.integers(1, 6))
@example(count=1)
def test_repeated_capacity_checks_use_only_cataloged_sizes(count):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _completed_storage(tmp_path, [None] * count)
        storage._measure = lambda path: pytest.fail(f"unexpected measurement: {path}")
        plan = storage.validate_capacity(active_rollouts={count - 1})
        assert not plan["blocked"]
        assert storage.validate_capacity(active_rollouts={count - 1}) == plan


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(writes=st.lists(st.booleans(), min_size=1, max_size=5))
@example(writes=[True])
def test_repeated_atomic_writes_cannot_follow_a_leftover_temporary_link(writes):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        path, victim = tmp_path / "state.json", tmp_path / "victim"
        victim.write_text("safe", encoding="utf-8")
        predictable = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        predictable.symlink_to(victim)
        for value in writes:
            durable_io.write_json(path, {"ok": value})
            assert victim.read_text(encoding="utf-8") == "safe"
            assert durable_io.read_json(path) == {"ok": value}


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(value=st.text("1234567890xyz", max_size=12))
@example(value="0")
def test_partial_tracker_writes_never_override_the_durable_tracker(value):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _storage(tmp_path)
        _complete(storage, 0)
        (storage.megatron_root / ".latest_checkpointed_iteration.txt.crash.tmp").write_text(value, encoding="utf-8")
        assert not _storage(tmp_path).validate_capacity(active_rollouts={0})["blocked"]
        assert (storage.megatron_root / checkpoint_storage.MEGATRON_TRACKER).read_text() == "0"
        assert storage.check_rollout_owner("job-0", 0)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(target=st.binary(max_size=64))
@example(target=b"safe")
def test_storage_rejects_redirected_roots_and_lock_files_without_modifying_the_target(target):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        root, outside = tmp_path / "checkpoints", tmp_path / "outside"
        root.mkdir()
        outside.mkdir()
        victim = outside / "victim"
        victim.write_bytes(target)
        (root / "hf").symlink_to(outside, target_is_directory=True)
        with pytest.raises(ValueError, match="under one checkpoint root"):
            _storage(tmp_path)
        (root / "hf").unlink()
        storage = _storage(tmp_path)
        durable_io.mkdir_durable(storage.meta_root)
        storage.lock_path.symlink_to(victim)
        with pytest.raises(OSError):
            storage.validate_capacity()
        assert victim.read_bytes() == target and list(outside.iterdir()) == [victim]
        storage.lock_path.unlink()
        assert not storage.validate_capacity()["blocked"]


@pytest.mark.integration
def test_admission_excludes_another_process_until_the_complete_pair_is_visible(tmp_path: Path):
    storage = _storage(tmp_path)
    # Pytest workers have background threads; fork can inherit their locked synchronization state.
    context = multiprocessing.get_context("spawn")
    attempting, entered = (context.Event() for _ in range(2))
    process = context.Process(target=enter_storage_lock, args=(storage.root, attempting, entered))
    try:
        with storage.admit(rollout_id=0) as plan:
            assert not plan["blocked"]
            process.start()
            assert attempting.wait(30)
            assert not entered.is_set()
            for path, size in zip(storage.pair_paths(0), (40, 60), strict=True):
                _write_bytes(path, size)
            storage.complete("job-0", 0, reward=None)
            assert not entered.is_set()
        assert entered.wait(30)
        process.join(30)
        assert process.exitcode == 0
        assert storage.check_rollout_owner("job-0", 0)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(size=st.integers(1, 100), cap=st.integers(100, 500))
@example(size=30, cap=500)
def test_reclamation_refuses_unowned_entries_and_leaves_foreign_link_targets_intact(size, cap):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _storage(tmp_path)
        _complete(storage, 0)
        unknown = storage.hf_root / "operator-copy"
        _write_bytes(unknown, 20)
        target = tmp_path / "outside"
        _write_bytes(target, size)
        symlink = storage.megatron_root / "iter_0000009"
        symlink.symlink_to(target, target_is_directory=True)
        orphan = storage.hf_root / ".reef-delete-4-unowned"
        _write_bytes(orphan, 10)

        plan = _storage(tmp_path, cap=cap).validate_capacity(active_rollouts={0})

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
        assert (target / "data").read_bytes() == b"x" * size
        assert orphan.is_dir() and unknown.is_dir()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(hf_size=st.integers(40, 180), actor_size=st.integers(60, 180), cap=st.integers(100, 399))
@example(hf_size=40, actor_size=60, cap=150)
@example(hf_size=150, actor_size=150, cap=250)
def test_next_admission_protects_the_current_pair_at_its_actual_size(hf_size, actor_size, cap):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _storage(tmp_path, cap=cap)
        with storage.admit(rollout_id=0) as plan:
            assert not plan["blocked"]
            hf, megatron = storage.pair_paths(0)
            _write_bytes(hf, hf_size)
            _write_bytes(megatron, actor_size)
            storage.complete("large", 0, reward=1.0)

        plan = storage.validate_capacity(active_rollouts={0})

        expected = hf_size + actor_size
        assert plan["blocked"] is (cap < 2 * expected)
        if plan["blocked"]:
            assert "protected checkpoints" in " ".join(plan["reasons"])
        assert all(path.exists() for path in storage.pair_paths(0))
        assert plan["delete"] == []


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(fault=st.sampled_from(["rename", "remove"]), first=st.integers(0, 10))
@example(fault="rename", first=0)
@example(fault="remove", first=0)
def test_interrupted_reclamation_reconciles_once_and_preserves_the_latest_pair(fault, first):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory).resolve()
        storage = _storage(tmp_path)
        _complete(storage, first, reward=0.0)
        _complete(storage, first + 1, reward=1.0)
        crashing = _storage(tmp_path, cap=250)
        hf, megatron = crashing.pair_paths(first)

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
            crashing.admit(rollout_id=first + 2, active_rollouts={first + 1}),
        ):
            pass

        record = checkpoint_storage.read_json(crashing._record_path(first))
        tombstone = crashing._tombstone_path(hf, first, record["job_id"])
        assert record["status"] == "DELETING"
        assert tombstone.exists()
        assert fault != "rename" or megatron.exists()

        monkeypatch.undo()
        recovered = _storage(tmp_path, cap=250)
        plan = recovered.validate_capacity(active_rollouts={first + 1})
        assert not recovered._record_path(first).exists()
        assert not tombstone.exists()
        assert not megatron.exists()
        assert not plan["blocked"]
        assert recovered.validate_capacity(active_rollouts={first + 1}) == plan
        assert all(p.exists() for p in recovered.pair_paths(first + 1))


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(partial=st.sampled_from(["{", "[", "null", "17", "false", "{}"]))
def test_an_unreadable_catalog_blocks_admission_until_removed(partial):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = _storage(tmp_path)
        storage.records_root.mkdir(parents=True)
        (storage.records_root / "broken.json").write_text(partial, encoding="utf-8")

        plan = storage.validate_capacity()

        assert plan["blocked"]
        assert "invalid checkpoint catalog" in " ".join(plan["reasons"])
        assert (storage.records_root / "broken.json").read_text() == partial
        (storage.records_root / "broken.json").unlink()
        assert not storage.validate_capacity()["blocked"]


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
        _write_bytes(tmp_path / "source-hf", 10)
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
            _complete(storage, 0)
        assert checkpoint_storage.checkpoint_has_optimizer_state(storage.megatron_root, 0) is (not no_save_optim)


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
        _write_bytes(model, size)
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
        storage = _storage(tmp_path)
        _complete(storage, 0)
        unknown = storage.hf_root / name
        _write_bytes(unknown, size)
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

        storage = _storage(tmp_path, critic=True, saves_optimizer=False)
        hf, actor, critic = storage.required_assets(3)
        for path in (hf, actor, critic):
            _write_bytes(path, 10)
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

        storage = _completed_storage(tmp_path, [None], saves_optimizer=False)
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
def test_receipt_replay_preserves_a_legacy_record_without_scheduler_metadata(tmp_path, monkeypatch):
    storage = _storage(tmp_path)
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
            _write_bytes(asset, 10)
        (storage.megatron_root / checkpoint_storage.MEGATRON_TRACKER).write_text("0")
        monkeypatch.setattr(storage, "complete", publish_legacy)
        with pytest.raises(InterruptedError, match="receipt cleanup"):
            storage.record_saved("job", 0, reward=1.0, schedule_state=None)

    original = storage._record_path(0).read_bytes()
    assert not _storage(tmp_path).validate_capacity()["blocked"]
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
        storage = _storage(root, critic=True)
        publication = {"step": 2, "metrics": {}, "objective": "sft", "algorithm_state": {"steps": 1}}
        with storage.admit(rollout_id=0):
            storage.begin_save("job", 0, reward=None, schedule_state=None, publication=publication)
            hf, actor, value = storage.required_assets(0)
            _write_bytes(hf, 10)
            checkpoint_storage.write_hf_export_marker(hf, 0)
            for path in (actor, value):
                _write_bytes(path, 10)
                (path.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0")
            storage.record_saved("job", 0, reward=None, schedule_state=None)

        # A retry knows only the export template and actor root. The catalog must identify the critic.
        save = SaveRoot.of_options(storage.hf_template, str(storage.megatron_root))
        record = storage.completed_record("job", 0)
        assert record["scheduler_samples"] == {} and record["schedule_state"] is None
        count_path = (value if critic else actor) / checkpoint_storage.SCHEDULER_SAMPLES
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
        incomplete = dict(record)
        incomplete.pop("schedule_state")
        durable_io.write_json(record_path, incomplete)
        with pytest.raises(CheckpointStorageError, match="receipt"):
            restarted.validate_capacity()
        assert storage.receipt_path.exists()
        durable_io.write_json(record_path, record)
    if failure == "tracker":
        tracker = actor.parent / checkpoint_storage.MEGATRON_TRACKER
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
        storage = _storage(tmp_path)
        with storage.admit(rollout_id=rollout):
            hf, actor = storage.pair_paths(rollout)
            _write_bytes(hf, 10)
            _write_bytes(actor, 10)
            (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text(str(rollout))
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

        storage = _storage(tmp_path, critic=with_critic)
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=None if tombstone else 0.5, schedule_state=None)
            hf, actor, *critics = storage.required_assets(0)
            _write_bytes(hf, 10)
            _write_bytes(storage.hf_root / ".reef-staging-0", 5)
            _write_bytes(storage.hf_root / f".{hf.name}.{'a' * 32}.tmp", 5)
            _write_bytes(actor, 10)
            save_scheduler_progress(actor.parent, 0, samples)
            for critic in critics:
                _write_bytes(critic, 10)
                save_scheduler_progress(critic.parent, 0, samples // 2)

            deleted = storage._tombstone_path(hf, 0, "job-0")
            if tombstone:
                os.replace(hf, deleted)

        restarted = _storage(tmp_path, critic=with_critic)
        plan = restarted.validate_capacity()
        assert not plan["blocked"], plan
        assert not restarted.intent_path.exists() and not deleted.exists()
        for path in storage.required_assets(0):
            assert not path.exists(), path
        assert list(storage.hf_root.iterdir()) == []
        assert not checkpoint_storage.pending_scheduler_path(storage.megatron_root, 0).exists()
        if with_critic:
            assert storage.critic_root is not None
            assert not checkpoint_storage.pending_scheduler_path(storage.critic_root, 0).exists()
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

        storage = _storage(tmp_path, saves_optimizer=saves_optimizer, critic=with_critic)
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=0.75, schedule_state={"completed_steps": 1})
            hf, *iterations = storage.required_assets(0)
            _write_bytes(hf, 10)
            checkpoint_storage.write_hf_export_marker(hf, 0)
            for path in iterations:
                save_scheduler_progress(path.parent, 0, samples)
                _write_bytes(path, 10)
                if partial_critic and path.parent == storage.critic_root:
                    continue
                (path.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

        # Restart with opposite optimizer and critic settings; the pre-save intent stays authoritative.
        # Without jobs_root (constructor preflight), Case-2 stays pending rather than publishing prematurely.
        preflight_storage = _storage(tmp_path, saves_optimizer=not saves_optimizer, critic=False)
        preflight_plan = preflight_storage.validate_capacity()
        assert not preflight_plan["blocked"], preflight_plan
        assert preflight_storage.intent_path.exists()
        assert not preflight_storage.check_rollout_owner("job-0", 0)

        # With jobs_root and a resumable owner (no result.json), reconciliation publishes Case-2.
        restarted = _storage(
            tmp_path,
            saves_optimizer=not saves_optimizer,
            critic=with_critic and partial_critic,
            jobs_root=tmp_path / "jobs",
        )
        plan = restarted.validate_capacity()
        assert not plan["blocked"], plan
        assert not restarted.intent_path.exists()
        assert restarted.check_rollout_owner("job-0", 0)
        assert checkpoint_storage.checkpoint_has_optimizer_state(restarted.megatron_root, 0) is saves_optimizer
        record = durable_io.read_json(restarted._record_path(0))
        assert record["reward"] == 0.75
        assert record["schedule_state"] == {"completed_steps": 1}
        if partial_critic and with_critic:
            critic = iterations.pop()
            assert not critic.exists()
            assert not checkpoint_storage.pending_scheduler_path(critic.parent, 0).exists()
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

    storage = _storage(tmp_path, critic=True, saves_optimizer=saves_optimizer)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.25, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        _write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, samples)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        _write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, 0, samples)
        _write_bytes(storage.hf_root / ".reef-staging-0", 5)
        if hf_state != "missing":
            _write_bytes(hf, 10)
        if hf_state == "corrupt_marker":
            (hf / checkpoint_storage.HF_COMPLETE_MARKER).write_text("{", encoding="utf-8")

        if hf_state == "unmarked":
            with pytest.raises(CheckpointStorageError, match="incomplete"):
                storage.record_saved("job-0", 0, reward=0.25, schedule_state=None)
            assert not storage.receipt_path.exists()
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
    assert checkpoint_storage.saved_progress(actor.parent, 0)[0] == samples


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
        second = _storage(tmp_path)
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
        storage = _storage(tmp_path)
        durable_io.mkdir_durable(storage.meta_root)
        storage.intent_path.symlink_to(tmp_path / "victim")
        with pytest.raises(CheckpointStorageError, match="save intent"):
            storage.validate_capacity()
        assert storage.intent_path.is_symlink()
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
        assert (victim.read_bytes() if victim.exists() else None) == target
        assert not storage._record_path(0).exists()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(size=st.integers(1, 100), reward=st.floats(0, 1))
@example(size=10, reward=0.5)
def test_unmarked_legacy_records_survive_but_copied_markers_never_authorize_new_exports(size, reward):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        legacy = _storage(tmp_path / "legacy")
        _complete(legacy, 0)
        assert not (legacy.pair_paths(0)[0] / checkpoint_storage.HF_COMPLETE_MARKER).exists()
        assert not legacy.validate_capacity()["blocked"]
        storage = _storage(tmp_path)
        # Keep the marker in a separate directory so _source_estimate stays unchanged.
        origin_hf = tmp_path / "origin-hf"
        _write_bytes(origin_hf, size)
        checkpoint_storage.write_hf_export_marker(origin_hf, 0)
        assert checkpoint_storage.hf_export_complete(origin_hf, 0)

        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=reward, schedule_state=None)
            hf, actor = storage.pair_paths(0)
            _write_bytes(actor, 10)
            (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
            _write_bytes(hf, size)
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
        _write_bytes(hf, size)
        durable_io.write_json(hf / checkpoint_storage.HF_COMPLETE_MARKER, {"version": 1, "rollout_id": 0})
        assert not checkpoint_storage.hf_export_complete(hf, 0)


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
        _write_bytes(source, 125)  # Eight copies for a full checkpoint with Adam.
        reservation = 1000

        def measure(cap, free, *, prior=False):
            checkpoint_root = root / ("history" if prior else "checkpoints")
            return CheckpointStorage(
                RetentionSettings(max_storage_bytes=cap, min_free_space_bytes=0),
                hf_template=str(checkpoint_root / "hf" / "{rollout_id}"),
                megatron_root=checkpoint_root / "megatron",
                source_hf=source,
                measure=_logical_bytes,
                disk_usage=lambda _: Usage(4000, 4000 - free, free),
                saves_optimizer=True,
            )

        storage = measure(2000, 2000)
        with storage.admit(rollout_id=0):
            storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
            hf, actor = storage.pair_paths(0)
            _write_bytes(actor, committed)
            (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0")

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
        _write_bytes(hf, 100)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        restarted.finish_pending_save("job-0", 0)
        assert not restarted.intent_path.exists()
        assert restarted.check_rollout_owner("job-0", 0)

        # Account for previously committed and protected pairs separately from the outstanding save.
        storage = measure(3000, 3000, prior=True)
        for rollout in range(2):
            with storage.admit(rollout_id=rollout):
                hf, actor = storage.pair_paths(rollout)
                _write_bytes(hf, 100)
                checkpoint_storage.write_hf_export_marker(hf, rollout)
                _write_bytes(actor, 400)
                (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text(str(rollout))
                storage.complete("job-0", rollout, reward=0.1 * (rollout + 1))
        kept_size = storage.completed_record("job-0", 1)["bytes"]
        with storage.admit(rollout_id=2):
            storage.begin_save("job-0", 2, reward=0.3, schedule_state=None)
            actor = storage.pair_paths(2)[1]
            _write_bytes(actor, committed)
            (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("2")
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
            critic_save_interval=cadence,
            saves_optimizer=True,
            jobs_root=jobs_root,
        )

    storage = make_storage()
    if prior:
        for rollout_id in range(prior):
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
    abandoned = prior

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

    if prior:
        assert checkpoint_storage.latest_megatron_iteration(actor.parent) == prior - 1
        last_critic = prior - prior % cadence
        assert checkpoint_storage.latest_megatron_iteration(critic.parent) == (
            last_critic - 1 if last_critic else None
        )
        assert all(reconciled.check_rollout_owner("job-0", i) for i in range(prior))
    else:
        assert checkpoint_storage.latest_megatron_iteration(actor.parent) is None
        assert checkpoint_storage.latest_megatron_iteration(critic.parent) is None
        assert not (actor.parent / checkpoint_storage.MEGATRON_TRACKER).exists()
        assert not (critic.parent / checkpoint_storage.MEGATRON_TRACKER).exists()

    with reconciled.admit(rollout_id=abandoned) as admit_plan:
        assert not admit_plan["blocked"], admit_plan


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
    storage = _storage(tmp_path, critic=True, saves_optimizer=saves_optimizer, jobs_root=jobs_root)
    with storage.admit(rollout_id=0):
        storage.begin_save("job-owner", 0, reward=0.8, schedule_state=None)
        hf, actor, critic = storage.required_assets(0)
        _write_bytes(hf, 10)
        checkpoint_storage.write_hf_export_marker(hf, 0)
        _write_bytes(actor, 10)
        save_scheduler_progress(actor.parent, 0, actor_samples)
        (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        _write_bytes(critic, 10)
        save_scheduler_progress(critic.parent, 0, critic_samples)
        (critic.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    durable_io.write_json(
        jobs_root / "job-owner" / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}
    )

    # Without jobs_root, ownership cannot be checked, so Case-2 stays pending and nothing is published or deleted.
    preflight_storage = _storage(tmp_path, critic=True, saves_optimizer=saves_optimizer)
    preflight_plan = preflight_storage.validate_capacity()
    assert not preflight_plan["blocked"], preflight_plan
    assert preflight_storage.intent_path.exists()
    assert not preflight_storage.check_rollout_owner("job-owner", 0)
    assert hf.is_dir()
    assert actor.is_dir()
    assert critic.is_dir()
    assert checkpoint_storage.latest_megatron_iteration(actor.parent) == 0

    # With jobs_root set and terminal owner, reconciliation discards the HF export, native checkpoints, and tracker.
    reconciled = _storage(tmp_path, critic=True, saves_optimizer=saves_optimizer, jobs_root=jobs_root)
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
        storage = _storage(tmp_path, saves_optimizer=True, jobs_root=jobs_root)
        with storage.admit(rollout_id=rollout):
            storage.begin_save("job-owner", rollout, reward=0.5, schedule_state=None)
            hf, actor = storage.pair_paths(rollout)
            _write_bytes(actor, 10)
            (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text(str(rollout), encoding="utf-8")
            if state != "unpublished_case3":
                _write_bytes(hf, 10)
                checkpoint_storage.write_hf_export_marker(hf, rollout)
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
            assert checkpoint_storage.latest_megatron_iteration(actor.parent) is None
        if state == "published_complete":
            plan = storage.validate_capacity()
            assert not plan["blocked"], plan
            assert not storage.intent_path.exists()
            assert actor.is_dir()
            assert checkpoint_storage.latest_megatron_iteration(actor.parent) == rollout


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
    _write_bytes(unknown, 5)
    with_unknown = probe(make_storage(cap=200, free=100))
    assert with_unknown["blocked"]
    assert "operator-copy" in "; ".join(with_unknown["reasons"])
    shutil.rmtree(unknown)

    # Symlinked pending asset is not silently ignored.
    real_hf = tmp_path / "external-hf"
    _write_bytes(real_hf, 5)
    shutil.rmtree(hf)
    hf.symlink_to(real_hf)
    symlink_plan = probe(make_storage(cap=200, free=100))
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
        _write_bytes(hf1, 20)
        _write_bytes(actor1, oversized)
        _write_bytes(critic1, 20)
        (actor1.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("1", encoding="utf-8")
    case3_preflight = probe(make_storage(cap=220, free=0))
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
            # An unrelated root must not inherit this export's identity.
            foreign = base / "foreign"
            ensure_root_id(foreign)
            destination = foreign / "hf" / str(rollout_id)
            destination.parent.mkdir()
            export.rename(destination)
            assert not checkpoint_storage.hf_export_complete(destination, rollout_id, written_at=export_first)
            destination.rename(export)
            assert checkpoint_storage.hf_export_complete(export, rollout_id, written_at=export_first)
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
        assert not checkpoint_storage.hf_export_complete(export, rollout_id)
        assert link.read_bytes() == before
        write_published_start(export, first / rel_start, root_id=root_id, relative_start=rel_start)
        assert checkpoint_storage.hf_export_complete(export, rollout_id)


def interrupt_publication_after_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int):
    storage = _storage(tmp_path)
    publication = {"step": step, "metrics": {}, "objective": None, "algorithm_state": {}}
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
            (storage.pair_paths(0)[0] / checkpoint_storage.HF_COMPLETE_MARKER).unlink()
            receipt = durable_io.read_json(storage.receipt_path)
            durable_io.write_json(storage.receipt_path, {**receipt, "reward": 0.5})
            with pytest.raises(CheckpointStorageError, match="disagrees"):
                _storage(root).validate_capacity()
            assert storage.receipt_path.exists() and storage.intent_path.exists()
            storage.receipt_path.write_bytes(before[1])
            assert not _storage(root).validate_capacity()["blocked"]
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
    storage = _storage(tmp_path, jobs_root=tmp_path / "jobs")
    root = storage.root
    hf, actor = storage.pair_paths(0)
    _write_bytes(hf, 10)
    _write_bytes(actor, 10)
    (actor.parent / checkpoint_storage.MEGATRON_TRACKER).write_text("0", encoding="utf-8")
    victim = tmp_path / "victim.json"
    durable_io.write_json(victim, {"root_id": fake})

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
        publication={"step": step, "metrics": {}, "objective": None, "algorithm_state": {}},
    )
    job_dir = tmp_path / "jobs" / "job-0"
    durable_io.write_json(job_dir / "result.json", {"state": "failed", "metrics": {}, "error": "cancelled"})
    assert storage.terminal_intent_clears_tracker()
    restarted = _storage(tmp_path, jobs_root=tmp_path / "jobs")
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
        payload = durable_io.read_json(hf / checkpoint_storage.HF_COMPLETE_MARKER)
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
            measure=_logical_bytes,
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
        _write_bytes(export, 10)
        checkpoint_storage.write_hf_export_marker(export, rollout)
        write_published_start(export, Path("/wrong") / start, root_id=root_id, relative_start=start)
        writer = checkpoint_storage.published_export_directory(export, first / start)
        assert not checkpoint_storage.hf_export_complete(export, rollout, written_at=writer)
        (export / PUBLISHED_START).unlink()
        current = root / "recovery"
        first.rename(current)
        recovered = checkpoint_storage.recovered_start_path(current / relative, current / start)
        assert recovered == first / start
        write_published_start(current / relative, recovered, root_id=root_id, relative_start=start)
        for index in range(moves):
            destination = root / f"mount-{index}"
            current.rename(destination)
            current = destination
            export = current / relative
            writer = checkpoint_storage.published_export_directory(export, current / start)
            assert writer == first / relative
            assert checkpoint_storage.hf_export_complete(export, rollout, written_at=writer)
            assert not checkpoint_storage.hf_export_complete(export, rollout, written_at=root / "wrong" / relative)
