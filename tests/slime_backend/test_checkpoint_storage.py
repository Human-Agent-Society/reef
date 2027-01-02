"""Checkpoint storage: critic assets, retention, capacity and reclamation."""

from __future__ import annotations

import fcntl
import multiprocessing
import os
from multiprocessing.synchronize import Event
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.storage import durable_files as durable_io
from reef.train.slime_backend.reef_adapters.training_job import checkpoint_files
from reef.train.slime_backend.reef_adapters.training_job import storage as checkpoint_storage
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    CheckpointStorageError,
    critic_checkpoint_due,
)
from reef.train.slime_backend.reef_adapters.training_job.recovery import tombstone_path
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings, retention_options
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from tests.support.checkpoint_storage import (
    Usage,
    complete_save,
    complete_with_critic,
    completed_storage,
    logical_bytes,
    new_storage,
    write_bytes,
)


def enter_storage_lock(root: Path, attempting: Event, entered: Event) -> None:
    """Open the parent's checkpoint paths in a fresh process and signal lock acquisition."""
    storage = CheckpointStorage(
        RetentionSettings(), hf_template=str(root / "hf" / "{rollout_id}"), megatron_root=root / "megatron"
    )
    with storage.lock_path.open("rb") as lock, pytest.raises(BlockingIOError):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempting.set()
    with storage.hold_lock():
        assert storage.check_rollout_owner("job-0", 0)
        assert [(path / "data").stat().st_size for path in storage.pair_paths(0)] == [40, 60]
        entered.set()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(interval=st.integers(1, 6), periods=st.integers(1, 2))
@example(interval=2, periods=1)
def test_critic_assets_are_required_exactly_on_commit_boundaries_and_retries_are_safe(interval, periods):
    with TemporaryDirectory() as directory:
        storage = new_storage(Path(directory), critic=True, critic_save_interval=interval, cap=1000)
        assert storage.critic_root is not None
        for rollout in range(interval * periods):
            critic = storage.critic_root / f"iter_{rollout:07d}"
            pair = storage.pair_paths(rollout)
            assert storage.asset_paths(rollout) == (*pair, critic)
            if (rollout + 1) % interval:
                assert storage.required_assets(rollout) == pair
                complete_save(storage, rollout, reward=1.0)
                assert not critic.exists()
            else:
                assert storage.required_assets(rollout) == (*pair, critic)
                with storage.admit(rollout_id=rollout) as plan:
                    assert not plan["blocked"], plan
                    for path, size in zip(pair, (40, 60), strict=True):
                        write_bytes(path, size)
                    (storage.megatron_root / checkpoint_files.MEGATRON_TRACKER).write_text(str(rollout))
                    with pytest.raises(CheckpointStorageError, match="missing or unsafe"):
                        storage.complete(f"job-{rollout}", rollout, reward=1.0)
                    assert not storage._record_path(rollout).exists()
                    write_bytes(critic, 30)
                    (storage.critic_root / checkpoint_files.MEGATRON_TRACKER).write_text(str(rollout))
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
        storage = new_storage(tmp_path, saves_optimizer=saves_optimizer)
        assert checkpoint_files.checkpoint_has_optimizer_state(storage.megatron_root, rollout) is None
        complete_save(storage, rollout)
        # The driver died before recording the rollout. A new save policy only applies to future saves.
        restarted = new_storage(tmp_path, saves_optimizer=not saves_optimizer)
        restarted.complete(f"job-{rollout}", rollout, reward=None)
        assert checkpoint_files.checkpoint_has_optimizer_state(storage.megatron_root, rollout) is saves_optimizer

        # A record written before records kept the field stays valid and cannot say.
        record = durable_io.read_json(storage._record_path(rollout)) or {}
        record.pop("has_optimizer_state")
        durable_io.write_json(storage._record_path(rollout), record)
        assert not storage.validate_capacity()["blocked"]
        assert checkpoint_files.checkpoint_has_optimizer_state(storage.megatron_root, rollout) is None

        durable_io.write_json(storage._record_path(rollout), {**record, "has_optimizer_state": invalid})
        assert "invalid checkpoint catalog record" in " ".join(storage.validate_capacity()["reasons"])


@pytest.mark.integration
def test_critic_checkpoint_cadence_counts_from_the_first_commit(tmp_path: Path) -> None:
    for interval in (1, 3, 8):
        storage = new_storage(tmp_path, critic=True, critic_save_interval=interval)
        assert storage.critic_root is not None
        for rollout_id in range(17):
            due = (rollout_id + 1) % interval == 0
            assert critic_checkpoint_due(rollout_id, interval) is due
            expected = storage.pair_paths(rollout_id)
            if due:
                expected = (*expected, storage.critic_root / f"iter_{rollout_id:07d}")
            assert storage.required_assets(rollout_id) == expected
    with pytest.raises(ValueError, match="critic_save_interval"):
        new_storage(tmp_path, critic=True, critic_save_interval=0)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(legacy=st.booleans(), count=st.integers(3, 7))
@example(legacy=False, count=3)
@example(legacy=True, count=4)
def test_critic_retention_reclaims_whole_groups_across_actor_only_upgrades(legacy, count):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        if legacy:
            complete_with_critic(new_storage(root), 0)
        storage = new_storage(root, critic=True, cap=330)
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
        storage = new_storage(tmp_path, critic=True)
        complete_with_critic(storage, 0)
        foreign = storage.critic_root / name
        write_bytes(foreign, size)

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
        write_bytes(model, hf)
        write_bytes(checkpoint / "iter_0000000", native)
        (checkpoint / checkpoint_files.MEGATRON_TRACKER).write_text("0")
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
                    measure=logical_bytes,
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
        storage = completed_storage(root, rewards)
        artifacts = storage.root / "artifacts.git"
        write_bytes(artifacts, 50)
        latest = len(rewards) - 1
        eligible = list(range(latest))
        if policy == "best_reward":
            eligible.sort(key=lambda index: float("-inf") if rewards[index] is None else rewards[index])
        for count in range(len(rewards)):
            constrained = new_storage(root, policy=policy, cap=100 * (len(rewards) + 1 - count))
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
        storage = completed_storage(tmp_path, (None,) * (protected + 3))
        constrained = new_storage(tmp_path, cap=300)
        if protection == "tracker":
            (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text(str(protected), encoding="utf-8")
        elif protection == "alias":
            source = tmp_path / "tracker-source"
            source.mkdir()
            (source / f"iter_{protected:07d}").symlink_to(storage.pair_paths(protected)[1], target_is_directory=True)
            (source / checkpoint_files.MEGATRON_TRACKER).write_text(str(protected))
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
        storage = completed_storage(Path(directory), (None,) * (reclaims + 1), min_free=100)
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
        assert [int(record["rollout_id"]) for record in storage.catalog.records()[0]] == [reclaims]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(count=st.integers(1, 6))
@example(count=1)
def test_repeated_capacity_checks_use_only_cataloged_sizes(count):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        storage = completed_storage(tmp_path, [None] * count)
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
        storage = new_storage(tmp_path)
        complete_save(storage, 0)
        (storage.megatron_root / ".latest_checkpointed_iteration.txt.crash.tmp").write_text(value, encoding="utf-8")
        assert not new_storage(tmp_path).validate_capacity(active_rollouts={0})["blocked"]
        assert (storage.megatron_root / checkpoint_files.MEGATRON_TRACKER).read_text() == "0"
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
            new_storage(tmp_path)
        (root / "hf").unlink()
        storage = new_storage(tmp_path)
        durable_io.mkdir_durable(storage.meta_root)
        storage.lock_path.symlink_to(victim)
        with pytest.raises(OSError):
            storage.validate_capacity()
        assert victim.read_bytes() == target and list(outside.iterdir()) == [victim]
        storage.lock_path.unlink()
        assert not storage.validate_capacity()["blocked"]


@pytest.mark.integration
def test_admission_excludes_another_process_until_the_complete_pair_is_visible(tmp_path: Path):
    storage = new_storage(tmp_path)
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
                write_bytes(path, size)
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
        storage = new_storage(tmp_path)
        complete_save(storage, 0)
        unknown = storage.hf_root / "operator-copy"
        write_bytes(unknown, 20)
        target = tmp_path / "outside"
        write_bytes(target, size)
        symlink = storage.megatron_root / "iter_0000009"
        symlink.symlink_to(target, target_is_directory=True)
        orphan = storage.hf_root / ".reef-delete-4-unowned"
        write_bytes(orphan, 10)

        plan = new_storage(tmp_path, cap=cap).validate_capacity(active_rollouts={0})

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
        storage = new_storage(tmp_path, cap=cap)
        with storage.admit(rollout_id=0) as plan:
            assert not plan["blocked"]
            hf, megatron = storage.pair_paths(0)
            write_bytes(hf, hf_size)
            write_bytes(megatron, actor_size)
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
        storage = new_storage(tmp_path)
        complete_save(storage, first, reward=0.0)
        complete_save(storage, first + 1, reward=1.0)
        crashing = new_storage(tmp_path, cap=250)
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

        record = durable_io.read_json(crashing._record_path(first))
        tombstone = tombstone_path(hf, first, record["job_id"])
        assert record["status"] == "DELETING"
        assert tombstone.exists()
        assert fault != "rename" or megatron.exists()

        monkeypatch.undo()
        recovered = new_storage(tmp_path, cap=250)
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
        storage = new_storage(tmp_path)
        storage.records_root.mkdir(parents=True)
        (storage.records_root / "broken.json").write_text(partial, encoding="utf-8")

        plan = storage.validate_capacity()

        assert plan["blocked"]
        assert "invalid checkpoint catalog" in " ".join(plan["reasons"])
        assert (storage.records_root / "broken.json").read_text() == partial
        (storage.records_root / "broken.json").unlink()
        assert not storage.validate_capacity()["blocked"]
