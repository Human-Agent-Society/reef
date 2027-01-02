"""Checkpoint storage with small files and a fake disk."""

from __future__ import annotations

from collections import namedtuple
from pathlib import Path

from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

Usage = namedtuple("Usage", "total used free")


def logical_bytes(path: Path) -> int:
    if not path.exists() or path.is_symlink() or path.is_file():
        return path.lstat().st_size if path.exists() or path.is_symlink() else 0
    return sum(logical_bytes(child) for child in path.iterdir())


def write_bytes(path: Path, size: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "data").write_bytes(b"x" * size)


def new_storage(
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
    write_bytes(source_hf, 10)
    write_bytes(source_megatron / "iter_0000000", 90)
    (source_megatron / "latest_checkpointed_iteration.txt").write_text("0", encoding="utf-8")
    return CheckpointStorage(
        RetentionSettings(policy=policy, max_storage_bytes=cap, min_free_space_bytes=min_free),
        hf_template=str(root / "hf" / "{rollout_id}"),
        megatron_root=root / "megatron",
        source_hf=source_hf,
        source_megatron=source_megatron,
        measure=logical_bytes,
        disk_usage=lambda path: Usage(1000, 1000 - free, free),
        lora=lora,
        critic_root=root / "megatron-critic" if critic else None,
        critic_save_interval=critic_save_interval,
        saves_optimizer=saves_optimizer,
        jobs_root=jobs_root,
    )


def complete_save(storage: CheckpointStorage, rollout_id: int, *, reward=None) -> None:
    with storage.admit(rollout_id=rollout_id) as plan:
        assert not plan["blocked"], plan
        for path, size in zip(storage.pair_paths(rollout_id), (40, 60), strict=True):
            write_bytes(path, size)
        (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text(str(rollout_id), encoding="utf-8")
        storage.complete(f"job-{rollout_id}", rollout_id, reward=reward)


def completed_storage(tmp_path: Path, rewards, **options) -> CheckpointStorage:
    storage = new_storage(tmp_path, **options)
    for rollout_id, reward in enumerate(rewards):
        complete_save(storage, rollout_id, reward=reward)
    return storage


def complete_with_critic(storage, rollout_id: int, *, critic_bytes: int | None = 10) -> None:
    with storage.admit(rollout_id=rollout_id) as plan:
        assert not plan["blocked"], plan
        pair = storage.pair_paths(rollout_id)
        for path, size in zip(pair, (40, 60), strict=True):
            write_bytes(path, size)
        (storage.megatron_root / "latest_checkpointed_iteration.txt").write_text(str(rollout_id), encoding="utf-8")
        if critic_bytes is not None and storage.critic_root is not None:
            write_bytes(storage.critic_root / f"iter_{rollout_id:07d}", critic_bytes)
            (storage.critic_root / "latest_checkpointed_iteration.txt").write_text(str(rollout_id), encoding="utf-8")
        storage.complete(f"job-{rollout_id}", rollout_id, reward=None)
