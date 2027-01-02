"""Slime checkpoint capacity and ranking policy, evaluated without reading the save root.

The store holds its lock while measuring the inventory and applying a plan. The
planner only sees the values of that inventory, including reservations and pins.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any

POLICIES = {"latest", "best_reward"}


@dataclass(frozen=True)
class RetentionSettings:
    """Ranking policy, storage cap and free-space floor. Explicit byte limits override the fractions."""

    policy: str = "latest"
    max_storage_fraction: float | None = 0.8
    min_free_space_fraction: float = 0.1
    max_storage_bytes: int | None = None
    min_free_space_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"checkpoint retention policy must be one of {sorted(POLICIES)}, got {self.policy!r}")
        if self.max_storage_bytes is None and self.max_storage_fraction is None:
            raise ValueError("checkpoint retention requires a storage cap")
        if self.max_storage_bytes is not None and self.max_storage_bytes <= 0:
            raise ValueError("max_storage_bytes must be positive when set")
        if self.min_free_space_bytes is not None and self.min_free_space_bytes < 0:
            raise ValueError("min_free_space_bytes must be non-negative")
        if (self.max_storage_fraction is not None and not 0 < self.max_storage_fraction <= 1) or not (
            0 <= self.min_free_space_fraction < 1
        ):
            raise ValueError("checkpoint storage fractions are out of range")
        if self.max_storage_bytes is self.min_free_space_bytes is None and (
            (self.max_storage_fraction or 0) + self.min_free_space_fraction > 1
        ):
            raise ValueError("max_storage_fraction + min_free_space_fraction must not exceed 1")

    def capacity_bytes(self, total: int) -> int:
        configured = self.max_storage_bytes or int(total * (self.max_storage_fraction or 0))
        return min(configured, total - self.free_floor_bytes(total))

    def free_floor_bytes(self, total: int) -> int:
        return (
            int(total * self.min_free_space_fraction)
            if self.min_free_space_bytes is None
            else self.min_free_space_bytes
        )


def retention_options(arguments: Sequence[str]) -> tuple[RetentionSettings, list[str]]:
    """Split Reef's ``--reef-checkpoint-*`` options from ``arguments``; return their config and the other arguments.

    The sizes take a unit (``size_bytes``). An option that is not given keeps
    its ``RetentionSettings`` default. Raise ``ValueError`` for a config that
    ``RetentionSettings`` refuses.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--reef-checkpoint-policy", dest="policy")
    parser.add_argument("--reef-checkpoint-max-storage-fraction", dest="max_storage_fraction", type=float)
    parser.add_argument("--reef-checkpoint-min-free-space-fraction", dest="min_free_space_fraction", type=float)
    parser.add_argument("--reef-checkpoint-max-storage", dest="max_storage_bytes", type=size_bytes)
    parser.add_argument("--reef-checkpoint-min-free-space", dest="min_free_space_bytes", type=size_bytes)
    options, remaining = parser.parse_known_args(list(arguments))
    return RetentionSettings(**vars(options)), remaining


def size_bytes(value: str) -> int:
    """The positive byte count of a size with a unit: ``B``, decimal ``KB`` to ``TB``, or binary ``KiB`` to ``TiB``."""
    match = re.fullmatch(r"(\d+)\s*(B|[KMGT]i?B)", value.strip(), re.IGNORECASE)
    if match is None:
        raise argparse.ArgumentTypeError("size must include a unit such as GB or GiB")
    unit = match[2].upper()
    size = int(match[1]) * (1024 if "I" in unit else 1000) ** "BKMGT".index(unit[0])
    if size <= 0:
        raise argparse.ArgumentTypeError("size must be positive")
    return size


@dataclass(frozen=True)
class RetentionCandidate:
    """The measured size and optional reward of a completed checkpoint.

    An outstanding publication pins it to a (job ID, step) until the caller decides the export.
    """

    size: int
    reward: float | None
    pending_publication: tuple[str, int] | None


def retention_plan(
    config: RetentionSettings,
    pairs: Mapping[int, RetentionCandidate],
    *,
    protected: Set[int],
    total_bytes: int,
    free_bytes: int,
    reservation: int,
    pending_committed_bytes: int,
    unowned_deferred_bytes: int,
    errors: Sequence[str],
    unknown: Sequence[str],
) -> dict[str, Any]:
    """Keep protected pairs, pending exports and the newest pair, then fill by policy.

    The store protects active, tracked, source and in-progress rollouts. A pending save already occupies
    part of its reservation. Read-only preflight can instead credit deferred files that reconciliation frees.
    A blocked plan still lists the projected victims for diagnostics. It authorizes no deletion.
    """
    free_floor = config.free_floor_bytes(total_bytes)
    capacity = config.capacity_bytes(total_bytes)
    keep_ids = set(protected).intersection(pairs)
    if pairs:
        keep_ids.add(max(pairs))
    keep_ids.update(rollout_id for rollout_id, pair in pairs.items() if pair.pending_publication is not None)
    kept_bytes = sum(pairs[rollout_id].size for rollout_id in keep_ids)
    live_bytes = sum(pair.size for pair in pairs.values())
    cap_reservation = max(reservation, pending_committed_bytes)
    remaining_reserve = max(0, reservation - pending_committed_bytes)
    available_free = free_bytes + unowned_deferred_bytes
    budget = min(capacity - cap_reservation, available_free + live_bytes - remaining_reserve - free_floor)

    def rank(rollout_id: int) -> tuple[int, float, int]:
        reward = pairs[rollout_id].reward
        if config.policy == "latest" or reward is None:
            return (1, 0.0, -rollout_id)
        return (0, -float(reward), -rollout_id)

    for rollout_id in sorted(pairs.keys() - keep_ids, key=rank):
        if kept_bytes + pairs[rollout_id].size <= budget:
            keep_ids.add(rollout_id)
            kept_bytes += pairs[rollout_id].size
    blocked_reasons = list(errors)
    if reservation <= 0:
        blocked_reasons.append("cannot estimate one paired checkpoint")
    if unknown:
        blocked_reasons.append(f"unowned checkpoint assets: {', '.join(unknown)}")
    if kept_bytes + cap_reservation > capacity:
        blocked_reasons.append("protected checkpoints plus reservation exceed the managed storage cap")
    if available_free + (live_bytes - kept_bytes) - remaining_reserve < free_floor:
        blocked_reasons.append("checkpoint reservation would violate the filesystem free-space floor")
    if blocked_reasons:
        for rollout_id, pair in pairs.items():
            if pair.pending_publication is not None:
                job_id, step = pair.pending_publication
                blocked_reasons.append(
                    f"pending checkpoint publication for job {job_id} step {step} (rollout {rollout_id})"
                )
    return {
        "blocked": bool(blocked_reasons),
        "reasons": blocked_reasons,
        "capacity_bytes": capacity,
        "min_free_bytes": free_floor,
        "filesystem_free_bytes": free_bytes,
        "reservation_bytes": reservation,
        "delete": sorted(pairs.keys() - keep_ids),
    }
