"""How a training backend cuts one job's data into optimizer steps: the parts that every backend shares.

``StepScheduling`` is the passes over the job data, the packing of its rollouts into steps by token count, and what
happens to a partial last step. ``RolloutUnit`` says which rows one step keeps together, and ``rollout_ids`` numbers the rollouts of one job's
data under it. ``pack_rollouts`` packs
rollouts by token count, and ``job_data_schedule_seed`` is the shuffle seed of one job's data. Each backend's
``schedule`` module (``reef.train.slime_backend.schedule``, ``reef.train.tinker_backend.schedule``) turns these
into its own step layout.
"""

from __future__ import annotations

import bisect
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from reef.core.trajectory.atif import source_record_id
from reef.protocol.training.job_data import JobData, trajectories

#: The rows one optimizer step keeps together: each sample alone, or the samples of one comparison set.
RolloutUnit = Literal["sample", "comparison_set"]


def rollout_ids(data: JobData, unit: RolloutUnit) -> list[int]:
    """One rollout id per trajectory of ``data``: its own index, or its comparison set's.

    A trajectory without a comparison set is its own rollout under either unit.
    """
    samples = trajectories(data)
    if unit == "sample":
        return list(range(len(samples)))
    groups: dict[tuple[str, str | int], int] = {}
    return [
        groups.setdefault(("group", item.group_id) if item.group_id is not None else ("sample", index), len(groups))
        for index, item in enumerate(samples)
    ]


@dataclass(frozen=True, slots=True)
class StepScheduling:
    """The passes over one job's data, the packing of its rollouts, and the handling of a partial last step.

    ``epochs`` is a positive int: the job trains all of its data that many
    times, each pass its own run of optimizer steps.
    ``shuffle`` reorders the rollouts in every pass, deterministically from the
    data's rows. ``remainder`` decides what happens when a pass's rollout
    count is not a multiple of the step size: ``"partial"`` trains the tail as
    one smaller last step, ``"drop"`` leaves it out, and ``"error"`` refuses the
    job data. ``packing_length`` is None or a positive int. When it is set,
    the job's rollouts are first packed into packs of at most that many
    tokens, and one optimizer step trains step-size packs instead of
    step-size rollouts; ``shuffle`` and ``remainder`` then apply to packs (see
    ``pack_rollouts``). The packs decide only which rollouts share a step: the
    loss and the micro-batches stay the component's. Each training backend's
    job parameters make the value (``SlimeJobParameters``,
    ``TinkerJobParameters``), and its ``schedule_job_data`` reads it, as does an
    objective's ``validate_scheduling``.
    """

    epochs: int = 1
    shuffle: bool = False
    remainder: Literal["partial", "drop", "error"] = "partial"
    packing_length: int | None = None

    @classmethod
    def from_parameter(cls, value: object) -> StepScheduling:
        """The value of a job's ``scheduling`` parameter: a mapping of some of the fields, the others at default.

        ``ValueError`` when ``value`` is not a mapping, names another key, or holds a field outside its domain.
        """
        if not isinstance(value, Mapping) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError(
                "the scheduling parameter must be an object of epochs, shuffle, remainder and packing_length"
            )
        return cls(**value)

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs <= 0:
            raise ValueError(f"StepScheduling.epochs must be a positive int, got {self.epochs!r}")
        if not isinstance(self.shuffle, bool):
            raise ValueError(f"StepScheduling.shuffle must be a bool, got {self.shuffle!r}")
        if self.remainder not in ("partial", "drop", "error"):
            raise ValueError(f"StepScheduling.remainder must be 'partial', 'drop' or 'error', got {self.remainder!r}")
        if self.packing_length is not None and (
            isinstance(self.packing_length, bool)
            or not isinstance(self.packing_length, int)
            or self.packing_length <= 0
        ):
            raise ValueError(
                f"StepScheduling.packing_length must be None or a positive int, got {self.packing_length!r}"
            )


def pack_rollouts(token_counts: Sequence[int], packing_length: int) -> list[list[int]]:
    """Pack rollouts of ``token_counts`` tokens into packs of at most ``packing_length`` tokens.

    The result lists every rollout index exactly once. Best-fit decreasing
    fills the packs: each rollout, longest first, goes into the pack whose
    free tokens it fills most closely, or into a new pack. A rollout longer
    than ``packing_length`` is a pack of its own. Packs are ordered by their
    first rollout, and the rollouts in a pack keep their order.
    """
    packs: list[list[int]] = []
    # (free tokens, pack index) of the packs that can take more, in ascending order.
    free_tokens: list[tuple[int, int]] = []
    for rollout in sorted(range(len(token_counts)), key=lambda index: (-token_counts[index], index)):
        position = bisect.bisect_left(free_tokens, (token_counts[rollout], -1))
        if position == len(free_tokens):
            packs.append([rollout])
            free, pack = packing_length - token_counts[rollout], len(packs) - 1
        else:
            free, pack = free_tokens.pop(position)
            packs[pack].append(rollout)
            free -= token_counts[rollout]
        if free > 0:
            bisect.insort(free_tokens, (free, pack))
    return sorted((sorted(pack) for pack in packs), key=lambda pack: pack[0])


def schedule_seed(data_id: str) -> int:
    """Deterministic shuffle seed for one job's data, stable across replays."""
    return zlib.crc32(data_id.encode("utf-8"))


def job_data_schedule_seed(data: JobData) -> int:
    """The shuffle seed of one job's data from its rows: a reload numbers the data again, the rows stay the same."""
    ids = [source_record_id(item) for item in trajectories(data)]
    return schedule_seed("|".join(ids) if ids else data.data_id)


__all__ = ["RolloutUnit", "StepScheduling", "job_data_schedule_seed", "pack_rollouts", "rollout_ids", "schedule_seed"]
