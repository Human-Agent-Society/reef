"""The ``sft`` loss family: Slime's ``sft_loss`` on the default policy row.

``reef.train.slime_backend.objectives.loss_families`` knows this family by reference, and
a job names it ``sft``. The module imports no torch, so the training service
imports it too.
"""

from __future__ import annotations

from argparse import Namespace
from typing import Any

from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.protocol.samples import TrajectorySample
from reef.train.slime_backend.objectives.base import SlimeAlgorithm


class SftAlgorithm(SlimeAlgorithm):
    """Train each response token that the loss mask selects, with the same weight. Rollout log probs are not necessary."""

    name = "sft"
    loss_type = "sft_loss"
    advantages = "forbidden"
    loss_terms = frozenset()
    # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
    supports_multiple_epochs = True
    forbidden_advantages_message = (
        "sft ignores advantages: Slime's sft_loss trains each response token with the same weight. "
        "It would silently discard the advantages of the payload. For a reward-weighted objective, "
        "use a loss family that reads advantages."
    )

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        return None

    def shape_sample_row(self, sample: TrajectorySample) -> list[Any]:
        """The default row, with reward 0 for a trajectory that records none: ``sft_loss`` reads no reward.

        Uploaded demonstrations usually carry no reward, and a trajectory from records holds ``None`` for it. A
        recorded reward must still be finite.
        """
        reward = 0.0 if sample.metadata.get("reward") is None else trajectory_reward(sample)
        return [
            source_record_id(sample),
            list(sample.training.get("tokens", [])),
            list(sample.training.get("loss_mask", [])),
            list(sample.training.get("rollout_log_probs", [])),
            reward,
        ]


__all__ = ["SftAlgorithm"]
