"""Training, in the training service: the row that an SAO sample becomes, and the data of a rollout from the rows.

``SaoAlgorithm`` calls ``sao_sample_row`` for each sample of a job, when the service prepares the job, and
``build_sao_rollout_data`` with the rows of each rollout, before the data goes to the GPU workers. This module
imports no torch.

The row is the policy row that most algorithms share, with three more columns:

- ``action_mask``: 1 for each token of the response span that the model generated, 0 for each token between two
  replies that the environment gave (a tool result, a user turn). The advantages run over the action tokens only
  (``worker.py``).
- ``producing_artifact_id``: the artifact that sampled the rollout, for the count of the policies in a job.
- ``rollout_created_at``: the time of the rollout's last call, for the queue-age metric.

The row holds no advantage. The critic's values make the advantages, on the workers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.protocol.training.job_data import TrajectorySample
from reef.train.slime_backend.policy_rows import build_policy_rollout_data, validate_policy_columns

ROW_SHAPE = (
    "[source_id, tokens, loss_mask, rollout_log_probs, reward, action_mask, producing_artifact_id, rollout_created_at]"
)


def sao_sample_row(sample: TrajectorySample) -> list[Any]:
    """One sample as SAO's row of eight columns (``ROW_SHAPE``), which ``build_sao_rollout_data`` reads back.

    The first five columns are the shared policy row. ``rollout_log_probs`` is empty for a sample that the
    training service rendered: the actor computes the old-policy log-probabilities itself.
    """
    return [
        source_record_id(sample),
        list(sample.training.get("tokens", [])),
        list(sample.training.get("loss_mask", [])),
        list(sample.training.get("rollout_log_probs", [])),
        # The report's score: one reward for the whole rollout.
        trajectory_reward(sample),
        # A rendered sample's actions are the tokens that it trains.
        list(sample.training.get("action_mask") or sample.training.get("loss_mask", [])),
        sample.artifact_id,
        sample.training.get("rollout_created_at", None),
    ]


def build_sao_rollout_data(payload: Mapping[str, Any], samples: Sequence, loss_family: str) -> dict:
    """Check SAO's rows and convert them into Slime's rollout data.

    ``samples`` holds the rows of ``sao_sample_row``, and ``loss_family`` is the name that the data gets as its
    ``loss``. The shared policy builder makes the columns of the policy row. This function checks the three
    other columns and adds them as ``action_masks``, ``producing_artifact_ids`` and ``rollout_created_ats``.
    ``ValueError``: a row that has not the eight columns, or a column that the policy checks refuse.
    The payload holds no ``advantages``: ``SaoAlgorithm`` forbids them, and ``to_slime_rollout_data`` checks it.
    """
    base_rows: list[list[Any]] = []
    action_masks: list[list[int]] = []
    producing_artifact_ids: list[str | None] = []
    rollout_created_ats: list[float | None] = []

    for sample_index, row in enumerate(samples):
        if not isinstance(row, Sequence) or isinstance(row, str | bytes) or len(row) != 8:
            raise ValueError(f"SAO sample {sample_index} must be {ROW_SHAPE}")
        (
            source_id,
            row_tokens,
            row_loss_mask,
            row_log_probs,
            reward,
            row_action_mask,
            producing_artifact_id,
            rollout_created_at,
        ) = row
        row_tokens, row_loss_mask, row_log_probs, row_action_mask, reward = validate_policy_columns(
            f"SAO sample {sample_index}",
            row_tokens,
            row_loss_mask,
            row_log_probs,
            reward,
            action_mask=row_action_mask,
        )
        if row_action_mask is None:
            raise RuntimeError("validated SAO sample has no action mask")

        base_rows.append([source_id, row_tokens, row_loss_mask, row_log_probs, reward])
        action_masks.append(row_action_mask)
        producing_artifact_ids.append(None if producing_artifact_id is None else str(producing_artifact_id))
        rollout_created_ats.append(None if rollout_created_at is None else float(rollout_created_at))

    data = build_policy_rollout_data({**dict(payload), "samples": base_rows}, base_rows, loss_family)
    data["action_masks"] = action_masks
    data["producing_artifact_ids"] = producing_artifact_ids
    data["rollout_created_ats"] = rollout_created_ats
    return data


__all__ = ["ROW_SHAPE", "build_sao_rollout_data", "sao_sample_row"]
