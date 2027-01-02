"""The built-in ``tttd`` algorithm on Tinker: TTT-Discover's algorithm, with Tinker's built-in importance-sampling
loss.

The training service resolves ``TttdTinkerAlgorithm`` for a job whose ``objective`` is ``tttd``. Once for each job, it
calls ``prepare_job`` with the job's complete data, which gives each rollout its adaptive-entropic advantage
(``reef.train.entropic_advantages``), as the Slime algorithm does. For each optimizer step, it calls ``inputs`` with
the rows of the step. Tinker computes the loss on its side: ``importance_sampling`` takes a log-probability and an
advantage for each token and sums ``-(p / q) * advantage`` over the tokens. So this class only shapes the advantages
of each token, and adds the KL penalty to the frozen base model to them.

``reef.train.slime_backend.objectives.tttd`` is the same method on Slime, where the algorithm computes the loss
itself. This module imports no Tinker SDK and no torch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from reef.protocol.training.job_data import JobData
from reef.train.entropic_advantages import comparison_set_advantages
from reef.train.objectives import TrainingSignal, next_steps
from reef.train.tinker_backend.objectives.base import MatrixInput, TinkerAlgorithm, TokenRow


class TttdTinkerAlgorithm(TinkerAlgorithm):
    """The ``tttd`` algorithm on Tinker: adaptive-entropic advantages on Tinker's ``importance_sampling`` loss,
    with a centered KL penalty to the frozen base model.

    Values: the attributes of ``TinkerAlgorithm``; ``name`` is ``tttd``. ``rollout_unit`` is ``attempt``, since the
    advantages count attempts: the segments of one attempt train in one optimizer step. A job's ``objective``
    parameter selects the class by its built-in name. ``loss_fn`` is Tinker's ``importance_sampling``. A job trains
    its data once.
    Purpose: ``BUILTIN_ALGORITHMS`` holds it as ``tttd``, the name that a job of ``recipes/tttd`` gives. The training
    service calls ``prepare_job`` once for each job and ``inputs`` for each optimizer step. With a ``kl_coef`` above
    0, the service also gives the log-probabilities of each row's response tokens under the frozen base model.
    """

    name = "tttd"
    rollout_unit = "attempt"
    loss_fn = "importance_sampling"
    # The KL penalty reads the frozen base model's log-probability of each response token.
    needs_base_logprobs = True
    # The ratio of the loss is not clipped, so a second pass over the data, which is off-policy, is refused.
    supports_multiple_epochs = False

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """Every job trains. Each rollout's advantage comes from the rewards of its whole comparison set.

        The metrics are those of ``comparison_set_advantages``. ``ValueError``: no comparison set has three rollouts.
        The state counts the jobs (``steps``).
        """
        advantages, metrics = comparison_set_advantages(data)
        steps = next_steps(state)
        return TrainingSignal("train", {"steps": steps}, {**metrics, "steps": steps}, advantages)

    def inputs(
        self, rows: Sequence[TokenRow], base_logprobs: Sequence[Sequence[float]], *, kl_coef: float
    ) -> list[dict[str, list[Any] | MatrixInput]]:
        # Without a KL coefficient, each response token has the advantage of its rollout.
        if not kl_coef:
            return [row.inputs([row.advantage] * len(row.mask)) for row in rows]
        if len(base_logprobs) != len(rows):
            raise ValueError("TTTD base KL requires one frozen-base log-probability row per sample")

        # 1. At each token that the loss mask selects, the difference between the sampled log-probability and
        #    the frozen base model's: how far the policy has moved from the base.
        differences = []
        count = 0
        for row, base in zip(rows, base_logprobs, strict=True):
            if len(base) != len(row.mask):
                raise ValueError("TTTD base KL must align with response tokens")
            differences.append(
                [(sampled - frozen) * mask for sampled, frozen, mask in zip(row.logprobs, base, row.mask, strict=True)]
            )
            count += sum(row.mask)
        if count <= 0:
            raise ValueError("TTTD base KL requires at least one selected response token")

        # 2. The average difference over the selected tokens of the step.
        mean = sum(sum(values) for values in differences) / count

        # 3. The centered penalty: a selected token whose difference is above the average loses advantage, and
        #    one below the average gains it. The mask selects the tokens of the KL penalty only: the policy term
        #    keeps the rollout's advantage on every response token, forced prefill tokens included, as on Slime.
        return [
            row.inputs(
                [
                    row.advantage + kl_coef * mask * (mean - difference)
                    for mask, difference in zip(row.mask, values, strict=True)
                ]
            )
            for row, values in zip(rows, differences, strict=True)
        ]


__all__ = ["TttdTinkerAlgorithm"]
