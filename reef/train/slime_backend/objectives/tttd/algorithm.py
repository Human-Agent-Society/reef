"""Training, in the training service: TTT-Discover's algorithm on Slime, the built-in ``tttd``.

The training service resolves ``TttdAlgorithm`` when it starts, and so does each GPU worker. Once for each job,
the service calls ``prepare_job`` with the job's complete data: one step of the search, as the comparison sets
that the recipe's groups make (``reef.protocol.training.job_data.trajectory_groups``). ``prepare_job`` gives each rollout its
adaptive-entropic advantage (``reef.train.entropic_advantages``). It runs before the service cuts the data into
optimizer steps and data-parallel parts, so each advantage comes from the whole comparison set.

The class also says what the loss needs from Slime, and checks the backend's arguments for it. This module
imports no torch. The KL penalty and the loss run on the GPU workers, in the two functions of ``worker.py`` that
the class names.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from typing import Any

from reef.protocol.training.job_data import JobData
from reef.train.entropic_advantages import comparison_set_advantages
from reef.train.objectives import TrainingSignal, next_steps
from reef.train.slime_backend.objectives.base import SlimeAlgorithm, is_finite_number


class TttdAlgorithm(SlimeAlgorithm):
    """The ``tttd`` algorithm: adaptive-entropic advantages, a KL penalty to the frozen base model, and an
    importance-sampling loss that is summed over tokens.

    Values: the attributes of ``SlimeAlgorithm``; ``name`` is ``tttd``. A job's ``objective`` parameter selects
    the class by its built-in name. A job trains its data once. An optimizer step can hold a part of a comparison
    set (``rollout_unit`` is ``sample``).
    Purpose: ``BUILTIN_ALGORITHMS`` holds it as ``tttd``, the name that a job of ``recipes/tttd`` gives. The training
    service calls ``prepare_job`` once for each job. Each worker imports the two functions that the class names: the
    KL penalty on the advantages (``token_advantages``), and the loss (``loss``).

    The algorithm needs a positive ``--kl-coef`` (the paper's value is 0.1). The KL penalty reads the
    log-probabilities of the frozen base model, and Slime makes that reference model only when ``--kl-coef`` is
    not 0. The algorithm does not set the option: the deployment gives it in ``training.options``, and
    ``validate_specific_args`` refuses a value that is not a positive finite number.
    """

    name = "tttd"
    # The worker module's ``tttd_loss`` is the whole loss, in place of Slime's ``policy_loss``.
    loss_type = "custom_loss"
    # The loss reads one advantage for each rollout, which ``prepare_job`` gives.
    advantages = "required"
    loss_terms = frozenset({"kl-coef"})
    # Slime's advantage pass stays on: it computes the frozen-base log-probabilities and then calls
    # ``tttd_advantages``, which adds the KL penalty.
    allows_slime_advantage_computation = True
    # ``tttd_advantages`` adds the KL penalty over each rollout's whole response.
    supports_context_parallel = False
    # The ratio of the loss is not clipped, so a second pass over the data, which is off-policy, is refused.
    supports_multiple_epochs = False
    # GPU workers, in Slime's advantage pass: the KL penalty to the frozen base model on each token's advantage.
    token_advantages = "reef.train.slime_backend.objectives.tttd.worker:tttd_advantages"
    # GPU workers, at each optimizer step: the importance-sampling loss, summed over tokens.
    loss = "reef.train.slime_backend.objectives.tttd.worker:tttd_loss"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """Every job trains. Each rollout's advantage comes from the rewards of its whole comparison set.

        The metrics are those of ``comparison_set_advantages``. ``ValueError``: no comparison set has three rollouts.
        The state counts the jobs (``steps``).
        """
        advantages, metrics = comparison_set_advantages(data)
        steps = next_steps(state)
        return TrainingSignal("train", {"steps": steps}, {**metrics, "steps": steps}, advantages)

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        if not args.compute_advantages_and_returns:
            raise RuntimeError(f"{source} requires Slime advantage computation for frozen-base KL")
        # A zero coefficient would also drop the reference model that the frozen-base KL reads (Slime makes it
        # only when kl_coef != 0), so the coefficient is a tunable positive number, not a pinned constant.
        if not is_finite_number(args.kl_coef) or args.kl_coef <= 0:
            raise RuntimeError(f"{source} requires a positive finite --kl-coef (paper setting: 0.1)")


__all__ = ["TttdAlgorithm"]
