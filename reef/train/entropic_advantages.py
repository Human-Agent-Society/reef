"""Training, in the training service: TTT-Discover's advantages, which each backend's ``tttd`` algorithm computes for
a job.

``prepare_job`` of the Slime algorithm (``reef.train.slime_backend.objectives.tttd``) and of the Tinker algorithm
(``reef.train.tinker_backend.objectives.tttd``) both call ``comparison_set_advantages`` once for each job, with the
job's complete data. This module names no training backend and imports no torch.

The advantage of a rollout is relative to the other rollouts of its comparison set, the group that the recipe's
jobs class made (``reef.protocol.training.job_data.trajectory_groups``):

1. The weight of a rollout with reward ``r`` is ``exp(beta * r)``: a higher reward weighs more, and a larger
   ``beta`` moves more of the weight to the best rollouts.
2. ``beta`` is adaptive. Each set gets the ``beta`` at which ``softmax(beta * rewards)`` is at a KL divergence
   of ``log(2)`` from the uniform distribution. A set whose rewards are all multiplied by one positive number
   gets the same advantages, up to the precision of the search.
3. The advantage of a rollout is its weight divided by the mean weight of the other rollouts of the set, minus 1
   (leave-one-out). A rollout whose weight is the mean weight of the others gets 0.

A set can lose rollouts before the job: a rollout whose reply was cut at the token limit does not train. A set with
fewer than ``MIN_COMPARED_ROLLOUTS`` rollouts has no such ``beta``, so its rollouts get 0 and the other sets train.
"""

from __future__ import annotations

import math
from typing import Any

from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.training.job_data import JobData, trajectory_groups

#: The fewest rollouts that a comparison set compares. With two different rewards, the KL reaches log(2) at no finite
#: beta. One rollout has nothing to compare with.
MIN_COMPARED_ROLLOUTS = 3


def adaptive_entropic_advantages(rewards: list[float]) -> tuple[tuple[float, ...], float]:
    """Return the reference TTT-Discover LOO advantages and solved beta.

    This is a direct port of
    ``test-time-training/discover@6c40e82/ttt_discover/rl/train.py`` for
    ``adv_estimator == "entropic_adaptive_beta"``. Beta is selected so
    ``KL(softmax(beta * rewards) || uniform) == log(2)`` using the same
    expansion bound, 60 bisection iterations, stable reward shift, and
    leave-one-out normalizer.

    A group of two is refused. For unequal rewards its KL approaches ``log(2)`` only as beta tends to infinity.
    The smaller weight can disappear from the floating-point sum, giving the winner an advantage of ``1 / epsilon - 1``.
    """
    if not rewards:
        raise ValueError("an adaptive-entropic group cannot be empty")
    if len(rewards) == 2:
        raise ValueError("the KL target has no finite solution for two rollouts; use at least three rollouts")

    delta = math.log(2)
    beta_max = 1e6
    iterations = 60
    epsilon = 1e-12

    group_size = len(rewards)
    max_reward = max(rewards)

    # 1. Solve beta: the value at which KL(softmax(beta * rewards) || uniform) is log(2). A group of one rollout
    #    has no relative reward, and its beta is 0.
    beta: float | None
    if group_size < 2:
        beta = 0.0
    else:
        log_group_size = math.log(group_size)

        def estimated_kl(beta_scalar: float) -> float:
            logits = [beta_scalar * (r - max_reward) for r in rewards]
            max_logit = max(logits)
            exp_shifted = [math.exp(lg - max_logit) for lg in logits]
            sum_exp = sum(exp_shifted)
            log_sum_exp = math.log(sum_exp) + max_logit
            kl = 0.0
            for i in range(group_size):
                prob = exp_shifted[i] / sum_exp
                log_prob = logits[i] - log_sum_exp
                kl += prob * (log_prob + log_group_size)
            return kl

        # Double the upper bound until the KL reaches log(2). When the KL stays below it up to ``beta_max``, as
        # for a group of equal rewards, beta is the last bound.
        low, high = 0.0, 1.0
        if estimated_kl(high) < delta:
            while high < beta_max and estimated_kl(high) < delta:
                high *= 2.0
            beta = high if estimated_kl(high) < delta else None
        else:
            beta = None

        # Else bisect between 0 and the upper bound.
        if beta is None:
            for _ in range(iterations):
                midpoint = 0.5 * (low + high)
                if estimated_kl(midpoint) < delta:
                    low = midpoint
                else:
                    high = midpoint
            beta = high

    if beta is None:
        raise RuntimeError("adaptive beta search did not produce a value")
    # 2. The weight of each rollout, exp(beta * reward). The shift by the largest reward keeps the exponent at or
    #    below 0.
    exponentials = [math.exp(beta * (r - max_reward)) for r in rewards]
    # 3. The leave-one-out normalizer of a rollout: the mean weight of the other rollouts of the group.
    if group_size == 1:
        normalizers = exponentials
    else:
        total = sum(exponentials)
        normalizers = [(total - e) / (group_size - 1) for e in exponentials]
    # 4. The advantage: the weight over the normalizer, minus 1.
    advantages = tuple(e / (n + epsilon) - 1.0 for e, n in zip(exponentials, normalizers, strict=True))
    return advantages, beta


def comparison_set_advantages(data: JobData) -> tuple[tuple[float, ...], dict[str, Any]]:
    """The adaptive-entropic advantages of each comparison set of ``data``, one per trajectory, and their metrics.

    The advantages are in the order of the job's trajectories. Each rollout of a set with fewer than
    ``MIN_COMPARED_ROLLOUTS`` rollouts gets 0. The metrics hold the advantages (``advantages``), the beta of each
    set (``adaptive_betas``, 0 for such a small set), the number of the small sets (``small_groups``), and
    ``constant_groups_retained``: 1 when every set has one reward, else 0.
    ``ValueError``: a trajectory has no ``group_id`` or no finite reward, the trajectories of a set are not
    contiguous, or every set is too small, so the job has nothing to learn from.
    """
    comparison_sets = trajectory_groups(data)
    small_groups = sum(len(comparison_set) < MIN_COMPARED_ROLLOUTS for comparison_set in comparison_sets)
    if small_groups == len(comparison_sets):
        raise ValueError(
            f"no comparison set of the job has {MIN_COMPARED_ROLLOUTS} rollouts that can train; the sets have "
            f"{[len(comparison_set) for comparison_set in comparison_sets]}. A reply that was cut at its token limit "
            "does not train: use more rollouts per group, or a higher limit"
        )
    advantages: list[float] = []
    betas: list[float] = []
    for comparison_set in comparison_sets:
        rewards = [trajectory_reward(sample) for sample in comparison_set]
        if len(rewards) < MIN_COMPARED_ROLLOUTS:
            group_advantages, beta = (0.0,) * len(rewards), 0.0
        else:
            group_advantages, beta = adaptive_entropic_advantages(rewards)
        advantages.extend(group_advantages)
        betas.append(beta)
    normalized = tuple(advantages)
    # The jobs class leaves out constant-reward groups but keeps one when every group is constant; flag
    # that job's data (its advantages carry no signal).
    constant_groups = all(len({trajectory_reward(sample) for sample in group}) == 1 for group in comparison_sets)
    return normalized, {
        "advantages": normalized,
        "adaptive_betas": tuple(betas),
        "constant_groups_retained": int(constant_groups),
        "small_groups": small_groups,
    }


__all__ = ["adaptive_entropic_advantages", "comparison_set_advantages"]
