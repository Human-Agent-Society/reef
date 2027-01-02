"""Training, in the training service: TTT-Discover's advantages, which each backend's ``tttd`` algorithm computes for
a job.

``prepare_job`` of the Slime algorithm (``reef.train.slime_backend.objectives.tttd``) and of the Tinker algorithm
(``reef.train.tinker_backend.objectives.tttd``) both call ``comparison_set_advantages`` once for each job, with the
job's complete data. This module names no training backend and imports no torch.

The advantage of a rollout is relative to the other rollouts of its comparison set, the group that its
``group_id`` names (``reef.protocol.training.job_data.trajectory_groups``):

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
import sys
from typing import Any

from reef.protocol.training.job_data import JobData, group_attempts, trajectory_groups
from reef.train.objectives import attempt_reward

#: The fewest rollouts that a comparison set compares. With two different rewards, the KL reaches log(2) at no finite
#: beta. One rollout has nothing to compare with.
MIN_COMPARED_ROLLOUTS = 3


def adaptive_entropic_advantages(rewards: list[float]) -> tuple[tuple[float, ...], float]:
    """Return the reference TTT-Discover LOO advantages and solved beta.

    This follows
    ``test-time-training/discover@6c40e82/ttt_discover/rl/train.py`` for
    ``adv_estimator == "entropic_adaptive_beta"``. Beta is selected so
    ``KL(softmax(beta * rewards) || uniform) == log(2)`` using the original
    expansion bound, a scale-aware bracket, 60 bisection iterations, and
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

    # Shift before multiplying to preserve small differences on a large common baseline. If opposite
    # finite rewards overflow the subtraction, scale first. The two products then have opposite signs.
    gaps = [value - max_reward for value in rewards]

    def shifted_logits(scale: float) -> list[float]:
        return [
            scale * gap if math.isfinite(gap) else scale * value - scale * max_reward
            for value, gap in zip(rewards, gaps, strict=True)
        ]

    log_group_size = math.log(group_size)

    def estimated_kl(scale: float) -> float:
        logits = shifted_logits(scale)
        weights = [math.exp(logit) for logit in logits]
        total = math.fsum(weights)
        log_total = math.log(total)
        # A zero mass contributes zero even if its logit is negative infinity.
        return math.fsum(
            weight / total * (logit - log_total + log_group_size)
            for weight, logit in zip(weights, logits, strict=True)
            if weight
        )

    # 1. Keep the original expansion limit for constant rewards and other groups below the target.
    if group_size == 1:
        beta = 0.0
    else:
        low, high = 0.0, 1.0
        while high < beta_max and estimated_kl(high) < delta:
            high *= 2.0
        if estimated_kl(high) >= delta:
            if high == 1.0 and estimated_kl(0.5) >= delta:
                # Locate the root within a factor of two before spending the 60 bisections on precision.
                # At 2**-1024 the span of finite binary64 rewards is below 2 in logit units. The KL
                # is at most span**2 / 8, hence below log(2).
                left, right = -sys.float_info.max_exp, 0
                while right - left > 1:
                    power = (left + right) // 2
                    if estimated_kl(math.ldexp(1.0, power)) < delta:
                        left = power
                    else:
                        right = power
                high = math.ldexp(1.0, right)
            for _ in range(iterations):
                midpoint = 0.5 * (low + high)
                if estimated_kl(midpoint) < delta:
                    low = midpoint
                else:
                    high = midpoint
        beta = high
    # 2. Use the same shift for the leave-one-out weights.
    exponentials = [math.exp(logit) for logit in shifted_logits(beta)]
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
    """The adaptive-entropic advantages of each comparison set of ``data``, one per sample, and their metrics.

    The advantages are in the order of the job's samples. Consecutive segments of one multi-segment attempt
    (``training["segment"]``) count once as one rollout in the set's size, beta search, and leave-one-out
    normalizer, and each segment receives its attempt's advantage. Each sample of a set with fewer than
    ``MIN_COMPARED_ROLLOUTS`` attempts gets 0. The metrics hold the advantages (``advantages``), the beta of each
    set (``adaptive_betas``, 0 for such a small set), the number of the small sets (``small_groups``), and
    ``constant_groups_retained``: 1 when every set has one reward, else 0.
    ``ValueError``: a trajectory has no ``group_id`` or no finite reward, the trajectories of a set are not
    contiguous, a set has malformed segments or segments of one attempt with different rewards, or every set is
    too small, so the job has nothing to learn from.
    """
    comparison_sets = [group_attempts(group) for group in trajectory_groups(data)]
    small_groups = sum(len(comparison_set) < MIN_COMPARED_ROLLOUTS for comparison_set in comparison_sets)
    if small_groups == len(comparison_sets):
        raise ValueError(
            f"no comparison set of the job has {MIN_COMPARED_ROLLOUTS} rollouts that can train; the sets have "
            f"{[len(comparison_set) for comparison_set in comparison_sets]}. A reply that was cut at its token limit "
            "does not train: use more rollouts per group, or a higher limit"
        )
    advantages: list[float] = []
    betas: list[float] = []
    constant_groups = True
    for comparison_set in comparison_sets:
        rewards = [attempt_reward(attempt) for attempt in comparison_set]
        if len(set(rewards)) != 1:
            constant_groups = False
        if len(rewards) < MIN_COMPARED_ROLLOUTS:
            group_advantages, beta = (0.0,) * len(rewards), 0.0
        else:
            group_advantages, beta = adaptive_entropic_advantages(rewards)
        for attempt, advantage in zip(comparison_set, group_advantages, strict=True):
            advantages.extend(advantage for _ in attempt)
        betas.append(beta)
    normalized = tuple(advantages)
    # Flag the data whose groups all have a constant reward: its advantages carry no signal.
    return normalized, {
        "advantages": normalized,
        "adaptive_betas": tuple(betas),
        "constant_groups_retained": int(constant_groups),
        "small_groups": small_groups,
    }


__all__ = ["adaptive_entropic_advantages", "comparison_set_advantages"]
