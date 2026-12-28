"""Dependency-free SAO numerics used as a parity-test oracle."""

from __future__ import annotations

from math import exp

DEFAULT_EPS_LOW = 0.3
DEFAULT_EPS_HIGH = 5.0
DEFAULT_GAMMA = 1.0
DEFAULT_LAMBDA = 1.0


def importance_ratios(policy_log_probs: list[float], rollout_log_probs: list[float]) -> list[float]:
    """Return token ratios ``exp(logπ_policy - logπ_rollout)``."""
    return [exp(policy - rollout) for policy, rollout in zip(policy_log_probs, rollout_log_probs, strict=True)]


def calibration_weights(
    ratios: list[float], eps_low: float = DEFAULT_EPS_LOW, eps_high: float = DEFAULT_EPS_HIGH
) -> list[float]:
    """Keep ratios inside the open trust region and zero the others."""
    low, high = 1.0 - eps_low, 1.0 + eps_high
    return [ratio if low < ratio < high else 0.0 for ratio in ratios]


def skip_observation_gae(
    values: list[float],
    rewards: list[float],
    action_mask: list[int],
    gamma: float = DEFAULT_GAMMA,
    lambd: float = DEFAULT_LAMBDA,
) -> tuple[list[float], list[float]]:
    """Propagate GAE over action tokens while skipping observation spans."""
    size = len(values)
    advantages, returns = [0.0] * size, [0.0] * size
    last_gae = next_value = 0.0
    for index in reversed(range(size)):
        if not action_mask[index]:
            continue
        delta = rewards[index] + gamma * next_value - values[index]
        last_gae = delta + gamma * lambd * last_gae
        advantages[index], returns[index], next_value = last_gae, last_gae + values[index], values[index]
    return advantages, returns
