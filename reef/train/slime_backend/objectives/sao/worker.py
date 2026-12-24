"""GPU workers: SAO's two worker functions, the advantages from the critic's values and the per-token policy loss.

``SaoAlgorithm`` names the two functions, in ``token_advantages`` and ``token_loss``, and each Megatron worker
imports them when it starts. A worker holds the
actor or the critic. ``SaoAlgorithm.train`` calls the critic's workers first, then the actor's.

- ``sao_advantages`` runs on the workers of both models, once before a model trains a rollout. It reads the
  critic's value at each response token and the reward of each sample, and gives each action token an advantage
  and a return (skip-observation GAE). The critic's update moves its values toward the returns, with Slime's
  value loss. The actor's update puts the advantages into the policy loss.
- ``sao_loss`` runs on the actor's workers, for each micro-batch of each optimizer step. It is the per-token
  term of Slime's policy loss: the log-probability of the token, times its advantage, times the importance
  ratio when the ratio is inside the trust region, and zero outside it. The ratio compares the trained weights
  with the weights before the rollout's first optimizer step, not with the weights that sampled the rollout:
  a report holds no log-probabilities.

The response span of a sample holds two kinds of tokens. An action token is a token that the model generated
(action mask 1). An observation token is a token between two replies that the environment gave, such as a tool
result (action mask 0). Only action tokens get an advantage and train.

The two models call ``sao_advantages`` with their own arguments. The critic's lambda is ``--sao-critic-lambda``
(1 by default: Monte-Carlo returns). The actor's lambda is ``--lambd``, or the length-adaptive lambda
(``SaoAlgorithm.configure_critic_args``).

CPU parity tests compare these functions with an independent pure-Python oracle
(``tests/support/reference_algorithms/sao.py``).
"""

from __future__ import annotations

from argparse import Namespace
from typing import Any

import torch


@torch.compile(dynamic=True)
def compute_sao_loss(
    ppo_kl: torch.Tensor,
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    eps_clip_high: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SAO policy loss (arXiv:2607.07508, Eqs. 1-3).

    ``ppo_kl = logπold − logπθ`` at each token, where ``πold`` is the policy before the rollout's first optimizer
    step: the actor computes ``logπold`` in a forward pass before it trains. So
    ``ratio = exp(−ppo_kl) = exp(logπθ − logπold)`` is the DIS ratio ``r_t`` of Eq. 2. The double-sided
    calibration ``f(r_t; ε_l, ε_h)`` (Eq. 3) keeps the ratio strictly inside ``(1 − ε_l, 1 + ε_h)`` and hard-masks
    everything else to zero — a token outside the trust region contributes no
    policy gradient. ``f`` is applied under stop-gradient, so the surrogate
    ``−sg(f(r_t))·Â_t·logπθ`` yields the exact SAO gradient
    ``sg(f(r_t))·Â_t·∇logπθ`` (Eq. 1) on descent.

    Bounds follow the same delta-from-1 convention as Slime's
    ``compute_policy_loss``: the lower bound is ``1 − eps_clip`` and the upper
    bound is ``1 + eps_clip_high``. Both are strict and covered by an
    independent pure-Python parity oracle. Returns ``(pg_losses, clipfrac)``,
    where ``clipfrac`` is the per-token masked indicator.
    """
    # 1. The importance ratio r_t of each token: its probability under the trained weights over its probability
    #    under the old policy.
    ratio = (-ppo_kl).exp()

    # 2. The trust region: a token whose ratio is strictly inside (1 − eps_clip, 1 + eps_clip_high) keeps its
    #    ratio as its weight. A token outside gets the weight 0. The weight carries no gradient.
    keep = (ratio > 1.0 - eps_clip) & (ratio < 1.0 + eps_clip_high)
    calibration = torch.where(keep, ratio, torch.zeros_like(ratio)).detach()

    # 3. The loss of each token: −weight · advantage · log-probability. Its gradient moves the policy toward
    #    the tokens with a positive advantage.
    pg_losses = -calibration * advantages * log_probs
    clipfrac = (~keep).float()
    return pg_losses, clipfrac


def sao_loss(
    args: Namespace,
    ppo_kl: torch.Tensor,
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each optimizer step of the actor: the per-token term of Slime's policy loss (``compute_sao_loss``).

    Slime's ``policy_loss_function`` calls the hook with the tokens of one micro-batch: ``ppo_kl``, the
    log-probabilities under the trained weights, and the advantages that ``sao_advantages`` made. The bounds of
    the trust region are Slime's ``--eps-clip`` and ``--eps-clip-high``. Slime reduces the first result to the
    policy loss of the micro-batch, and reports the second as ``pg_clipfrac``.
    """
    return compute_sao_loss(ppo_kl, log_probs, advantages, args.eps_clip, args.eps_clip_high)


def get_skip_observation_advantages_and_returns(
    total_len: int,
    response_len: int,
    values: torch.Tensor,
    reward: float,
    action_mask: torch.Tensor,
    gamma: float,
    lambd: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Skip-observation token-level GAE for SAO (arXiv:2607.07508, Eqs. 4-5), for one sample.

    ``action_mask[t] == 1`` marks a model-generated (action) token; ``0`` marks
    an environment/observation token. The TD recurrence runs over action tokens
    only, so the residual for the last token of an action bridges directly to
    the first token of the *next* action, skipping the observation span between
    them. The value model is therefore never regressed against an environment
    state it did not produce. CPU parity tests compare this tensor
    transcription against an independent pure-Python oracle.

    The scalar rollout ``reward`` lands on the last action token of the *full*
    response, placed after the context-parallel all-gather so it is not lost or
    duplicated when a rank holds only a slice. ``advantages``/``returns`` are
    zero on observation tokens (never trained), and ``returns = advantages +
    values`` on action tokens.
    """
    from megatron.core import mpu

    # 1. With context parallelism a rank holds a slice of the response: gather the values and the action mask
    #    of the whole response.
    cp_size = mpu.get_context_parallel_world_size()
    if cp_size > 1:
        from slime.backends.megatron_utils.cp_utils import all_gather_with_cp

        full_values = all_gather_with_cp(values, total_len, response_len)
        # Slime's gather creates a differentiable destination. Integer masks
        # cannot require gradients; gather exact 0/1 floats and detach them.
        full_action_mask = all_gather_with_cp(action_mask.float(), total_len, response_len).detach()
    else:
        full_values = values
        full_action_mask = action_mask

    # 2. Vectorized skip-observation GAE with zero host synchronizations (no nonzero, .item(), or Python loop).
    if response_len == 0:
        advantages = torch.zeros_like(full_values)
        returns = torch.zeros_like(full_values)
    else:
        values_64 = full_values.to(dtype=torch.float64)
        is_action = full_action_mask != 0
        zero = values_64.new_zeros(())
        one = values_64.new_ones(())

        # Suffix scan for the nearest action token at or after each position, then shift left for strictly after.
        has_at_or_after = is_action
        val_at_or_after = torch.where(is_action, values_64, zero)
        offset = 1
        while offset < response_len:
            keep_left = has_at_or_after[:-offset]
            val_at_or_after = torch.cat(
                [
                    torch.where(keep_left, val_at_or_after[:-offset], val_at_or_after[offset:]),
                    val_at_or_after[-offset:],
                ]
            )
            has_at_or_after = torch.cat([keep_left | has_at_or_after[offset:], has_at_or_after[-offset:]])
            offset *= 2

        has_after = torch.cat([has_at_or_after[1:], has_at_or_after.new_zeros(1)])
        next_value = torch.cat([val_at_or_after[1:], zero.expand(1)])
        is_last_action = is_action & ~has_after
        rewards = torch.where(is_last_action, values_64.new_full((), float(reward)), zero)
        delta = torch.where(is_action, rewards + gamma * next_value - values_64, zero)

        # Suffix scan of affine maps f_t(x) = a_t * x + b_t (identity on observation tokens).
        decay = values_64.new_full((), float(gamma * lambd))
        a = torch.where(is_action, decay, one)
        b = delta
        offset = 1
        while offset < response_len:
            b = torch.cat([b[:-offset] + a[:-offset] * b[offset:], b[-offset:]])
            a = torch.cat([a[:-offset] * a[offset:], a[-offset:]])
            offset *= 2

        advantages_64 = torch.where(is_action, b, zero)
        returns_64 = torch.where(is_action, advantages_64 + values_64, zero)
        advantages = advantages_64.to(dtype=full_values.dtype)
        returns = returns_64.to(dtype=full_values.dtype)

    # 4. With context parallelism, each rank keeps its own slice of the results.
    if cp_size > 1:
        from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

        advantages = slice_log_prob_with_cp(advantages, total_len, response_len)
        returns = slice_log_prob_with_cp(returns, total_len, response_len)

    # The advantages carry no gradient into the policy loss.
    return advantages.detach(), returns


def sao_advantages(args: Namespace, rollout_data: dict[str, Any]) -> None:
    """Before a model trains a rollout: the advantage and the return of each response token, from the critic's values.

    Slime calls the hook through ``--custom-advantage-function-path``, on the critic's workers and on the
    actor's workers. ``rollout_data`` holds the samples of the rollout with ``values``, the critic's value at
    each response token: the critic's own forward pass gives them on its workers, and the actor's workers get
    them from the critic's last update (``SaoAlgorithm.train``). The hook sets ``rollout_data["advantages"]`` and
    ``rollout_data["returns"]`` in place: one tensor for each sample, by skip-observation GAE
    (``get_skip_observation_advantages_and_returns``). ``ValueError``: the data holds no values.
    """
    values = rollout_data.get("values")
    if values is None:
        raise ValueError("sao advantage computation requires critic values in rollout_data")
    rewards = rollout_data["rewards"]
    response_lengths = rollout_data["response_lengths"]
    total_lengths = rollout_data["total_lengths"]
    action_masks = rollout_data.get("action_masks")
    if action_masks is None:
        # A rollout without an explicit action mask is a pure model
        # trajectory: every response token is an action token.
        action_masks = [torch.ones_like(value) for value in values]
    use_length_adaptive = getattr(args, "sao_length_adaptive_lambda", False)
    advantages: list[torch.Tensor] = []
    returns: list[torch.Tensor] = []
    for i in range(len(values)):
        # 1. The GAE lambda of the sample. The critic's arguments always give a fixed lambda.
        if use_length_adaptive:
            # Length-adaptive lambda (Section 4): longer responses use a
            # lambda closer to 1 (less bias). Keyed on response_lengths[i],
            # a context-parallel-independent scalar, so the value matches
            # across CP ranks (a local mask sum would not).
            length = int(response_lengths[i])
            alpha = getattr(args, "sao_lambda_alpha", 1.5)
            sample_lambda = 1.0 - 1.0 / (alpha * length) if length > 0 else 0.0
            sample_lambda = min(max(sample_lambda, 0.0), 1.0)
        else:
            sample_lambda = args.lambd

        # 2. The advantages and the returns of the sample's action tokens, from the critic's values and the
        #    sample's reward.
        adv_i, ret_i = get_skip_observation_advantages_and_returns(
            total_lengths[i],
            response_lengths[i],
            values[i],
            float(rewards[i]),
            action_masks[i],
            args.gamma,
            sample_lambda,
        )
        advantages.append(adv_i)
        returns.append(ret_i)
    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns
