"""Structural validity of one tokenized policy row.

The training backend validates these fields before executing an update.
A violation is a training data error, not a reason to silently discard a report.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real


def plain_ints(values: Sequence[int], allowed: tuple[int, ...] | None = None) -> bool:
    """Whether every value of ``values`` is an ``int`` itself, not a ``bool`` or another subclass, and one of
    ``allowed`` when that is given, else not negative. An empty sequence has none that is not.

    A row has thousands of values, and a check of each in Python costs more than the rest of a job's preparation.
    The type set and membership checks run in built-ins without a Python call for each value.
    The values come from JSON, so the annotation does not say what they are. False says only that they are not all
    plain: the caller then checks each, with its own rule."""
    if not values:
        return True
    if set(map(type, values)) != {int}:
        return False
    if allowed is not None:
        # Hash only the small trusted vocabulary. Stop on the first invalid mask value.
        return set(allowed).issuperset(values)
    return min(values) >= 0


def finite_floats(values: Sequence[float]) -> bool:
    """Whether every value of ``values`` is a ``float`` itself and finite; see ``plain_ints`` for why and for what
    False means."""
    return set(map(type, values)) <= {float} and all(map(math.isfinite, values))


def policy_row_violation(
    tokens: Sequence[int],
    loss_mask: Sequence[int],
    rollout_log_probs: Sequence[float] | None,
    *,
    action_mask: Sequence[int] | None = None,
) -> str | None:
    """Describe why a policy row is untrainable, or ``None`` when it is valid.

    ``rollout_log_probs=None`` skips the length and value checks for loss
    families that accept rows without a behaviour proxy (a supervised
    objective).
    ``action_mask=None`` skips the action-alignment checks.
    """
    response_length = len(loss_mask)
    if response_length == 0:
        return "has an empty loss_mask; the inference harness must return response training tensors"
    if len(tokens) <= response_length:
        return f"tokens must contain at least one prompt token plus {response_length} response tokens"
    # Truthiness (not sum) so a malformed mask value falls through to the
    # 0/1 value check below instead of failing here with a TypeError.
    if not any(loss_mask):
        return "loss_mask must select at least one response token"
    if not plain_ints(loss_mask, (0, 1)) and any(
        value not in (0, 1) or isinstance(value, bool) for value in loss_mask
    ):
        return "loss_mask must contain only 0 or 1"
    if action_mask is not None:
        if len(action_mask) != response_length:
            return f"action_mask length {len(action_mask)} does not match response length {response_length}"
        if not any(action_mask):
            return "action_mask must select at least one action token"
        # Every trained token must be an action token: a method that only
        # propagates advantage over actions would otherwise train a token
        # marked observation with no advantage signal behind it.
        if any(loss and not action for loss, action in zip(loss_mask, action_mask, strict=True)):
            return "trains a token that is not an action token"
    if rollout_log_probs is not None:
        if len(rollout_log_probs) != response_length:
            return (
                f"rollout_log_probs length {len(rollout_log_probs)} does not match response length {response_length}"
            )
        if not finite_floats(rollout_log_probs) and any(
            not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value)
            for value in rollout_log_probs
        ):
            return "rollout_log_probs must contain finite numbers"
    return None
