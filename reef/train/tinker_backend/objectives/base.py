"""The base class of the Tinker backend's algorithms, each of which is its own loss.

Tinker computes the loss on its side: ``forward_backward`` takes the name of a
Tinker built-in loss function and, per sample, the ``loss_fn_inputs`` that
function reads. A :class:`TinkerAlgorithm` therefore names the built-in ``loss_fn``
it trains with and shapes those inputs from Reef's captured rows
(:class:`TokenRow`). An algorithm may also compute the loss on the Reef host
through :class:`TinkerCustomLoss`.

``reef.train.tinker_backend.objectives.losses`` holds the built-in algorithms, and
``reef.train.tinker_backend.objectives`` resolves a job's algorithm by name.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from reef.protocol.samples import TrajectorySample
from reef.train.objectives import WeightAlgorithm
from reef.train.types.rows import plain_ints, policy_row_violation


@dataclass(frozen=True)
class TokenRow:
    """One trajectory's training row on Tinker.

    ``tokens`` is the prompt and the response, ``mask`` has one 0/1 entry per
    response token, and ``logprobs`` one rollout log probability per response
    token, or is empty: for a loss that reads none (``TinkerAlgorithm.uses_rollout_log_probs``), and for a
    rendered trajectory, whose log probabilities the client computes with the weights of the job's start before
    it trains the row (``TinkerSDKClient.train``).
    ``advantage`` is finite; a loss without advantages ignores it.
    ``topk_indices`` and ``topk_log_probs`` are both empty, for a loss that
    reads no sampler head (``TinkerAlgorithm.sampler_topk`` 0), or hold one row per
    response token: the sampler's most likely token IDs and their log
    probabilities, rows of equal length at each token (empty at an untrained one).
    """

    tokens: tuple[int, ...]
    mask: tuple[int, ...]
    logprobs: tuple[float, ...]
    advantage: float
    topk_indices: tuple[tuple[int, ...], ...] = ()
    topk_log_probs: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        violation = policy_row_violation(self.tokens, self.mask, self.logprobs or None)
        if violation:
            raise ValueError(f"invalid Tinker training row: {violation}")
        if not plain_ints(self.tokens) and any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in self.tokens
        ):
            raise ValueError("Tinker tokens must be non-negative integers")
        if not math.isfinite(self.advantage):
            raise ValueError("Tinker advantages must be finite")
        if (self.topk_indices or self.topk_log_probs) and not (
            len(self.topk_indices) == len(self.topk_log_probs) == len(self.mask)
            and all(
                len(ids) == len(values) for ids, values in zip(self.topk_indices, self.topk_log_probs, strict=True)
            )
        ):
            raise ValueError("invalid Tinker training row: the sampler's top-k needs one row pair per response token")

    @classmethod
    def from_item(
        cls, item: TrajectorySample, advantage: float, *, rollout_log_probs: bool = True, sampler_topk: int = 0
    ) -> TokenRow:
        """The row of ``item``; with ``rollout_log_probs``, the row carries the item's rollout log probabilities, one
        per response token, or none for the client to compute; a positive ``sampler_topk`` requires the sampler's
        top-k rows of every response token, which the row carries."""
        training = item.training
        logprobs = tuple(training.get("rollout_log_probs", ())) if rollout_log_probs else ()
        mask = tuple(training.get("loss_mask", ()))
        if logprobs and len(logprobs) != len(mask):
            raise ValueError("invalid Tinker training row: rollout_log_probs must have one value per response token")
        if training.get("response_length", len(mask)) != len(mask):
            raise ValueError("Tinker response_length must match the response loss mask")
        topk_indices = tuple(tuple(row) for row in training.get("topk_indices", ())) if sampler_topk else ()
        topk_log_probs = tuple(tuple(row) for row in training.get("topk_log_probs", ())) if sampler_topk else ()
        if sampler_topk and len(topk_indices) != len(mask):
            raise ValueError(
                "score centering needs the sampler's top-k log probabilities of every response token, which only the "
                "task rollouts of this component record; serving records none"
            )
        return cls(tuple(training.get("tokens", ())), mask, logprobs, advantage, topk_indices, topk_log_probs)

    def inputs(self, advantages: Sequence[float]) -> dict[str, list[Any] | MatrixInput]:
        """The ``loss_fn_inputs`` of ``importance_sampling`` for one response-token advantage each.

        The targets are the tokens after the first. ``logprobs`` and ``advantages`` hold 0 at each prompt position.
        """
        if len(advantages) != len(self.mask):
            raise ValueError("Tinker advantages must cover every response token")
        # Position i predicts token i+1; prompt positions contribute zero loss.
        padding = len(self.tokens) - len(self.mask) - 1
        return {
            "target_tokens": list(self.tokens[1:]),
            "logprobs": [0.0] * padding + list(self.logprobs),
            "advantages": [0.0] * padding + list(advantages),
        }


@dataclass(frozen=True)
class MatrixInput:
    """A two-dimensional ``loss_fn_inputs`` value, which the SDK client sends as a ``[len(rows), width]`` tensor.

    Values: ``rows`` is non-empty, of one width of at least 1, with ints for ``dtype`` ``int64`` and finite
    numbers for ``float32``. Purpose: a ``TinkerAlgorithm`` returns it among its inputs; ``TinkerSDKClient.train``
    converts it.
    """

    rows: tuple[tuple[float, ...], ...]
    dtype: Literal["int64", "float32"]

    def __post_init__(self) -> None:
        if not self.rows or len({len(row) for row in self.rows}) != 1 or not self.rows[0]:
            raise ValueError("a Tinker matrix input needs rows of one width of at least 1")
        if self.dtype == "int64" and any(not isinstance(value, int) for row in self.rows for value in row):
            raise ValueError("an int64 Tinker matrix input holds ints")
        if self.dtype == "float32" and any(not math.isfinite(value) for row in self.rows for value in row):
            raise ValueError("a float32 Tinker matrix input holds finite numbers")


class TinkerAlgorithm(WeightAlgorithm, ABC):
    """One algorithm on Tinker: what each job trains, a built-in ``loss_fn``, and the inputs it reads.

    Once for each job, ``prepare_job`` gets the job's complete data and returns what the job trains; the default
    trains every job. ``name`` is the algorithm's name: the value of a job's ``objective`` that selects it.
    ``supports_multiple_epochs`` is whether the loss stays valid when a job trains its data more
    than once, and ``rollout_unit`` is the rows that one optimizer step keeps together: ``"sample"``,
    ``"attempt"`` or ``"comparison_set"``.

    ``base_logprobs`` holds one frozen-base log probability per response token
    of each row when ``needs_base_logprobs`` is set and the KL coefficient is
    nonzero, and is empty otherwise. ``loss_fn_config`` goes with every
    ``forward_backward`` call; rows carry ``sampler_topk`` sampler log
    probabilities per response token when it is positive. ``loss_family`` is
    the name of the loss, or is empty for a loss that is no algorithm (``ScoreCenteredLoss``).

    A class with a name (``objective_name``) sets or inherits ``loss_fn``, the non-empty name of a Tinker loss. Else
    its definition raises ``TypeError``.
    """

    backend: ClassVar[str] = "tinker"
    loss_family = ""
    loss_fn: str
    needs_base_logprobs = False
    #: Whether the inputs read each row's rollout log probabilities and the trajectory advantage.
    uses_rollout_log_probs = True
    uses_advantages = True

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls.objective_name() and not getattr(cls, "loss_fn", ""):
            raise TypeError(
                f"{cls.__name__} sets no loss_fn: a named Tinker algorithm names the Tinker loss that reads its "
                'inputs, such as "importance_sampling"'
            )

    @property
    def loss_fn_config(self) -> Mapping[str, float]:
        """The ``loss_fn_config`` of the built-in ``loss_fn``; none by default."""
        return {}

    @property
    def sampler_topk(self) -> int:
        """The sampler log probabilities per response token that the inputs read; none by default."""
        return 0

    def check_kl_coef(self, kl_coef: float) -> None:
        """Raise ``ValueError`` if this family cannot train with ``kl_coef``; any coefficient is accepted by default."""
        return

    @abstractmethod
    def inputs(
        self, rows: Sequence[TokenRow], base_logprobs: Sequence[Sequence[float]], *, kl_coef: float
    ) -> list[dict[str, list[Any] | MatrixInput]]:
        """The ``loss_fn_inputs`` that ``loss_fn`` reads: one dictionary per row of ``rows``, in their order.

        The model's input is a row's tokens but the last, so a per-token value has one entry per token after the
        first: position ``i`` predicts token ``i + 1``.
        """


class TinkerCustomLoss(TinkerAlgorithm):
    """A loss family computed on the Reef host through ``forward_backward_custom``.

    Tinker runs the forward pass and hands back each sample's token log
    probabilities as torch tensors. ``loss`` combines them with the rows'
    ``loss_fn_inputs`` into one loss tensor and its metrics, and Tinker runs
    the backward pass from that tensor. This path needs torch on the Reef
    host; the built-in path does not. No built-in algorithm uses it yet.
    """

    loss_fn = "custom"

    @abstractmethod
    def loss(self, data: Sequence[Any], logprobs: Sequence[Any]) -> tuple[Any, Mapping[str, float]]:
        """The loss tensor of one optimizer step and its metrics.

        ``data`` holds the step's SDK ``Datum`` values, one per row with the row's ``inputs``. ``logprobs`` holds
        the token log probabilities of each.
        """
