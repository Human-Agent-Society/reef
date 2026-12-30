"""The built-in algorithms of the Tinker backend: ``importance_sampling`` and ``sft``.

``sft`` is Tinker's ``cross_entropy``. :class:`ScoreCenteredLoss` is no algorithm: a
component with score centering trains an ``importance_sampling`` algorithm with it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from reef.train.tinker_backend.objectives.base import MatrixInput, TinkerAlgorithm, TokenRow
from reef.train.tinker_backend.settings import ScoreCentering

#: The sampler log probability of an untrained position's head; its probability is zero in float32.
UNTRAINED_LOGPROB = -1.0e4


class ImportanceSamplingLoss(TinkerAlgorithm):
    """The trajectory advantage on every response token the loss mask selects."""

    name = "importance_sampling"
    loss_fn = "importance_sampling"

    def check_kl_coef(self, kl_coef: float) -> None:
        if kl_coef:
            raise ValueError("importance_sampling does not implement a KL penalty; set kl-coef to 0")

    def inputs(
        self, rows: Sequence[TokenRow], base_logprobs: Sequence[Sequence[float]], *, kl_coef: float
    ) -> list[dict[str, list[Any] | MatrixInput]]:
        return [row.inputs([row.advantage * mask for mask in row.mask]) for row in rows]


class ScoreCenteredLoss(TinkerAlgorithm):
    """``importance_sampling``'s advantages on Spindle's ``cispo`` loss with score centering (arXiv:2609.20807).

    ``cispo`` weights each sampled token's score by ``clamp(p / q, weight_low, weight_high)`` instead of the full
    ratio, and score centering adds, at each trained token, the term that removes that weight's drift toward the
    sampler ``q``; Spindle computes it from the sampler's top-k at the token (``sampler_topk_token_ids`` and
    ``sampler_topk_logprobs``). Under the full ratio the term is zero, so it needs the clipped weight. Each row
    carries ``settings.top_k`` or more sampler log probabilities at every trained token; the first
    ``settings.top_k`` train.
    """

    loss_fn = "cispo"

    def __init__(self, settings: ScoreCentering) -> None:
        self.settings = settings

    @property
    def loss_fn_config(self) -> Mapping[str, float]:
        return {
            "score_centering": 1.0,
            "score_centering_min_tail_mass": self.settings.min_tail_mass,
            "clip_low_threshold": self.settings.weight_low,
            "clip_high_threshold": self.settings.weight_high,
        }

    @property
    def sampler_topk(self) -> int:
        return self.settings.top_k

    def check_kl_coef(self, kl_coef: float) -> None:
        if kl_coef:
            raise ValueError("score-centered cispo does not implement a KL penalty; set kl-coef to 0")

    def inputs(
        self, rows: Sequence[TokenRow], base_logprobs: Sequence[Sequence[float]], *, kl_coef: float
    ) -> list[dict[str, list[Any] | MatrixInput]]:
        width = self.settings.top_k
        result: list[dict[str, list[Any] | MatrixInput]] = []
        for row in rows:
            padding = len(row.tokens) - len(row.mask) - 1
            ids: list[tuple[float, ...]] = [(0,) * width] * padding
            logprobs: list[tuple[float, ...]] = [(UNTRAINED_LOGPROB,) * width] * padding
            for trained, row_ids, row_logprobs in zip(row.mask, row.topk_indices, row.topk_log_probs, strict=True):
                if not trained:
                    ids.append((0,) * width)
                    logprobs.append((UNTRAINED_LOGPROB,) * width)
                elif len(row_ids) < width:
                    raise ValueError(
                        f"score centering reads {width} sampler log probabilities per trained token; a row has "
                        f"{len(row_ids)}"
                    )
                else:
                    ids.append(tuple(row_ids[:width]))
                    logprobs.append(tuple(row_logprobs[:width]))
            result.append(
                {
                    **row.inputs([row.advantage * mask for mask in row.mask]),
                    "weights": [0.0] * padding + [float(mask) for mask in row.mask],
                    "sampler_topk_token_ids": MatrixInput(tuple(ids), "int64"),
                    "sampler_topk_logprobs": MatrixInput(tuple(logprobs), "float32"),
                }
            )
        return result


class CrossEntropyLoss(TinkerAlgorithm):
    """Supervised fine-tuning: Tinker's ``cross_entropy`` on every response token the loss mask selects."""

    name = "sft"
    loss_fn = "cross_entropy"
    uses_rollout_log_probs = False
    uses_advantages = False
    # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
    supports_multiple_epochs = True

    def check_kl_coef(self, kl_coef: float) -> None:
        if kl_coef:
            raise ValueError("sft trains no KL penalty; set kl-coef to 0")

    def inputs(
        self, rows: Sequence[TokenRow], base_logprobs: Sequence[Sequence[float]], *, kl_coef: float
    ) -> list[dict[str, list[Any] | MatrixInput]]:
        # Position i predicts token i+1; prompt positions weigh 0.
        return [
            {
                "target_tokens": list(row.tokens[1:]),
                "weights": [0.0] * (len(row.tokens) - len(row.mask) - 1) + [float(mask) for mask in row.mask],
            }
            for row in rows
        ]
