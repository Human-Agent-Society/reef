"""CPU-only configuration for the training components on Tinker-compatible services."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.config import config_option


@dataclass(frozen=True)
class TinkerServiceSettings:
    """The ``training.options`` that every training component on a Tinker-compatible service reads.

    Values: ``state_dir`` and ``api_key_env`` are non-empty; ``batch_size`` is positive; ``learning_rate`` is finite
    and positive and ``kl_coef`` finite and non-negative, the defaults of each job's parameters
    (``TinkerJobParameters``); ``base_url`` is an http(s) URL or None for hosted Tinker; ``inference_timeout_s`` is
    positive and ``train_timeout_s`` positive or None; ``chat_template_kwargs`` is None or an object. Purpose: the base of ``TinkerSettings`` and
    ``SpindleFullSettings``; the components, their SDK client and their sampler read these fields.
    """

    state_dir: str = config_option(help="Persistent local directory for Tinker checkpoint manifests.")
    learning_rate: float = config_option(1e-4, help="Adam learning rate.")
    kl_coef: float = config_option(0.0, help="Frozen-base KL coefficient for loss adapters that support it.")
    batch_size: int = config_option(
        1, help="Rollouts per optimizer step; the component cuts each job's data into steps of this size."
    )
    api_key_env: str = config_option("TINKER_API_KEY", help="Environment variable containing the Tinker API key.")
    base_url: str | None = config_option(
        None,
        help=(
            "Base URL of the Tinker-compatible service that trains and holds the checkpoints, such as a Spindle "
            "deployment; unset is Thinking Machines' hosted Tinker."
        ),
    )
    project_id: str | None = config_option(None, help="Optional Tinker project ID.")
    inference_timeout_s: float = config_option(
        300.0, help="Seconds that one sample may take: a request's, and a task job's rollout sampling."
    )
    train_timeout_s: float | None = config_option(
        None, help="Seconds that one training call to Tinker may take; unset waits as long as the SDK does."
    )
    chat_template_kwargs: Mapping[str, Any] | None = config_option(
        None,
        help=(
            "Chat template arguments with which the component renders a recorded trajectory, such as "
            "{enable_thinking: false}; set the serving engine's chat_template_kwargs to the same value."
        ),
    )

    def __post_init__(self) -> None:
        if not self.state_dir.strip() or not self.api_key_env.strip():
            raise ValueError("Tinker requires non-empty state_dir and api_key_env")
        if self.base_url is not None and not self.base_url.startswith(("https://", "http://")):
            raise ValueError("Tinker base_url must be an http(s) URL")
        if self.batch_size <= 0:
            raise ValueError("Tinker batch_size must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Tinker learning_rate must be finite and positive")
        if not math.isfinite(self.kl_coef) or self.kl_coef < 0:
            raise ValueError("Tinker kl_coef must be finite and non-negative")
        if self.inference_timeout_s <= 0 or (self.train_timeout_s is not None and self.train_timeout_s <= 0):
            raise ValueError("Tinker timeouts must be positive")
        if self.chat_template_kwargs is not None and not isinstance(self.chat_template_kwargs, Mapping):
            raise ValueError("Tinker chat_template_kwargs must be an object")


@dataclass(frozen=True)
class TinkerSettings(TinkerServiceSettings):
    """The ``training.options`` of the Tinker training component, which trains a LoRA.

    Values: those of ``TinkerServiceSettings``; ``lora_rank`` is positive and ``seed`` an int or None. Purpose:
    ``TinkerDeployment.service_settings`` parses it from a deployment; the component, its SDK client and its sampler read it, and
    ``TinkerDeployment.trainer_serving_config`` derives Tinker serving from it.
    """

    lora_rank: int = config_option(32, help="Rank of the remote LoRA adapter.")
    seed: int | None = config_option(
        0, help="Initial adapter seed; null lets the service choose (Spindle's multi-LoRA trainer refuses a seed)."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.lora_rank <= 0:
            raise ValueError("Tinker lora_rank must be positive")


@dataclass(frozen=True)
class ScoreCentering:
    """Score centering (arXiv:2609.20807) on Spindle's ``cispo`` loss, for the policy-gradient jobs of a component.

    Values: ``top_k`` is a positive int, the sampler's head width that every trained token carries;
    ``min_tail_mass`` is in (0, 1), the floor of the sampler's and the trainer's tail masses; ``weight_low`` and
    ``weight_high`` are finite with ``0 <= weight_low <= weight_high`` and ``weight_high > 0``, the bounds of the
    token weight ``clamp(p / q, weight_low, weight_high)``. ``weight_low == weight_high == 1`` is REINFORCE.
    Purpose: ``SpindleFullSettings.score_centering_settings`` makes it; ``ScoreCenteredLoss`` trains with it and
    the component's task rollouts record ``top_k`` sampler log probabilities per sampled token.
    """

    top_k: int
    min_tail_mass: float
    weight_low: float
    weight_high: float

    def __post_init__(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k <= 0:
            raise ValueError("score centering top_k must be a positive int")
        if not 0 < self.min_tail_mass < 1:
            raise ValueError("score centering min_tail_mass must be in (0, 1)")
        if (
            not math.isfinite(self.weight_low)
            or not math.isfinite(self.weight_high)
            or not 0 <= self.weight_low <= self.weight_high
            or self.weight_high <= 0
        ):
            raise ValueError("score centering weights need finite bounds with 0 <= low <= high and high > 0")
