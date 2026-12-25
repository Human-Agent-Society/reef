"""How a harness job evaluates its candidate: the tasks, the scorer, the runs and the publication policy.

The parameters of a job choose its method alone, so ``HarnessJobSettings.of_parameters`` gives every job the policy
``none``. ``HarnessAlgorithm.check_job_settings`` reads the evaluation of a job.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.config import Settings, config_option
from reef.evaluation.harness.policy import POLICIES, STATISTICS


@dataclass(frozen=True)
class EvaluationSettings(Settings):
    """The evaluation of a harness job.

    Values: ``tasks`` are instructions, or task directories for an adapter whose command takes one; at least one is
    required unless ``policy`` is ``none``. ``scorer`` is a plugin setting (a ``package.module:Class`` reference, or a
    mapping with ``module`` and ``config``); the harness training component requires a scorer unless
    ``policy`` is ``none``. ``policy`` is one of ``POLICIES`` and ``statistic`` one of
    ``STATISTICS``. ``min_scored_share`` is from 0 to 1. ``min_margin`` ≥ 0, ``floor_score`` > 0 and
    ``task_timeout_s`` > 0 are finite numbers, and ``repeats`` ≥ 1.
    Purpose: ``HarnessJobSettings`` holds it, and the harness training component
    builds the evaluator and the publication policy from it.
    """

    tasks: tuple[str, ...] = config_option(
        (),
        help=("The evaluation tasks: instructions, or task directories for an adapter that takes a task directory."),
    )
    scorer: str | Mapping[str, Any] | None = config_option(
        None, help="The TaskScorer that scores each run. Required unless policy is none."
    )
    policy: str = config_option(
        "compare",
        help=(
            "The publication policy: compare (the candidate against the current tree), floor (the "
            "candidate alone against floor-score) or none (no evaluation)."
        ),
    )
    statistic: str = config_option("wins", help="What compare compares: wins (pairwise) or mean.")
    min_margin: float = config_option(
        0.0,
        help=(
            "The margin a compare candidate must exceed: wins minus losses, or the mean score "
            "difference. It is at least 0."
        ),
    )
    floor_score: float = config_option(1.0, help="The score every floor run must reach. It must be positive.")
    min_scored_share: float = config_option(
        0.0,
        help=(
            "The least share of runs that must have a score, from 0 to 1: of each task's runs for floor, and of "
            "the task pairings for compare. Below it, the candidate is not kept. 0 sets no limit. "
            "A job whose policy class is no floor or compare policy fails its check with a share above 0."
        ),
    )
    repeats: int = config_option(1, help="The runs per task and tree.")
    task_timeout_s: float = config_option(600.0, help="The seconds one task run may take.")
    forbid_residue: bool = config_option(False, help="Score a run that leaves files behind 0.")

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"evaluation.policy must be one of {', '.join(POLICIES)}")
        if self.policy != "none" and not self.tasks:
            raise ValueError("evaluation needs tasks unless its policy is none")
        if self.statistic not in STATISTICS:
            raise ValueError(f"evaluation.statistic must be one of {', '.join(STATISTICS)}")
        for label, number in (
            ("min_margin", self.min_margin),
            ("floor_score", self.floor_score),
            ("min_scored_share", self.min_scored_share),
            ("task_timeout_s", self.task_timeout_s),
        ):
            if not math.isfinite(number):
                raise ValueError(f"evaluation.{label} must be a finite number")
        if self.min_margin < 0:
            raise ValueError("evaluation.min_margin must be at least 0")
        if self.floor_score <= 0:
            raise ValueError("evaluation.floor_score must be positive")
        if not 0 <= self.min_scored_share <= 1:
            raise ValueError("evaluation.min_scored_share must be from 0 to 1")
        if self.repeats < 1:
            raise ValueError("evaluation.repeats must be at least 1")
        if self.task_timeout_s <= 0:
            raise ValueError("evaluation.task_timeout_s must be positive")


__all__ = ["EvaluationSettings"]
