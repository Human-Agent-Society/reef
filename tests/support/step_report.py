"""A report that names the place of a scored rollout in its step."""

from __future__ import annotations

from dataclasses import dataclass

from reef.core.reports.scored_rollout import ScoredRolloutReport


@dataclass(frozen=True)
class StepReport(ScoredRolloutReport):
    """One rollout's score and its place in its step."""

    score: float
    step: int
    group: int
    rollout: int
