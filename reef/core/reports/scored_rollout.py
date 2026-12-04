"""Score-only report contracts."""

from dataclasses import dataclass

from reef.core.reports.base import Report

__all__ = ["ScoredRolloutReport"]


@dataclass(frozen=True)
class ScoredRolloutReport(Report):
    """One rollout carrying a finite numeric score."""

    score: float
