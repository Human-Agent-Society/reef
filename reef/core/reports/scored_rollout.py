"""Score-only report contracts."""

from dataclasses import dataclass

from reef.protocol.reports import Report

__all__ = ["ScoredRolloutReport"]


@dataclass(frozen=True)
class ScoredRolloutReport(Report):
    """One rollout carrying a finite numeric score."""

    score: float
