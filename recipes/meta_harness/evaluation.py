"""Evaluation: whether a Meta-Harness job keeps its proposed tree, by the mean score on the evaluation tasks.

The evaluation scores the proposed tree and the head tree on the same tasks and repeats. The history keeps every
run, and the evaluation reuses a run that did not fail. So the head tree's scores are the scores that it was
measured at when it was a candidate, and a new tree must beat that mean, as upstream's frontier does.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from reef.evaluation.harness import ComparePolicy


class KeepHigherMean(ComparePolicy):
    """Keep a proposed tree whose mean score is above the head tree's mean score.

    Values: the fields of ``ComparePolicy``. ``statistic`` is ``mean`` unless the deployment sets
    ``evolution.evaluation.statistic``, and ``min_margin`` is the deployment's, 0 by default.
    Operations: ``decide`` is ``ComparePolicy.decide``. With ``mean`` it selects exactly when at least one pair of
    runs (one task and repeat on each tree) has no failed run, and the candidate's mean exceeds the head's by more
    than ``min_margin``. Both means are over those complete pairs only. An equal mean keeps the head tree.
    Purpose: ``MetaHarnessRecipe.evaluation`` names it. The search compares candidates of different jobs by their
    means on the same tasks (``Member.mean_score``), so the decision uses the mean too. ``Member.mean_score``
    leaves out only the failed runs of its own tree, so the two means differ when a run of either tree fails.
    """

    setting_defaults: ClassVar[Mapping[str, str]] = {"statistic": "mean"}


__all__ = ["KeepHigherMean"]
