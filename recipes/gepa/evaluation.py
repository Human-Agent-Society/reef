"""GEPA's validation pass, as the publication policy of the recipe.

It is the second part of a GEPA iteration. The first part is ``GEPA.run`` (``algorithm.py``), which leaves a child
that beat its parent on the minibatch as the job's candidate. The harness training component then builds this policy
in the same job and calls it. The third part is the archive update, which the next job runs
(``algorithm.archive_for_job``).
"""

from __future__ import annotations

from types import MappingProxyType

from reef.evaluation.harness import ComparePolicy, HarnessCandidateEvaluator

#: The one statistic of GEPA's validation pass.
MEAN = "mean"


class ValidationMeanPolicy(ComparePolicy):
    """Score the candidate on every evaluation task, and keep it when its mean score is above the served tree's.

    This is GEPA's rule: the result of the search is the candidate with the highest mean validation score. The
    evaluation tasks (``evolution.evaluation.tasks``) are GEPA's validation set. The served tree's scores usually
    come from the score cache, so they are the scores it was validated with.

    Values: as ``ComparePolicy``, where ``statistic`` is always ``mean``. ``min_margin`` ≥ 0 is the margin that the
    candidate's mean must exceed; 0, the default, is GEPA's strict improvement. The constructor refuses another
    statistic with ``ValueError``: ``wins`` counts task pairings, which orders candidates in another way than the
    mean when a score is not 0 or 1, so the served tree would not be the candidate with the highest mean.
    Operations: ``evaluate`` and ``decide`` are ``ComparePolicy``'s. ``decide`` selects exactly when the evaluation
    has at least one complete pair, and the candidate's mean exceeds the served tree's by more than ``min_margin``.
    A pair is the two runs of one task and repeat; it is complete when neither run failed. Both means are over the
    complete pairs only (``mean_score``). This mean leaves a failed pair out; the archive reads a failed run as a
    zero (``algorithm.task_scores``), so the two means differ when a run fails.
    Purpose: ``GEPARecipe.evaluation`` names it. The decision selects the tree that serves. It does not select the
    candidates of the archive: the next job keeps the validation scores of a rejected candidate too
    (``Archive.settle``), so that candidate can still be a parent.
    """

    setting_defaults = MappingProxyType({"statistic": MEAN})

    def __init__(self, evaluator: HarnessCandidateEvaluator, *, statistic: str = MEAN, min_margin: float = 0.0):
        self.check_statistic(statistic)
        super().__init__(evaluator, statistic=statistic, min_margin=min_margin)

    @staticmethod
    def check_statistic(statistic: str) -> None:
        """Raise ``ValueError`` unless ``statistic`` is ``mean``."""
        if statistic != MEAN:
            raise ValueError(
                f"GEPA keeps a candidate by its mean validation score: evolution.evaluation.statistic must be "
                f"{MEAN}, not {statistic}. Remove the key; for another rule, use "
                "reef.control.recipe.harness:HarnessEvolutionRecipe with evolution.method: recipes.gepa:GEPA"
            )


__all__ = ["ValidationMeanPolicy"]
