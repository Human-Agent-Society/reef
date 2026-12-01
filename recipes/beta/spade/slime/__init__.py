"""SPADE's Slime objective: task jobs that center the plays by SPADE's rule and carry the Designer's replies.

Slime resolves this package by the reference that the deployment names as its task objective
(``recipe.config.job_parameters.objective``). It imports no torch, Ray or Slime, so a process without the GPU stack
resolves it too.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.train.slime_backend.group_advantages import GroupAdvantageRule
from reef.train.slime_backend.objectives import SlimeObjective
from reef.train.slime_backend.signals import TrainingSignal
from reef.train.types import JobData

#: SPADE's per-game z-score of the plays: the population deviation (``np.std``) plus 1e-8 (``game_utils.py``).
SPADE_ADVANTAGE_RULE = GroupAdvantageRule(divide_by_std=True, std="population", epsilon=1e-8)


class SpadeObjective(SlimeObjective):
    """A SPADE task job: Slime's own loop over the generation's tasks, with the Designer's delayed replies.

    Slime rolls each task out and trains its loss, as for ``slime_dataset``. The plays of each task center by SPADE's
    rule, and the job data's delayed samples, the Designer replies of an earlier generation with the advantages that
    the generator gave them, train in the job's first optimizer step.
    """

    name = "spade"
    loss_family = "slime"
    advantage_rule = SPADE_ADVANTAGE_RULE
    carries_samples = True

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        raise RuntimeError("a SPADE task job trains on Slime's own rollouts; Reef prepares no training signal for it")


__all__ = ["SPADE_ADVANTAGE_RULE", "SpadeObjective"]
