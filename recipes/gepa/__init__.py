"""GEPA, reflective prompt evolution (arXiv:2507.19457), as a Reef harness recipe: one file for each service.

- ``recipe`` — ``GEPARecipe``: the class of each part of a GEPA iteration. A deployment selects it as
  ``recipes.gepa.recipe:GEPARecipe``.
- ``jobs`` — control: ``MinibatchJobData``, one job is one minibatch.
- ``algorithm`` — the training service: ``GEPA``, the method whose ``run`` selects a parent, reflects, and accepts a
  child on the minibatch; and ``archive_for_job``, the archive update at the start of the next job. A deployment
  of the base harness recipe names the method as ``evolution.method: recipes.gepa:GEPA``.
- ``evaluation`` — evaluation: ``ValidationMeanPolicy``, the validation pass that keeps a child by its mean score.
- ``feedback`` — the examples and the ``Feedback`` plugin that reflection reads; ``archive`` — the candidates and
  the Pareto fronts; ``reflection`` — the upstream prompt; ``components`` — the tree's evolvable texts.
"""

from recipes.gepa.algorithm import GEPA, GEPASettings
from recipes.gepa.evaluation import ValidationMeanPolicy
from recipes.gepa.feedback import Feedback, ScoreFeedback
from recipes.gepa.jobs import MinibatchJobData
from recipes.gepa.recipe import GEPARecipe

__all__ = [
    "GEPA",
    "Feedback",
    "GEPARecipe",
    "GEPASettings",
    "MinibatchJobData",
    "ScoreFeedback",
    "ValidationMeanPolicy",
]
