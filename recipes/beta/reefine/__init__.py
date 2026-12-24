"""Reefine (beta): harness refinement from a user's training requests.

The method is Reef's built-in harness method ``reefine`` (``reef.train.harness_backend.methods.reefine``). This
package holds Reefine's control and the example's evaluation:

``recipe``
    ``ReefineRecipe``: one class for each service. The report, the samples,
    the jobs and the publication policy are Reef's classes; the method is
    the built-in ``reefine``. It also holds the defaults: the seed, the floor
    evaluation on the health task, an agent that runs unless ``harness.agent``
    is null, and one job per request (``training_mode: manual``). It holds
    configuration only.
``scorer`` (evaluation)
    ``AnswerScorer``, the health task's scorer.

The example serve config (``examples/configs/serve.yaml``) supplies the health task; a deployment with
tasks of its own also supplies its own ``evolution.evaluation.scorer``.
"""

from __future__ import annotations

from recipes.beta.reefine.recipe import ReefineRecipe
from recipes.beta.reefine.scorer import AnswerScorer

__all__ = ["AnswerScorer", "ReefineRecipe"]
