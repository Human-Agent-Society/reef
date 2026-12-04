"""Reefine (beta): harness refinement from a user's training requests.

The parts, by the Reef service that runs each:

``recipe``
    ``ReefineRecipe``: one class for each service. The report, the samples,
    the jobs and the publication policy are Reef's classes; the method is
    Reefine's. It also holds the defaults: the seed, the floor evaluation on
    the health task, an agent that runs unless ``evolution.agent`` is null,
    and one job per request (``training_mode: manual``). It holds
    configuration only.
``algorithm`` (training)
    ``ReefineMethod``: a job with a request answers it, a job without one
    learns one skill from its traces.
``answer`` (training)
    The text answer: the served model writes the design and the files, and
    reviews them. Its prompts are the templates in ``prompts/``, and each
    adapter's facts are in ``harness_facts/``.
``agent`` (training)
    The agent answer: a pi session changes the job's ``harness/``, checks
    and tries the change, and stops. ``agent_gateway`` and ``trial`` serve
    it, and ``multimodal`` relays the provider calls of the harness and its
    trials.
``scorer`` (evaluation)
    ``AnswerScorer``, the health task's scorer.

The example serve config (``examples/configs/serve.yaml``) supplies the health task; a deployment with
tasks of its own also supplies its own ``evolution.evaluation.scorer``.
"""

from __future__ import annotations

from recipes.beta.reefine.algorithm import ReefineMethod
from recipes.beta.reefine.recipe import ReefineRecipe
from recipes.beta.reefine.scorer import AnswerScorer

__all__ = ["AnswerScorer", "ReefineMethod", "ReefineRecipe"]
