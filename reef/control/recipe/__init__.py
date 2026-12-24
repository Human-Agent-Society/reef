"""Recipes: how records and their feedback become a new version of the weights or the harness.

A recipe is a directory (RFC #2370) that a scenario runs in rounds with ``reef recipe run``. Control imports nothing
from it.

- ``sources`` keeps the uploaded recipe directories by digest, and ``directory`` reads and checks the manifest of one
  when a run starts.
- ``rounds/`` holds the rounds of the recipe runs. ``rounds.models`` and ``rounds.store`` keep each scenario's recipe
  runs, their rounds, the state of their scripts, the fingerprint of each training request that a run filed, the
  summary of each decided round and the files that the last one carried. ``rounds.access`` checks in that store that
  the round of a round token is open, for control's round routes and for the inference service. ``rounds.training``
  reads where the training request of a round's ``train`` action stands, and the metrics of its ended job.
  ``rounds.loop`` holds ``RoundLoop``, control's loop that opens each round, queues its trial (``recipe_rounds``),
  decides it, tries a failed round again, and opens the next round when its condition holds or ends a finished run.
  ``rounds.worker`` holds ``RoundTrialWorker``, the evaluation service's worker that runs each round as a Harbor
  trial.
- ``activation`` holds ``ScenarioActivation``: a scenario's activation, which answers ``ArtifactMade`` and
  ``ArtifactEvaluated`` with ``Activate`` or ``KeepInactive`` (``reef.core.activation``). The committer and the
  evaluation results act on its answer. The built-in rules live in ``reef.evaluation``.
- ``errors`` holds the errors of recipes.

The other modules run the jobs of training requests inside control's trainers:

- ``stages`` holds ``PipelineSettings``, the samples class and the jobs class of a trainer with their configs.
- ``classic`` holds ``ClassicRecipe``: those classes through the decision interface. Control's training pipeline runs
  every trainer through it.
- ``interface`` holds the decision interface of RFC #1861: the events that control gives, the decisions that it gets
  back, and the job plan.
"""
