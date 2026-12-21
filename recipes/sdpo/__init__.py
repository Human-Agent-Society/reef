"""SDPO (arXiv:2601.20802): the recipe directory ``recipe/``, its example, and the classes of the example's recipe file.

``recipe/`` runs the method in rounds (``reef recipe run``): its script picks each complete step and writes each
attempt's teacher request itself. The SciKnowEval example's recipe file names Reef's ``WeightTrainingRecipe`` with
the classes of this package, one file for each service that runs a part:

- ``report`` — control: ``GridRolloutReport``, one rollout's score, its place in the step's grid, and the
  environment's feedback.
- ``samples`` — the samples service: ``GridSamples`` makes each rollout one sample and holds a step until its grid is
  complete (``GridGrouping``); ``GridSettings`` is the grid.
- ``jobs`` — control: ``SiblingDemonstrationJobData`` makes the data of one job from one complete step, with a
  correct sibling's reply as each teacher's demonstration.

Each job trains the built-in ``sdpo`` algorithm of the Slime backend (``reef.train.slime_backend.objectives.sdpo``).
"""
