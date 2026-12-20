"""Recipes as directories that Reef runs in rounds (RFC #2370).

A recipe directory holds ``recipe.yml`` (format ``reef.recipe/1``), ``environment/Dockerfile``, a ``src/`` script
that each round runs and an optional ``tests/`` script that decides which candidate of the round serves.

- ``manifest``: ``RecipeManifest`` and ``read_recipe_manifest``, which read and check ``recipe.yml``.
- ``round_task``: ``RoundContext`` and ``write_round_task``, which write the Harbor task of one round.
- ``round_result``: ``RoundCheckResult`` and ``read_round_check``, which read the decision of a round's tests
  from its Harbor trial.

Control and the round runner both read these values. Nothing here runs a trial or calls a service.
"""
