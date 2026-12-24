"""Recipes as directories that Reef runs in rounds (RFC #2370).

A recipe directory holds ``recipe.yml`` (format ``reef.recipe/1``), ``environment/Dockerfile``, a ``src/`` script
that each round runs and an optional ``tests/`` script that decides which candidate of the round serves.

- ``manifest``: ``RecipeManifest`` and ``read_recipe_manifest``, which read and check ``recipe.yml``.
- ``report_schema``: ``read_report_schema`` and ``check_report_body``, the JSON Schema of client reports that
  ``report`` names, and the check of a report against it.
- ``round_task``: ``RoundContext`` and ``write_round_task``, which write the Harbor task of one round.
- ``round_values``: ``RoundCheckResult`` (what the tests of a round decided) and ``RoundSummary`` (what a decided
  round led to), the values that cross the round queue, with the standard library alone.
- ``round_result``: ``read_round_check``, which reads that decision from the round's Harbor trial.

Control and the round runner both read these values. Nothing here runs a trial or calls a service.
"""
