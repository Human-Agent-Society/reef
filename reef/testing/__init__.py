"""Tools for a recipe's tests: run the recipe on calls and reports that a test makes, with no server, model or GPU.

- ``pipeline`` — ``OfflinePipeline``: the recipe's pipeline for one scenario, in memory. A test loads it from a
  deployment file (``OfflinePipeline.from_deployment``) or from a recipe, makes calls and reports, and reads the
  samples, the next job and the objective's result for that job (``OfflineJob``).

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) shows a test that uses it.
"""

from reef.testing.pipeline import OfflineJob, OfflinePipeline

__all__ = ["OfflineJob", "OfflinePipeline"]
