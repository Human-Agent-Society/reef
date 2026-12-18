"""Tools for the tests of code on Reef: a recipe, a recipe file of a deployment, and a serving runtime.

A test imports from the modules of this package, and production code does not. The tools start no server, model or
GPU.

- ``pipeline`` — ``OfflinePipeline``: the recipe's pipeline for one scenario, in memory. A test loads it from a
  deployment file (``OfflinePipeline.from_deployment``) or from a recipe, makes calls and reports, and reads the
  samples, the next job and the objective's result for that job (``OfflineJob``).

- ``recipes`` — ``mounted_recipe``: the recipe of a recipe file on a deployment's settings, loaded as control
  loads a mounted recipe. A deployment's test checks its recipe files with it.
- ``inference`` — ``serving_work``, ``reporting_startup`` and ``StartupReporter``: the context in which the serving
  worker calls a serving runtime, for a test of a runtime.

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) shows a test that uses it.
"""

from reef.testing.pipeline import OfflineJob, OfflinePipeline

__all__ = ["OfflineJob", "OfflinePipeline"]
