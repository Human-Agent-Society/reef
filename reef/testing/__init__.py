"""Tools for the tests of code on Reef: a recipe, a recipe file of a deployment, and a Slime save root.

A test imports from the modules of this package, and production code does not. The tools start no server, model or
GPU. Each tool is a whole operation for a test, such as "load this recipe file". A name of another module is not a
tool: the package lists none.

- ``pipeline`` — ``OfflinePipeline``: the recipe's pipeline for one scenario, in memory. A test loads it from a
  deployment file (``OfflinePipeline.from_deployment``) or from a recipe, makes calls and reports, and reads the
  samples, the next job and the objective's result for that job (``OfflineJob``).

- ``recipes`` — ``mounted_recipe``: the recipe of a recipe file on a deployment's settings, loaded as control
  loads a mounted recipe. A deployment's test checks its recipe files with it.
- ``slime`` — ``complete_rollout`` and ``continues_rollout``: a save root of the Slime backend that holds a saved
  rollout, and the backend's answer to a save root that a process restored. The test of a process that runs one
  Slime job uses them.

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) shows a test that uses it.
"""

from reef.testing.pipeline import OfflineJob, OfflinePipeline

__all__ = ["OfflineJob", "OfflinePipeline"]
