"""Tools for the tests of code on Reef: a recipe, a recipe file of a deployment, a task generator, and a Slime
save root.

A test imports from the modules of this package, and production code does not. The tools start no server, model or
GPU. Each tool is a whole operation for a test, such as "load this recipe file". A name of another module is not a
tool: the package lists none.

- ``pipeline`` — ``OfflinePipeline``: the recipe's pipeline for one scenario, in memory. A test loads it from a
  deployment file (``OfflinePipeline.from_deployment``) or from a recipe, makes calls and reports, and reads the
  samples, the next job and the objective's result for that job (``OfflineJob``).

- ``recipes`` — ``mounted_recipe``: the recipe of a recipe file on a deployment's settings, loaded as control
  loads a mounted recipe. A deployment's test checks its recipe files with it.
- ``generated_tasks`` — ``run_generation``, ``generated_task_store`` and ``generator_state``: one generation of
  the generated-task stage with a task generator, in a task store on files. A deployment's test of its generator
  uses them.
- ``slime`` — ``complete_rollout`` and ``continues_rollout``: a save root of the Slime backend that holds a saved
  rollout, and the backend's answer to a save root that a process restored. The test of a process that runs one
  Slime job uses them.
- ``scenarios`` — ``scenario_session``: one scenario of a deployment's stores, opened as control opens it. A test
  writes the scenario's owner and evaluations with it before it runs code that reads them (``ScenarioReads``).
- ``samples`` — ``scenario_samples``: the samples of a scenario on a data store, as its trainers read them. A test of
  code that writes a scenario's data items checks the result with it.

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) shows a test that uses it.
"""

from reef.testing.pipeline import OfflineJob, OfflinePipeline

__all__ = ["OfflineJob", "OfflinePipeline"]
