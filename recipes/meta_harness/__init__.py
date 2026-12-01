"""Meta-Harness (arXiv:2603.28052), full-history search over harness trees: one package, one file for each service.

- ``recipe`` — ``MetaHarnessRecipe``: the class of each step of the loop. A training request starts each job.
- ``algorithm`` — the training service: ``MetaHarness``, whose ``run`` shows a proposer model the search so far and
  checks the complete tree that it returns. A deployment of the base harness recipe names it as
  ``recipes.meta_harness:MetaHarness``.
- ``population`` — the candidates of the scenario's history that a proposal may branch from.
- ``excerpts`` — what a prompt shows of the candidates' evaluation runs.
- ``proposal`` — the fields of the proposer's reply, and the files that a proposal must keep.
- ``evaluation`` — the evaluation step of a job: ``KeepHigherMean`` keeps a tree whose mean score is above the head's.
"""

from recipes.meta_harness.algorithm import MetaHarness, MetaHarnessSettings
from recipes.meta_harness.recipe import MetaHarnessRecipe

__all__ = ["MetaHarness", "MetaHarnessRecipe", "MetaHarnessSettings"]
