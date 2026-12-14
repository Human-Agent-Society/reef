"""Meta-Harness (arXiv:2603.28052), the built-in harness method ``meta_harness``: full-history search over harness
trees.

A recipe names it as ``evolution.method: meta_harness`` with its settings in ``evolution.method.config``
(``MetaHarnessSettings``). Its recipe files start each job with a training request (``training-mode: manual``) and
keep a proposed tree whose mean score is above the head tree's (``evolution.evaluation.policy: compare`` with
``statistic: mean``).

- ``algorithm`` — ``MetaHarness``, whose ``run`` shows a proposer model the search so far and checks the complete
  tree that it returns.
- ``population`` — the candidates of the scenario's history that a proposal may branch from.
- ``excerpts`` — what a prompt shows of the candidates' evaluation runs.
- ``proposal`` — the fields of the proposer's reply, and the files that a proposal must keep.
"""

from reef.train.harness_backend.methods.meta_harness.algorithm import MetaHarness, MetaHarnessSettings

__all__ = ["MetaHarness", "MetaHarnessSettings"]
