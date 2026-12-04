"""ACE, Agentic Context Engineering (arXiv:2510.04618): one method, one package, one file for each service.

- ``recipe`` — ``ACERecipe``: the class of each step of the loop. The report, the samples and the jobs are the
  shared classes of harness evolution: one reported run is one trace, and one trace is one step.
- ``algorithm`` — the training service: ``ACE``, whose ``run`` reflects on each run of a job, curates new bullets,
  merges them, and writes the playbook into ``rules.md``. A deployment of the base harness recipe names it as
  ``recipes.ace:ACE``.
- ``playbook`` — the playbook, the merge of a reflection and a curation into it, and its block in ``rules.md``.
- ``traces`` — which traces of a job are runs, and what the Reflector reads of one run.
"""

from recipes.ace.algorithm import ACE, ACESettings
from recipes.ace.recipe import ACERecipe

__all__ = ["ACE", "ACERecipe", "ACESettings"]
