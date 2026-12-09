"""ACE, Agentic Context Engineering (arXiv:2510.04618), the built-in harness method ``ace``.

A recipe names it as ``evolution.method: ace`` with its settings in ``evolution.method.config`` (``ACESettings``).
ACE runs on the shared control of harness evolution: one reported run is one trace, and one trace is one job. It has
no selection step, so its recipe files set ``evolution.evaluation.policy: none``.

- ``algorithm`` — ``ACE``, whose ``run`` reflects on each run of a job, curates new bullets, merges them, and writes
  the playbook into ``rules.md``. ``prompts/`` holds the Reflector's and the Curator's prompts.
- ``playbook`` — the playbook, the merge of a reflection and a curation into it, and its block in ``rules.md``.
- ``traces`` — which traces of a job are runs, and what the Reflector reads of one run.
"""

from reef.train.harness_backend.methods.ace.algorithm import ACE, ACESettings

__all__ = ["ACE", "ACESettings"]
