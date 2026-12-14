"""GEPA, reflective prompt evolution (arXiv:2507.19457), the built-in harness method ``gepa``.

A recipe names it as ``evolution.method: gepa`` with its settings in ``evolution.method.config``
(``GEPASettings``). One job is one minibatch: the method's ``minibatch_size`` is the job size
(``GEPA.job_samples``). The job's evaluation is GEPA's validation pass, the ``compare`` policy on the ``mean``,
which the method requires (``GEPA.check_recipe``).

- ``algorithm`` — ``GEPA``, whose ``run`` selects a parent, reflects, and accepts a child on the minibatch; and
  ``archive_for_job``, the archive update at the start of the next job.
- ``feedback`` — the examples and the ``Feedback`` plugin that reflection reads; ``archive`` — the candidates and
  the Pareto fronts; ``reflection`` — the upstream prompt; ``components`` — the tree's evolvable texts.
"""

from reef.train.harness_backend.methods.gepa.algorithm import GEPA, GEPASettings
from reef.train.harness_backend.methods.gepa.feedback import Feedback, ScoreFeedback

__all__ = ["GEPA", "Feedback", "GEPASettings", "ScoreFeedback"]
