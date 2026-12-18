"""The names of ``reef.evaluation`` for code outside Reef that builds task templates or observes evaluation trials.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.harnesses import TreeHarness
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.evaluation.service.worker import EvaluationRolloutWorker, TaskTemplateWorker, run_while_held

__all__ = [
    "DockerfileTemplateBuilder",
    "EvaluationRolloutWorker",
    "EvaluationTrial",
    "LocalCandidateEndpoints",
    "TaskTemplateBuilder",
    "TaskTemplateWorker",
    "TreeHarness",
    "TrialObserver",
    "run_while_held",
]
