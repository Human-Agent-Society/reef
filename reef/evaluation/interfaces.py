"""The names of ``reef.evaluation`` for code outside Reef that builds task templates or observes evaluation trials.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.evaluation.activation import AlwaysActivate, NeverActivate, activation_reference, build_activation_rule
from reef.evaluation.harness.scoring import VerifierRewardScorer
from reef.evaluation.service.calls import SERVICE_FAILURE_SHARE
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.harnesses import TreeHarness
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.evaluation.service.worker import EvaluationRolloutWorker, TaskTemplateWorker, run_while_held

__all__ = [
    "SERVICE_FAILURE_SHARE",
    "AlwaysActivate",
    "DockerfileTemplateBuilder",
    "EvaluationRolloutWorker",
    "EvaluationTrial",
    "LocalCandidateEndpoints",
    "NeverActivate",
    "TaskTemplateBuilder",
    "TaskTemplateWorker",
    "TreeHarness",
    "TrialObserver",
    "VerifierRewardScorer",
    "activation_reference",
    "build_activation_rule",
    "run_while_held",
]
