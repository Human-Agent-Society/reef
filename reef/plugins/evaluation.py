"""The evaluation of an artifact: the templates of its tasks, the run of one rollout, and what a deployment reads from
each trial.

The evaluation service prepares the sandbox templates of each task with a ``TaskTemplateBuilder``, runs each rollout in
a ``TaskLab``, and shows each finished trial to the deployment's ``TrialObserver`` before it removes the trial's
directory. ``ArtifactEvaluationRequest`` is the request of one evaluation, and ``PolicyEvaluation`` its result for a
harness (``PolicyHarness``) and a model (``PolicyModel``). The ``harness`` kind holds ``ModelCalls``, the budget and
the record of the model calls of one run.

The base classes of this kind: ``TaskTemplateBuilder``, ``TrialObserver``.
"""

from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.evaluation_results import EvaluationResults
from reef.core.errors import ScenarioLimitReachedError
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference
from reef.core.work.images import PreparedImage
from reef.deploy.server.startup import TEMPLATE_BUILD_SLOTS
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.evaluation.harness.scoring import VerifierRewardScorer
from reef.evaluation.service.calls import SERVICE_FAILURE_SHARE
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.harnesses import TreeHarness
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.evaluation.service.worker import run_while_held
from reef.execution.sandbox.e2b.executor import ensure_template
from reef.execution.sandbox.e2b.trial import TemplateNotPreparedError, build_task_template
from reef.execution.sandbox.prepared_images import TaskImages
from reef.harness.harbor.rollouts import ReefEvalLab, RolloutRow, TaskLab, TaskRolloutError

__all__ = [
    "SERVICE_FAILURE_SHARE",
    "TEMPLATE_BUILD_SLOTS",
    "AlwaysActivate",
    "ArtifactEvaluationRequest",
    "ConfiguredPlugin",
    "DockerfileTemplateBuilder",
    "EvaluationReads",
    "EvaluationResults",
    "EvaluationTrial",
    "LocalCandidateEndpoints",
    "NeverActivate",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "PreparedImage",
    "ReefEvalLab",
    "RolloutRow",
    "ScenarioLimitReachedError",
    "TaskImages",
    "TaskLab",
    "TaskRolloutError",
    "TaskTemplateBuilder",
    "TemplateNotPreparedError",
    "TreeHarness",
    "TrialObserver",
    "VerifierRewardScorer",
    "build_task_template",
    "ensure_template",
    "run_while_held",
]
