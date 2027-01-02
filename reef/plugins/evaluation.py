"""The evaluation of an artifact: the templates of its tasks, the run of one rollout, and what a deployment reads from
each trial.

The evaluation service prepares the sandbox templates of each task with a ``TaskTemplateBuilder``, runs each rollout in
a ``TaskLab``, and shows each finished trial to the deployment's ``TrialObserver`` before it removes the trial's
directory. A ``RolloutPreparer`` prepares each attempt of a rollout before its trial, and ends the preparation after
the score. It gives a ``PreparedRollout``: the harness that the attempt runs, and the lab around its trial. No setting
selects a preparer. A deployment that builds its own ``EvaluationRolloutWorker`` (``reef.plugins.work_queue``) gives it
to the worker as ``rollout_preparer``. ``ArtifactEvaluationRequest`` is the request of one evaluation, and
``PolicyEvaluation`` its result for a harness (``PolicyHarness``) and a model (``PolicyModel``).
``ROLLOUT_FAILURE_CAUSES`` lists the names that ``EvaluationReads`` gives as the ``cause`` of a rollout with no score.
The ``harness`` kind holds ``ModelCalls``, the budget and the record of the model calls of one run.

The base classes of this kind: ``RolloutPreparer``, ``TaskTemplateBuilder``, ``TrialObserver``.
"""

from reef.control.evaluations.reads.reads import EvaluationReads
from reef.core.errors import ScenarioLimitReachedError
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.evaluation.scores import ROLLOUT_FAILURE_CAUSES
from reef.core.messages import DeclarativeMessage, Message
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginReference
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import EvaluationRollout, TreeHarnessSpec
from reef.core.work.images import PreparedImage
from reef.deploy.server.startup import TEMPLATE_BUILD_SLOTS
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.evaluation.harness.scoring import VerifierRewardScorer
from reef.evaluation.service.calls import SERVICE_FAILURE_SHARE
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.harnesses import TreeHarness
from reef.evaluation.service.lease import run_while_held
from reef.evaluation.service.rollout_preparer import PreparedRollout, RolloutPreparer
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder, TemplatePendingError
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.execution.sandbox.e2b.executor import ensure_template
from reef.execution.sandbox.e2b.trial import TemplateNotPreparedError, build_task_template
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.workers import ItemDeferredError, ItemFailedError
from reef.harness.harbor.rollouts import ReefEvalLab, RolloutRow, TaskLab, TaskRolloutError

__all__ = [
    "ROLLOUT_FAILURE_CAUSES",
    "SERVICE_FAILURE_SHARE",
    "TEMPLATE_BUILD_SLOTS",
    "AlwaysActivate",
    "ArtifactEvaluationRequest",
    "ConfiguredPlugin",
    "DeclarativeMessage",
    "DockerfileTemplateBuilder",
    "EvaluationReads",
    "EvaluationRollout",
    "EvaluationTrial",
    "ItemDeferredError",
    "ItemFailedError",
    "LocalCandidateEndpoints",
    "Message",
    "NeverActivate",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "PreparedImage",
    "PreparedRollout",
    "ReefEvalLab",
    "RolloutPreparer",
    "RolloutRow",
    "ScenarioLimitReachedError",
    "ServedArtifact",
    "TaskImages",
    "TaskLab",
    "TaskRolloutError",
    "TaskTemplateBuilder",
    "TemplateNotPreparedError",
    "TemplatePendingError",
    "TreeHarness",
    "TreeHarnessSpec",
    "TrialObserver",
    "VerifierRewardScorer",
    "build_task_template",
    "ensure_template",
    "run_while_held",
]
