"""The evaluation of an artifact: the templates of its tasks, the run of one rollout, and what a deployment reads from
each trial.

The evaluation service prepares the sandbox templates of each task with a ``TaskTemplateBuilder``, runs each rollout in
a ``TaskLab``, and shows each finished trial to the deployment's ``TrialObserver`` before it removes the trial's
directory. ``ModelCalls`` is the budget and the record of the model calls of one run.

The base classes of this kind: ``TaskTemplateBuilder``, ``TrialObserver``, ``TaskLab``, ``ModelCalls``.
"""

from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.harness.gateway import ModelCalls
from reef.harness.harbor.rollouts import ReefEvalLab, RolloutRow, TaskLab, TaskRolloutError

__all__ = [
    "ConfiguredPlugin",
    "DockerfileTemplateBuilder",
    "EvaluationTrial",
    "ModelCalls",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "ReefEvalLab",
    "RolloutRow",
    "TaskLab",
    "TaskRolloutError",
    "TaskTemplateBuilder",
    "TrialObserver",
]
