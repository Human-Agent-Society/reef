"""A harness and its rollout: the adapter of an agent, the tree of a harness, and what runs one rollout of a task.

Reef builds the harness of an agent from a tree of files (``HarnessTree``) with the adapter of the agent
(``get_adapter``, ``AdapterDescriptor``), and runs a rollout of a Harbor task with it in a ``TaskLab``. The model calls
of the run go through an ``AgentGateway``, which keeps their budget and their record (``ModelCalls``, ``RunCalls``).
A deployment that runs agents of its own, or its own sessions with an agent, uses these parts.

The base classes of this kind: ``TaskLab``, ``ModelCalls``.
"""

from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor, DescriptorError, RenderError
from reef.harness.adapters.parts import PLACEHOLDER, TreeLayoutError
from reef.harness.gateway import AgentGateway, ModelCalls
from reef.harness.harbor.rollouts import RolloutRow, TaskLab, TaskRolloutRunner, trial_exception_type
from reef.harness.harbor.runner import trial_directory
from reef.harness.run_calls import CallWriters, RunCalls
from reef.harness.runs.model_binding import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_MAX_OUTPUT_TOKENS,
    ModelBinding,
    ModelBindingError,
)
from reef.harness.runs.run import TaskRunError, TrajectoryKeepError, headless_argv, headless_env, write_rendered
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree

__all__ = [
    "DEFAULT_CONTEXT_WINDOW",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "PLACEHOLDER",
    "AdapterDescriptor",
    "AgentGateway",
    "CallWriters",
    "DescriptorError",
    "HarnessTree",
    "ModelBinding",
    "ModelBindingError",
    "ModelCalls",
    "RenderError",
    "RolloutRow",
    "RunCalls",
    "TaskLab",
    "TaskRolloutRunner",
    "TaskRunError",
    "TrajectoryKeepError",
    "TreeLayoutError",
    "get_adapter",
    "headless_argv",
    "headless_env",
    "render_tree",
    "trial_directory",
    "trial_exception_type",
    "validate_tree",
    "write_rendered",
]
