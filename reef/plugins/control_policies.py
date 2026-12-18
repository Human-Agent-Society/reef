"""The policies that a deployment gives control: admission of scenarios, processing of trajectories, and export
archives.

Control asks the deployment's ``ScenarioAdmission`` before it creates or loads a scenario, gives a recipe's processing
request to the ``TrajectoryProcessor``, and writes each export through an ``ArchiveWriter`` for the scheme of its URI.

The base classes of this kind: ``ScenarioAdmission``, ``TrajectoryProcessor``, ``ArchiveWriter``.
"""

from reef.control.operations.data import KINDS
from reef.control.operations.data_transfer import ArchiveWriter, ArchiveWriters, FileWriter, S3Writer
from reef.control.operations.recipe_calls import TrajectoryProcessor
from reef.control.scenario.admission import LoadAdmission, LoadedScenario, ScenarioAdmission, ScenarioLimits
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference
from reef.core.trajectory.atif import CONVERSATION_FIELDS, atif_messages, exchange_messages, make_trajectory
from reef.core.trajectory.index import trajectory_calls
from reef.core.trajectory.payloads import atif_agent
from reef.core.trajectory.rendering import (
    flatten_content,
    normalize_tool_call,
    recorded_template_arguments,
    trajectory_tools,
)

__all__ = [
    "CONVERSATION_FIELDS",
    "KINDS",
    "ArchiveWriter",
    "ArchiveWriters",
    "ConfiguredPlugin",
    "FileWriter",
    "LoadAdmission",
    "LoadedScenario",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "S3Writer",
    "ScenarioAdmission",
    "ScenarioLimits",
    "TrajectoryProcessor",
    "atif_agent",
    "atif_messages",
    "exchange_messages",
    "flatten_content",
    "make_trajectory",
    "normalize_tool_call",
    "recorded_template_arguments",
    "trajectory_calls",
    "trajectory_tools",
]
