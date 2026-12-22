"""The policies that a deployment gives control: admission of scenarios, processing of trajectories, and export
archives.

Control asks the deployment's ``ScenarioAdmission`` before it creates or loads a scenario, gives a recipe's processing
request to the ``TrajectoryProcessor``, and writes each export through an ``ArchiveWriter`` for the scheme of its URI.

The base classes of this kind: ``ScenarioAdmission``, ``TrajectoryProcessor``, ``ArchiveWriter``.
"""

from reef.control.operations.data import KINDS
from reef.control.operations.data_transfer import ArchiveWriter, ArchiveWriters, FileWriter, S3Writer
from reef.control.operations.trajectory_processor import TrajectoryProcessor
from reef.control.scenario.admission import LoadAdmission, LoadedScenario, ScenarioAdmission, ScenarioLimits
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference

__all__ = [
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
]
