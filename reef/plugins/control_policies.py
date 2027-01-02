"""The policies that a deployment gives control: admission of scenarios, and export archives.

Control asks the deployment's ``ScenarioAdmission`` before it creates or loads a scenario, and writes each export
through an ``ArchiveWriter`` for the scheme of its URI.

The base classes of this kind: ``ScenarioAdmission``, ``ArchiveWriter``.
"""

from reef.control.operations.data import KINDS
from reef.control.operations.data_transfer import ArchiveWriter, ArchiveWriters, FileWriter, S3Writer
from reef.control.scenario.admission import LoadAdmission, LoadedScenario, ScenarioAdmission, ScenarioLimits
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginReference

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
]
