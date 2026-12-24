"""The adapter of a scenario's harness."""

from __future__ import annotations

from reef.artifact.artifact import ArtifactNotFoundError
from reef.control.scenario.scenario import Scenario
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.sync import HarnessFiles


def harness_descriptor(scenario: Scenario) -> AdapterDescriptor:
    """The adapter of the harness a client pulls. Raise ``ArtifactNotFoundError`` when the scenario serves no
    harness tree."""
    component = scenario.components.files_component
    files = None if component is None else scenario.components.components[component].files
    if not isinstance(files, HarnessFiles):
        raise ArtifactNotFoundError(
            f"scenario {scenario.name!r} evolves no harness: its recipe is not a harness evolution recipe"
        )
    return files.descriptor


__all__ = ["harness_descriptor"]
