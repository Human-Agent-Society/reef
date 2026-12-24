"""The harness of a scenario as a tree of parts: its adapter, and which changes of it wait for a person's review.

A recipe round cannot ask a person for a review (RFC #2370 §5). So a proposal of a round
(``reef.control.operations.recipe_artifacts``) and the activation of the round's choice (``reef.control.serving``)
both ask ``unreviewed_changes`` how an artifact differs from the active one.
"""

from __future__ import annotations

from reef.artifact.artifact import Artifact, ArtifactNotFoundError
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import component_files
from reef.evaluation.activation import AlwaysActivate
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.sync import HarnessFiles
from reef.harness.tree.tree import HarnessTree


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


def unreviewed_changes(current: Scenario, component: str, before: Artifact | None, after: Artifact) -> list[str]:
    """The names of the reviewed parts of which ``component``'s files in the snapshot ``after`` add, change or remove a
    file of those in ``before``, or of an empty tree when ``before`` is None; sorted. It reads the files of both.

    The reviewed parts are each part of the adapter's tree with ``review: true``, whatever the activation rule, and
    the ``review_kinds`` of the scenario's ``always`` rule.
    """
    layout, rule = harness_descriptor(current).layout, current.activation_rule
    reviewed = {name for name, part in layout.parts.items() if part.review}
    if isinstance(rule, AlwaysActivate):
        reviewed |= rule.review_kinds
    old = HarnessTree({} if before is None else component_files(current.components, before, component))
    changes = old.diff(HarnessTree(component_files(current.components, after, component))).changes
    return sorted(reviewed & set(layout.part_names(changes).values()))


__all__ = ["harness_descriptor", "unreviewed_changes"]
