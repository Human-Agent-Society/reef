"""Capabilities bound immutably to one scenario."""

from __future__ import annotations

from dataclasses import dataclass

from reef.artifact.artifact import Artifact
from reef.artifact.components import ScenarioComponents
from reef.core.activation import ActivationRule
from reef.inference.contracts import InferenceRuntime
from reef.protocol.reports import Report
from reef.storage.coordination.served_models import ServedModels
from reef.train.component import TrainingComponent


@dataclass(frozen=True)
class ScenarioBinding:
    """Runtime-facing capabilities selected by a recipe at construction."""

    #: The components every snapshot binds, with each one's admission check, run before that component is
    #: published or restored.
    components: ScenarioComponents
    runtime: InferenceRuntime | None
    #: The deployment's rule that decides whether an artifact that training publishes serves at once
    #: (``ActivationRule``). The scenario registry replaces it with the scenario's own rule when the scenario has one
    #: (``Scenario.set_activation_rule``).
    activation_rule: ActivationRule
    #: The report contract selected by the recipe while building its trainer;
    #: when set, every report on this scenario is parsed through it at
    #: ingress. ``None`` keeps open ingress.
    report_type: type[Report] | None = None
    #: The training component of a weight-training recipe, which its trainer submits jobs to.
    training_component: TrainingComponent | None = None
    #: The actual serving routes, or None for a scenario without them, whose served artifact is unknown.
    served_models: ServedModels | None = None
    #: The model that the root of a scenario that names no model holds (``root_model`` of the deployment's default
    #: start), or None when that root names none, as a record-only root does.
    default_model: str | None = None


def activate_snapshot(
    components: ScenarioComponents,
    artifact: Artifact,
    runtime: InferenceRuntime | None,
    scenario: str,
) -> None:
    """Load the snapshot ``artifact`` of ``scenario`` into ``runtime`` before traffic routes to it.

    Only the loaded component (``ScenarioComponents.loaded_component``) loads. Nothing loads without a runtime or
    such a component. The inference worker calls it.
    """
    name = components.loaded_component
    if name is None or runtime is None:
        return
    runtime.activate_checkpoint(
        components.component_artifact(artifact, name),
        scenario=scenario if runtime.binds_per_scenario else None,
    )
