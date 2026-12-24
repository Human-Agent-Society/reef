"""Validate and register a new scenario root before opening its store."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from reef.artifact.artifact import Artifact
from reef.artifact.backend import RepositoryBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.composite import compose_snapshot
from reef.artifact.sources import SourceFiles
from reef.control.recipe.base import Recipe
from reef.control.scenario.live_objects import LiveObjects, check_root_start, default_start
from reef.control.trainers.training_slot import TrainingSlot
from reef.core.components import COMPONENTS_METADATA_KEY, RECORDS_COMPONENT
from reef.core.snapshot import SCENARIO_METADATA_KEY, ItemIdentity, RootSource
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import scenario_metadata_for
from reef.train.component import ScenarioRoot, TrainingComponent
from reef.train.harness_backend.facts import HARNESS_COMPONENT


@dataclass(frozen=True)
class ItemStart:
    """The artifact item that a new scenario's root snapshot holds.

    Values: ``item`` is the item's ``ItemIdentity``, and ``uri`` its non-empty ``source_uri``. ``files`` is the
    ``SourceFiles`` that ``uri`` names, not yet checked. ``component`` is the component that the item fills, or
    ``None`` for the scenario's one component. The root's artifact of ``component`` keeps the item's artifact ID.

    Purpose: ``ArtifactImports.item_start`` makes it for ``POST /reef/scenarios`` with ``artifact_id``.
    ``register_scenario`` checks it and writes it as the root snapshot.
    """

    item: ItemIdentity
    uri: str
    files: SourceFiles
    component: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.item, ItemIdentity):
            raise TypeError("an item start's item is an ItemIdentity")
        if not isinstance(self.uri, str) or not self.uri:
            raise ValueError("an item start names a non-empty uri")
        if not isinstance(self.files, SourceFiles):
            raise TypeError("an item start's files are SourceFiles")
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("an item start's component is a non-empty string or None")


@dataclass(frozen=True)
class ModelStart:
    """The model that a new scenario names: its root snapshot holds the recipe's default start of that model.

    Values: ``model`` is a non-empty string without surrounding white space: a model that the deployment's runtime
    answers for, such as a provider's model name. The root's ``RootSource`` keeps it as the input ``MODEL_INPUT``
    (``reef.control.scenario.live_objects.default_start``).

    Purpose: ``POST /reef/scenarios`` with ``model`` makes it; ``root_snapshot`` writes its root.
    """

    model: str

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model or self.model != self.model.strip():
            raise ValueError("a scenario's model is a non-empty string without surrounding white space")


def register_scenario(
    live: LiveObjects,
    recipe: Recipe,
    requested: tuple[str, ...],
    local_artifact_dir: Path | None,
    scenario: str,
    backend: RepositoryBackend,
    components: ScenarioComponents,
    start: ItemStart | ModelStart | None,
    *,
    training_slot: TrainingSlot,
    automatic_components: tuple[TrainingComponent, ...],
) -> None:
    """Write the root snapshot of the new scenario and register it with ``backend``.

    The root holds the artifact item ``start`` in its component, or the recipe's default start
    (``reef.control.scenario.live_objects.default_start``) when ``start`` is ``None``. A root of several components holds each other
    component's default start; a default start with files outside the component directories raises
    ``ReefError``. The registration metadata records the root's ``RootSource`` and, for several components, the
    manifest of the components that the root makes. An item that the component's layout or admission check
    refuses raises ``ValueError``, and so does an item root that the training component cannot
    start from (``reef.control.scenario.live_objects.check_root_start``), or the default root of a scenario that
    trains its harness alone on training requests (``requested``, the ``request_components`` of the scenario) that
    the harness backend cannot start from.

    ``automatic_components`` are the training components that the scenario submits jobs to without a request
    (``reef.control.scenario.factory.automatic_training_components``). A root that holds a training start binds
    ``training_slot`` to the scenario for each of them, as its first load does, so of several creations at once one
    gets the training. Raise ``ReefError`` when another scenario holds it. The binding stays when a later step
    fails: the caller ends it (``TrainingSlot.unbind``). Nothing is registered after a refusal.
    """
    if local_artifact_dir is not None:
        local_artifact_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reef-root-", dir=local_artifact_dir) as work:
        root, source = root_snapshot(live, recipe, components, start, Path(work))
        if isinstance(start, ItemStart):
            check_root_start(live, ScenarioRoot(root, source))
        elif start is None and requested == (HARNESS_COMPONENT,):
            # The scenario's harness trainer starts from the default root when it loads. The backend's default
            # is the empty tree, which an adapter whose tree needs files refuses: refuse the scenario now, not at
            # each later load.
            try:
                check_root_start(live, ScenarioRoot(root, source))
            except ValueError as exc:
                raise ValueError(
                    f"scenario {scenario!r} evolves its harness on training requests from its root, and the "
                    f"default root cannot start it: {exc}. Create the scenario from an artifact item that holds "
                    "a valid tree"
                ) from exc
        registration_metadata: dict[str, object] = {
            SCENARIO_METADATA_KEY: scenario_metadata_for(name=scenario, source=source)
        }
        names = components.names or (RECORDS_COMPONENT,)
        if components.single:
            registration_metadata[COMPONENTS_METADATA_KEY] = {
                names[0]: {"artifact_id": root.artifact_id, "metadata": {}}
            }
        else:
            registration_metadata[COMPONENTS_METADATA_KEY] = root.metadata[COMPONENTS_METADATA_KEY]
        if not source.empty_weights:
            for component in automatic_components:
                training_slot.bind(scenario, component, training_slot.life(scenario))
        backend.register(root, metadata=registration_metadata)


def root_snapshot(
    live: LiveObjects, recipe: Recipe, components: ScenarioComponents, start: ItemStart | ModelStart | None, work: Path
) -> tuple[Artifact, RootSource]:
    """The unpublished root snapshot of the new scenario that ``components`` serves, under ``work``,
    and its source. The components that no item starts hold the default start of the recipe that the scenario
    runs (``scenario_recipe``), of the model of a ``ModelStart``.

    Raise ``ValueError`` for an item that the component's layout or admission check refuses, and ``ReefError``
    for a default start of several components with files outside the component directories."""
    item: tuple[str, Artifact] | None = None
    if isinstance(start, ItemStart):
        component, layout = components.import_target(start.component)
        directory = work / "item"
        directory.mkdir()
        stored = layout.stored(start.files, directory, artifact_id=start.item.artifact_id)
        source = RootSource("item", item=start.item.item_id, uri=start.uri, version=start.files.version)
        # The admission checks of an import, on the files that this process copied.
        components.validate(directory, component)
        if components.single:
            return stored, source
        item = (component, stored)
        # The item fills one component; the default start fills the others.
        default = default_start(recipe, live)
    else:
        model = None if start is None else start.model
        default = default_start(recipe, live, model)
        source = RootSource("default", inputs=default.inputs)
    tree = work / "default"
    tree.mkdir()
    default.write(tree)
    if components.single:
        return Artifact.local(tree), source
    # Files outside every component directory belong to no component.
    stray = sorted(entry.name for entry in tree.iterdir() if entry.name not in components.names or not entry.is_dir())
    if stray:
        raise ReefError(
            f"the default start keeps {stray} outside its components {list(components.names)}: a snapshot serving "
            "several components keeps one directory per component"
        )
    artifacts = {name: Artifact.local(tree / name) for name in components.names}
    if item is not None:
        artifacts[item[0]] = item[1]
    return compose_snapshot(artifacts, directory=work / "root"), source
