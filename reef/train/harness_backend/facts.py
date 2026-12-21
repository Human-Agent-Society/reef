"""What the harness backend states from its settings alone, without a method, an executor or a component.

``HarnessFacts`` reads the adapter of the deployment's ``harness`` section (``HarnessDeploymentSettings``).
``HarnessTrainingComponent`` holds the value and answers from it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from reef.artifact.artifact import Artifact
from reef.artifact.backend import DefaultStart
from reef.artifact.components import ComponentSpec, TextFileTree
from reef.artifact.files import ArtifactFiles
from reef.core.errors import ConfigError
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor, DescriptorError
from reef.harness.sync import HarnessFiles, HarnessLayout
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree
from reef.protocol.base import JsonValue
from reef.protocol.samples import SampleKind
from reef.train.component import ScenarioRoot, TrainingBackendFacts
from reef.train.harness_backend.methods import BUILTIN_METHODS
from reef.train.harness_backend.settings import HarnessDeploymentSettings

#: The name of the harness training component, which its jobs carry.
HARNESS_COMPONENT = "harness"


@dataclass(frozen=True)
class HarnessFacts(TrainingBackendFacts):
    """The facts of one harness evolution deployment: its adapter.

    Values: ``descriptor`` is the adapter that the trees render for.

    The members are those of ``TrainingBackendFacts``. A snapshot is a tree, so ``artifact_format`` is None. The
    component keeps the state of each scenario component apart, so scenarios share it; the jobs of one scenario
    run one at a time. ``builtin_algorithms`` holds the names of the built-in methods (``BUILTIN_METHODS``): a job's
    ``objective`` names its method by one of them, or by a ``package.module:Name`` reference
    (``HarnessJobSettings.of_parameters``). The checks read the whole tree, which is
    text, so ``start_files`` is None. The backend declares no parameters schema. ``check_tree(tree)`` raises
    ``ValueError`` for a tree that fails the adapter's validation; ``tree_in(directory)`` is the checked tree of
    the snapshot in ``directory``, its text files without the repository's own files (``TextFileTree``).
    ``default_start`` is the empty tree: the seed tree belongs to the recipe, and a scenario starts from the
    recipe's (``HarnessEvolutionRecipe.default_start``). ``check_root_start`` and
    ``check_import_start`` accept files that are a tree that passes ``check_tree``. ``check_artifact`` accepts
    files that decode as such a tree, with nothing left to check on a service.

    Purpose: ``from_settings`` makes one from the deployment's ``harness`` section; ``HarnessTrainingComponent``
    makes one from the same section and answers from it.
    """

    descriptor: AdapterDescriptor

    name = HARNESS_COMPONENT
    artifact_format = None
    shares_scenarios = True
    concurrent_jobs = False
    builtin_algorithms = frozenset(BUILTIN_METHODS)
    start_files = None

    def __post_init__(self) -> None:
        if not isinstance(self.descriptor, AdapterDescriptor):
            raise TypeError("HarnessFacts holds an AdapterDescriptor")

    @classmethod
    def from_settings(cls, settings: HarnessDeploymentSettings) -> Self:
        """The facts of the deployment whose ``harness`` section is ``settings``; ``ConfigError`` when
        ``harness.adapter`` names no adapter."""
        try:
            descriptor = get_adapter(settings.adapter)
        except DescriptorError as exc:
            raise ConfigError(str(exc)) from exc
        return cls(descriptor)

    @property
    def default_start_inputs(self) -> Mapping[str, str]:
        return {"seed": HarnessTree({}).checksum()}

    def default_start(self) -> DefaultStart:
        """The empty tree: a root with no files."""
        return DefaultStart(files={}, inputs=self.default_start_inputs)

    def parameters_schema(self, kind: SampleKind) -> dict[str, Any] | None:
        return None

    def component_spec(self) -> ComponentSpec:
        """The harness component: the adapter's files of a tree (``HarnessFiles``), of kind ``harness``, and
        an import that is a valid tree of the adapter (``HarnessLayout``)."""
        return ComponentSpec(
            files=HarnessFiles(self.descriptor), kind="harness", layout=HarnessLayout(self.descriptor)
        )

    def check_tree(self, tree: HarnessTree) -> None:
        """Raise ``ValueError`` for a tree that fails validation for the deployment's adapter."""
        validation = validate_tree(tree, self.descriptor)
        if not validation.passed:
            raise ValueError(f"the harness tree fails validation: {validation.message()}")

    def tree_in(self, directory: Path) -> HarnessTree:
        """The tree of the snapshot in ``directory``, checked (``check_tree``)."""
        tree = HarnessTree(dict(TextFileTree().read_files(Artifact.local(directory)) or {}))
        self.check_tree(tree)
        return tree

    def check_root_start(self, root: ScenarioRoot) -> None:
        self.tree_in(root.local_directory())

    def check_import_start(self, artifact_dir: Path) -> None:
        self.tree_in(artifact_dir)

    def check_artifact(self, files: ArtifactFiles) -> Mapping[str, JsonValue] | None:
        self.check_tree(HarnessTree({path: files.read_bytes(path).decode("utf-8") for path in files.paths()}))
        return None


__all__ = ["HARNESS_COMPONENT", "HarnessFacts"]
