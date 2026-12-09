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
from reef.artifact.components import ComponentSpec, TextFileTree
from reef.artifact.files import ArtifactFiles
from reef.artifact.repository import DefaultStart
from reef.core.errors import ConfigError
from reef.core.values import JsonValue
from reef.core.weight_layout import ArtifactFormat
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor, DescriptorError
from reef.harness.sync import HarnessFiles, HarnessLayout
from reef.harness.tree import HarnessTree, validate_tree
from reef.storage.data.job_data import JobDataKind
from reef.train.component import ScenarioRoot, TrainingBackendFacts
from reef.train.harness_backend.settings import HarnessDeploymentSettings

#: The name of the harness training component, which its jobs carry.
HARNESS_COMPONENT = "harness"


@dataclass(frozen=True)
class HarnessFacts(TrainingBackendFacts):
    """The facts of one harness evolution deployment: its adapter.

    Values: ``descriptor`` is the adapter that the trees render for.

    The members are those of ``TrainingBackendFacts``. A snapshot is a tree, so ``artifact_format`` is None. The
    component keeps the state of each scenario component apart, so scenarios share it; the jobs of one scenario
    run one at a time. The backend declares no parameters schema. ``check_tree(tree)`` raises ``ValueError`` for a
    tree that fails the adapter's validation; ``tree_in(directory)`` is the checked tree of the snapshot in
    ``directory``, its text files without the repository's own files (``TextFileTree``). ``default_start`` is
    the empty tree: the seed tree belongs to the recipe, and a scenario starts from the recipe's
    (``HarnessEvolutionRecipe.default_start``). ``check_root_start`` and
    ``check_import_start`` accept files that are a tree that passes ``check_tree``. ``check_artifact`` accepts
    files that decode as such a tree, with nothing left to check on a service.

    Purpose: ``from_settings`` makes one from the deployment's ``harness`` section; ``HarnessTrainingComponent``
    makes one from the same section and answers from it.
    """

    descriptor: AdapterDescriptor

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
    def name(self) -> str:
        return HARNESS_COMPONENT

    @property
    def artifact_format(self) -> ArtifactFormat | None:
        return None

    @property
    def shares_scenarios(self) -> bool:
        return True

    @property
    def concurrent_jobs(self) -> bool:
        return False

    @property
    def default_start_inputs(self) -> Mapping[str, str]:
        return {"seed": HarnessTree({}).checksum()}

    def default_start(self) -> DefaultStart:
        """The empty tree: a root with no files."""
        return DefaultStart(files={}, inputs=self.default_start_inputs)

    def parameters_schema(self, kind: JobDataKind) -> dict[str, Any] | None:
        return None

    def component_spec(self) -> ComponentSpec:
        """The harness component: the adapter's files of a tree (``HarnessFiles``), of kind ``harness_plugin``, and
        an import that is a valid tree of the adapter (``HarnessLayout``)."""
        return ComponentSpec(
            files=HarnessFiles(self.descriptor), kind="harness_plugin", layout=HarnessLayout(self.descriptor)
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

    @property
    def builtin_algorithms(self) -> frozenset[str]:
        """Empty: the harness backend runs no weight algorithm. Its methods are ``BUILTIN_METHODS``, which a harness
        recipe checks when it loads."""
        return frozenset()

    @property
    def start_files(self) -> None:
        """None: the checks read the whole harness tree, which is text."""
        return None

    def check_root_start(self, root: ScenarioRoot) -> None:
        self.tree_in(root.local_directory())

    def check_import_start(self, artifact_dir: Path) -> None:
        self.tree_in(artifact_dir)

    def check_artifact(self, files: ArtifactFiles) -> Mapping[str, JsonValue] | None:
        self.check_tree(HarnessTree({path: files.read_bytes(path).decode("utf-8") for path in files.paths()}))
        return None


__all__ = ["HARNESS_COMPONENT", "HarnessFacts"]
