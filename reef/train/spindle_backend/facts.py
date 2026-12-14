"""What the Spindle full-parameter backend states from its settings alone, without a client.

``SpindleFullFacts`` is the backend's own value (``reef.train.component.TrainingBackendFacts``); its component
holds it and answers from it. The module imports no Tinker SDK, so control and inference read the facts without one.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from reef.artifact.files import ArtifactFiles
from reef.artifact.repository import DefaultStart
from reef.artifact.sources import REFERENCE_FILE, HuggingFaceRevision, read_reference
from reef.core.values import JsonValue
from reef.core.weight_layout import ArtifactFormat
from reef.integration.tinker.checkpoint import MANIFEST
from reef.train.component import ScenarioRoot
from reef.train.spindle_backend.settings import SpindleFullSettings
from reef.train.tinker_backend.checkpoints import TinkerCheckpoint
from reef.train.tinker_backend.facts import TinkerServiceFacts, manifest_of
from reef.train.tinker_backend.parameters import TinkerJobDefaults


@dataclass(frozen=True)
class SpindleFullFacts(TinkerServiceFacts):
    """The facts of one Spindle full-parameter deployment, which trains all the parameters of ``base`` on ``service``.

    Values: ``model`` is the base model, which is ``base.repo``. ``service`` is the base URL of the Spindle
    deployment, or None. ``base`` is the Hugging Face revision that the deployment's engine trains. ``defaults``
    are the deployment's default job parameters, with which ``job_defaults`` answers for every kind.

    The members are those of ``TinkerServiceFacts``. Every snapshot refers to full weights on the Hub, so
    ``artifact_format`` is ``ArtifactFormat("full")``. Each job trains from its own start, so scenarios and the jobs
    of one scenario share the component. ``validated(checkpoint)`` returns ``checkpoint`` when it holds all the
    parameters of ``model`` on ``service``, else raises ``ValueError``; ``checkpoint_in(directory)`` is the
    validated checkpoint of the manifest in ``directory``. ``check_base_files(directory)`` raises ``ValueError``
    when ``directory`` refers to another revision than ``base``. ``default_start`` is the reference to ``base``
    (``reef.artifact.sources.REFERENCE_FILE``), not a base root: the base's weights are a commit on the Hub.
    ``check_root_start`` and ``check_import_start`` accept files that hold a manifest that ``validated`` takes,
    and files without a manifest that refer to ``base`` or to nothing. ``check_artifact`` checks no weights
    itself, since they are on the Hub: for a manifest that ``validated`` takes beside a reference it returns
    ``{"manifest", "weights"}``, and for files without a manifest ``{"files": <their checksum>}``, which the
    component compares with the service and the Hub (``SpindleFullTrainingComponent.check_remote_artifact``).

    Purpose: ``SpindleFullComponentFactory.facts`` makes one from the deployment's ``SpindleFullSettings``
    (``of``); ``SpindleFullTrainingComponent`` makes one from the same settings and answers from it.
    """

    model: str
    service: str | None
    base: HuggingFaceRevision
    defaults: TinkerJobDefaults

    def __post_init__(self) -> None:
        if not isinstance(self.defaults, TinkerJobDefaults):
            raise TypeError("SpindleFullFacts.defaults must be a TinkerJobDefaults")
        if not isinstance(self.base, HuggingFaceRevision):
            raise TypeError("SpindleFullFacts.base must be a HuggingFaceRevision")
        if self.model != self.base.repo:
            raise ValueError(f"the base model {self.model} is not the repo of the base {self.base.uri}")
        if self.service is not None and (not isinstance(self.service, str) or not self.service):
            raise ValueError("SpindleFullFacts.service must be a non-empty string or None")

    @classmethod
    def of(cls, model: str | None, settings: SpindleFullSettings) -> Self:
        """The facts of the component that trains ``model`` with ``settings``; for None or an empty model, the
        repository of ``settings.base``, which names the model of the deployment's engine."""
        base = settings.base_revision
        return cls(model or base.repo, settings.base_url, base, TinkerJobDefaults.of(settings))

    @property
    def name(self) -> str:
        return "spindle_full"

    @property
    def artifact_format(self) -> ArtifactFormat:
        """Full weights: each snapshot refers to a commit on the Hub that holds them."""
        return ArtifactFormat("full")

    @property
    def shares_scenarios(self) -> bool:
        return True

    @property
    def concurrent_jobs(self) -> bool:
        return True

    @property
    def default_start_inputs(self) -> Mapping[str, str]:
        return {"model": self.base.uri, "service": str(self.service)}

    def default_start(self) -> DefaultStart:
        """The reference to the base revision, as every artifact of the backend refers to its weights."""
        return DefaultStart(
            files={REFERENCE_FILE: json.dumps(self.base.to_dict()) + "\n"}, inputs=self.default_start_inputs
        )

    def validated(self, checkpoint: TinkerCheckpoint) -> TinkerCheckpoint:
        checkpoint.check_compatible(self.model, service=self.service)
        if checkpoint.lora_rank is not None:
            raise ValueError(f"the Tinker checkpoint is a rank {checkpoint.lora_rank} LoRA, not all the parameters")
        return checkpoint

    def check_base_files(self, directory: Path) -> None:
        """Raise ``ValueError`` when the artifact in ``directory`` refers to another revision than ``base``."""
        revision = read_reference(directory)
        if revision is not None and revision != self.base:
            raise ValueError(f"the {self.name} training component starts only from its base {self.base.uri}")

    @property
    def start_files(self) -> tuple[str, ...]:
        """The checkpoint's manifest and the reference to the weights' revision: never the weights."""
        return (MANIFEST, REFERENCE_FILE)

    def check_root_start(self, root: ScenarioRoot) -> None:
        self.check_import_start(root.local_directory())

    def check_import_start(self, artifact_dir: Path) -> None:
        if (artifact_dir / MANIFEST).exists():
            self.checkpoint_in(artifact_dir)
        else:
            self.check_base_files(artifact_dir)

    def check_artifact(self, files: ArtifactFiles) -> Mapping[str, JsonValue] | None:
        if MANIFEST not in files.paths():
            return {"files": files.checksum()}
        manifest = self.validated(manifest_of(files)).to_dict()
        if REFERENCE_FILE not in files.paths():
            raise ValueError(f"a {self.name} snapshot holds {REFERENCE_FILE} beside its manifest")
        revision = HuggingFaceRevision.from_dict(json.loads(files.read_bytes(REFERENCE_FILE)))
        return {"manifest": manifest, "weights": revision.to_dict()}


__all__ = ["SpindleFullFacts"]
