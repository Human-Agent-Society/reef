"""Spindle's full-parameter training as a training component (RFC #996).

Spindle, the Tinker-compatible server, trains all the parameters of a model on a deployment's full-parameter engine.
The engine's base is a Hugging Face revision; a job starts from those weights or from a saved checkpoint of them.
Each saved checkpoint's weights are exported to a Hugging Face repo, so every snapshot refers to weights on the Hub,
which any serving runtime loads. The component shares Tinker's job loop (``TinkerJobComponent``); its
parameterization, its base and its snapshots differ.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from reef.artifact.sources import REFERENCE_FILE, HuggingFaceRevision, HuggingFaceRevisionFiles, read_reference
from reef.integration.tinker.checkpoint import MANIFEST
from reef.integration.tinker.sampling import TinkerSampler
from reef.protocol.base import JsonValue
from reef.train.spindle_backend.export import CheckpointExporter
from reef.train.spindle_backend.facts import SpindleFullFacts
from reef.train.spindle_backend.settings import SpindleFullSettings
from reef.train.tinker_backend.checkpoints import FreshStart, TinkerCheckpoint
from reef.train.tinker_backend.client import SingleModelClients, TinkerClient
from reef.train.tinker_backend.component import TinkerJobComponent


class SpindleFullTrainingComponent(TinkerJobComponent):
    """Train all the parameters of ``config.base`` on a Spindle deployment's full-parameter engine.

    The engine's ``model`` is the base's repo, which is ``base_model``, and its weights are the base's revision.
    Its artifacts are full weights (kind ``model``):

    - the base: a reference to the base revision (``REFERENCE_FILE``), which is the default start
      (``SpindleFullFacts.default_start``) and which ``base/`` holds (``base_start``); a job from it starts a new
      model with the base's own weights (``FreshStart``);
    - a saved checkpoint: a manifest of all the parameters (``lora_rank`` null) of the base model on the
      configured service, whose ``state_path`` a job restores, beside a reference to the commit of
      ``config.release_repo`` that holds the checkpoint's weights, which ``exporter`` made.

    With ``config.score_centering``, its policy-gradient jobs train with score centering on Spindle's ``cispo``
    (``TinkerJobComponent``).

    So every snapshot refers to its weights on the Hub (``artifact_format`` ``"full"``): Spindle's sampler serves a
    manifest's ``sampler_path``, and any other runtime loads the referenced weights. An import takes exactly these
    forms: a manifest that ``facts.validated`` takes beside a reference that resolves to full weights, or files that are
    the base's files (equal content ID), whether Reef keeps them by reference or as a copy. Any other full weights
    are refused, since the engine trains its base only. So every artifact without a manifest has the base's
    weights: ``train-from`` starts it fresh, and Spindle's sampler serves it as the base model.
    """

    facts: SpindleFullFacts

    def __init__(
        self,
        base_model: str | None,
        config: SpindleFullSettings,
        client: TinkerClient,
        exporter: CheckpointExporter,
        *,
        sampler: TinkerSampler | None = None,
    ) -> None:
        # The facts refuse a base model that is not the repo of the base; an empty one is the base's repo.
        facts = SpindleFullFacts.of(base_model, config)
        self._revision = facts.base
        self._exporter = exporter
        #: The content ID of the base's files, read from the Hub at the first import.
        self.base_checksum: str | None = None
        super().__init__(
            facts.model,
            config,
            # A Spindle deployment's engine trains the one model of its base.
            SingleModelClients(facts.model, client, sampler),
            facts=facts,
            score_centering=config.score_centering_settings,
        )

    def complete_artifact(self, checkpoint: TinkerCheckpoint, directory: Path) -> None:
        """Export the checkpoint's weights to the snapshot repo, and refer to the commit beside the manifest."""
        revision = self._exporter.export(checkpoint.state_path, self._revision)
        (directory / REFERENCE_FILE).write_text(json.dumps(revision.to_dict()) + "\n", encoding="utf-8")

    def start_at(self, directory: Path) -> TinkerCheckpoint | FreshStart:
        """A manifest that ``facts.validated`` takes, whatever it refers to; else a reference to the base, which starts
        fresh; else ``ValueError``."""
        if (directory / MANIFEST).is_file():
            return super().start_at(directory)
        revision = read_reference(directory)
        if revision != self._revision:
            named = "no Tinker checkpoint manifest" if revision is None else f"a reference to {revision.uri}"
            raise ValueError(f"the start {directory} holds {named}, not the base {self._revision.uri}")
        return FreshStart(self.facts.model)

    def check_remote_artifact(self, names: Mapping[str, JsonValue]) -> None:
        """What ``SpindleFullFacts.check_artifact`` left of an import: the manifest's state resolves on the service
        and its reference holds full weights on the Hub, or the files without a manifest are the base's files."""
        if "manifest" in names:
            super().check_remote_artifact(names)
            revision = HuggingFaceRevision.from_dict(names["weights"])
            weights = HuggingFaceRevisionFiles(revision.repo, revision.commit).paths()
            if "config.json" not in weights or not any(path.endswith(".safetensors") for path in weights):
                raise ValueError(f"{revision.uri} holds no full weights: config.json and safetensors")
        elif names["files"] != self.base_files_id():
            raise ValueError(
                f"the {self.facts.name} training component trains only its base {self._revision.uri}: an import of full "
                "weights holds the base's files, or a manifest of a full-parameter checkpoint of it"
            )

    def import_start(self, artifact_dir: Path) -> str:
        """A manifest's start, else the base start: every artifact of this component without a manifest has the base's
        files, since its base holds them and an import admits no other (``check_remote_artifact``). The base start follows the
        configuration; a root that refers to another base is refused."""
        if (artifact_dir / MANIFEST).exists():
            return self.import_manifest(artifact_dir)
        self.facts.check_base_files(artifact_dir)
        return self.base_start

    def base_files_id(self) -> str:
        """The content ID of the base's files on the Hub, listed once."""
        if self.base_checksum is None:
            self.base_checksum = HuggingFaceRevisionFiles(self._revision.repo, self._revision.commit).checksum()
        return self.base_checksum

    def close_resources(self) -> None:
        """Close the checkpoint exporter before releasing the underlying Tinker clients and state lock."""
        try:
            self._exporter.close()
        finally:
            super().close_resources()
