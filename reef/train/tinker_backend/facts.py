"""What the backends on a Tinker-compatible service state from their settings alone, without a client.

``TinkerServiceFacts`` is what every such backend states about the checkpoints and jobs of Tinker's job loop
(``TinkerJobComponent``). ``TinkerFacts`` is the Tinker backend's own value; Spindle's is
``reef.train.spindle_backend.facts.SpindleFullFacts``. Each component holds its value and answers from it. The
module imports no Tinker SDK, so control and inference read the facts without one.
"""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from reef.artifact.base_root import BASE_FILE, MODEL_INPUT, BaseRoot, base_root_of, read_base_root
from reef.artifact.files import ArtifactFiles
from reef.artifact.repository import DefaultStart
from reef.core.values import JsonValue
from reef.core.weight_layout import ArtifactFormat
from reef.integration.tinker.checkpoint import MANIFEST
from reef.storage.data.job_data import JobDataKind
from reef.train.component import ScenarioRoot, TrainingBackendFacts
from reef.train.tinker_backend.checkpoints import TinkerCheckpoint
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm
from reef.train.tinker_backend.parameters import TinkerJobDefaults, tinker_parameters_schema
from reef.train.tinker_backend.settings import TinkerSettings


class TinkerServiceFacts(TrainingBackendFacts):
    """The facts of a backend that trains on a Tinker-compatible service with Tinker's job loop.

    Values: ``model`` is the deployment's non-empty base model, or None for a deployment that names none, whose
    scenarios each name theirs. ``service`` is the base URL of the service, or None for hosted Tinker. ``defaults``
    are the deployment's default job parameters. A subclass is a frozen dataclass that holds these three fields.

    The members are those of ``TrainingBackendFacts``, and three more. ``validated(checkpoint)`` returns
    ``checkpoint`` when this backend trains it, else raises ``ValueError``. ``checkpoint_in(directory)`` is the
    validated checkpoint of the manifest in ``directory``; it raises ``ValueError`` without a manifest. Every job
    kind takes the Tinker job parameters (``parameters_schema``), with ``defaults`` (``job_defaults``). The backend
    runs the ``TinkerAlgorithm`` classes (``algorithm_backend`` is ``tinker``), and its built-in algorithms are the
    names of Tinker's ``BUILTIN_ALGORITHMS``.

    Purpose: ``TinkerJobComponent`` holds one and answers from it; ``TinkerFacts`` and ``SpindleFullFacts`` are
    the subclasses.
    """

    model: str | None
    service: str | None
    defaults: TinkerJobDefaults

    @property
    def algorithm_backend(self) -> str:
        return TinkerAlgorithm.backend

    @property
    def builtin_algorithms(self) -> frozenset[str]:
        return frozenset(BUILTIN_ALGORITHMS)

    def parameters_schema(self, kind: JobDataKind) -> dict[str, Any]:
        return tinker_parameters_schema(kind)

    def job_defaults(self, kind: JobDataKind) -> Mapping[str, Any]:
        return self.defaults.parameters

    @abstractmethod
    def validated(self, checkpoint: TinkerCheckpoint) -> TinkerCheckpoint:
        """``checkpoint`` when this backend trains it; ``ValueError`` otherwise."""

    def checkpoint_in(self, directory: Path) -> TinkerCheckpoint:
        """The checkpoint of the manifest in ``directory``, validated; ``ValueError`` without a manifest."""
        if not (directory / MANIFEST).exists():
            raise ValueError(f"artifact is missing {MANIFEST}")
        return self.validated(TinkerCheckpoint.read(directory))


@dataclass(frozen=True)
class TinkerFacts(TinkerServiceFacts):
    """The facts of one Tinker deployment, which trains a LoRA of each scenario's model on ``service``.

    Values: ``model`` is the deployment's non-empty base model, the model of a scenario that names none, or None
    for a deployment that names none. ``service`` is the base URL of the Tinker-compatible service,
    None for hosted Tinker. ``lora_rank`` is a positive int. ``defaults`` are the deployment's default job
    parameters, with which ``job_defaults`` answers for every kind.

    The members are those of ``TinkerServiceFacts``. A snapshot holds only its checkpoint manifest, so
    ``artifact_format`` is None. Each job trains from its own start, so scenarios and the jobs of one scenario
    share the component. A scenario names its model (``trains_scenario_models``): ``model_start(model)`` is a base
    root of ``default_start_inputs`` with that model. ``validated(checkpoint)`` returns ``checkpoint`` when it is a
    LoRA of ``lora_rank`` that ``service`` holds, of any model, else raises ``ValueError``.
    ``checkpoint_in(directory)`` is the validated checkpoint of the manifest in ``directory``. ``default_start`` is
    a base root of ``default_start_inputs`` (``reef.artifact.base_root``): a job from it trains a new LoRA of
    ``model``; ``ValueError`` when ``model`` is None. ``base_root_in(directory)`` is the base root that
    ``directory`` holds, or None; it raises ``ValueError`` for a base root of other inputs than
    ``default_start_inputs`` apart from the model. ``check_root_start`` and ``check_import_start`` accept files that
    are such a base root or hold a manifest that ``validated`` takes. ``check_artifact`` accepts such a base root
    (``is_own_base_root``) with nothing left to check. For a manifest that ``validated`` takes it returns
    ``{"manifest": <the manifest>}``, whose state path the component looks up on the service
    (``TinkerJobComponent.check_remote_artifact``).

    Purpose: ``TinkerComponentFactory.facts`` makes one from the deployment's ``TinkerSettings`` (``of``);
    ``TinkerTrainingComponent`` makes one from the same settings and answers from it.
    """

    model: str | None
    service: str | None
    lora_rank: int
    defaults: TinkerJobDefaults

    def __post_init__(self) -> None:
        if not isinstance(self.defaults, TinkerJobDefaults):
            raise TypeError("TinkerFacts.defaults must be a TinkerJobDefaults")
        if self.model is not None and (not isinstance(self.model, str) or not self.model):
            raise ValueError("TinkerFacts.model must be a non-empty string or None")
        if self.service is not None and (not isinstance(self.service, str) or not self.service):
            raise ValueError("TinkerFacts.service must be a non-empty string or None")
        if isinstance(self.lora_rank, bool) or not isinstance(self.lora_rank, int) or self.lora_rank <= 0:
            raise ValueError("TinkerFacts.lora_rank must be a positive int")

    @classmethod
    def of(cls, model: str | None, settings: TinkerSettings) -> Self:
        """The facts of the component whose deployment names ``model`` (None or empty: no model), with ``settings``."""
        return cls(model or None, settings.base_url, settings.lora_rank, TinkerJobDefaults.of(settings))

    @property
    def name(self) -> str:
        return "tinker"

    @property
    def artifact_format(self) -> ArtifactFormat | None:
        return None

    @property
    def shares_scenarios(self) -> bool:
        return True

    @property
    def concurrent_jobs(self) -> bool:
        return True

    @property
    def default_start_inputs(self) -> Mapping[str, str]:
        """The model, when the deployment names one, the rank, and the service, when the deployment names one."""
        inputs = {} if self.model is None else {MODEL_INPUT: self.model}
        inputs["lora_rank"] = str(self.lora_rank)
        if self.service is not None:
            inputs["service"] = self.service
        return inputs

    def default_start(self) -> DefaultStart:
        """A base root of ``default_start_inputs``: the untrained LoRA leaves the base model's outputs unchanged.

        ``ValueError`` when the deployment names no model: each scenario then starts from ``model_start``.
        """
        if self.model is None:
            raise ValueError("this Tinker deployment names no model, so each scenario names its model")
        return self.model_start(self.model)

    @property
    def trains_scenario_models(self) -> bool:
        """True: each job creates or restores the LoRA of its start's base model on the service."""
        return True

    def model_start(self, model: str) -> DefaultStart:
        """A base root of ``default_start_inputs`` with ``model`` as the model."""
        inputs = {**self.default_start_inputs, MODEL_INPUT: model}
        return DefaultStart(files={BASE_FILE: BaseRoot(inputs).to_text()}, inputs=inputs)

    def validated(self, checkpoint: TinkerCheckpoint) -> TinkerCheckpoint:
        checkpoint.check_compatible(checkpoint.base_model, service=self.service)
        if checkpoint.lora_rank != self.lora_rank:
            raise ValueError(
                f"the Tinker checkpoint is no rank {self.lora_rank} LoRA of {checkpoint.base_model}: "
                f"its rank is {checkpoint.lora_rank}"
            )
        return checkpoint

    def check_base_root(self, base: BaseRoot) -> None:
        """Raise ``ValueError`` unless ``base``'s inputs are ``default_start_inputs`` with any model: it stands for
        another rank or service than this deployment's."""
        base.check_inputs(self.model_start(base.model).inputs)

    def base_root_in(self, directory: Path) -> BaseRoot | None:
        """The base root that the artifact in ``directory`` is, or None for an artifact without ``BASE_FILE``.

        Raise ``ValueError`` when the file is not readable, or when its inputs are other than
        ``default_start_inputs`` apart from the model (``check_base_root``).
        """
        base = read_base_root(directory)
        if base is not None:
            self.check_base_root(base)
        return base

    def is_own_base_root(self, files: ArtifactFiles) -> bool:
        """Whether ``files`` are a base root of ``default_start_inputs`` with any model (``check_base_root``);
        ``ValueError`` for a base root that is not readable, holds other files, or has other inputs."""
        base = base_root_of(files)
        if base is None:
            return False
        self.check_base_root(base)
        return True

    @property
    def start_files(self) -> tuple[str, ...]:
        """The base root's file and the checkpoint's manifest: a Tinker checkpoint holds no weights."""
        return (BASE_FILE, MANIFEST)

    def check_root_start(self, root: ScenarioRoot) -> None:
        self.check_import_start(root.local_directory())

    def check_import_start(self, artifact_dir: Path) -> None:
        if self.base_root_in(artifact_dir) is None:
            self.checkpoint_in(artifact_dir)

    def check_artifact(self, files: ArtifactFiles) -> Mapping[str, JsonValue] | None:
        if self.is_own_base_root(files):
            return None
        return {"manifest": self.validated(manifest_of(files)).to_dict()}


def manifest_of(files: ArtifactFiles) -> TinkerCheckpoint:
    """The checkpoint of the manifest that ``files`` hold; ``ValueError`` without a readable manifest."""
    if MANIFEST not in files.paths():
        raise ValueError(f"a Tinker artifact holds {MANIFEST}")
    try:
        return TinkerCheckpoint.from_dict(json.loads(files.read_bytes(MANIFEST)))
    except (TypeError, ValueError) as exc:
        # A manifest from outside Reef may have any shape; ``from_dict`` refuses unknown fields with TypeError.
        raise ValueError(f"{MANIFEST} is no Tinker checkpoint manifest: {exc}") from exc


__all__ = ["TinkerFacts", "TinkerServiceFacts"]
