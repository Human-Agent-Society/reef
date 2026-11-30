"""Lightweight training deployment contracts, separate from model execution."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.core.weight_layout import ArtifactFormat, ArtifactWeights
from reef.execution.executor.arguments import normalize_native_options
from reef.storage.data.job_data import JobDataKind
from reef.train.component import training_component_factory_for
from reef.train.objectives import RecipeObjectives

#: The ``inference.backend`` that runs no engine: no weights leave the trainer and no request is served.
NO_INFERENCE_BACKEND = "none"

#: Who serves a deployment's checkpoints: inference engines, or the training backend itself.
DefaultServing = Literal["engines", "trainer"]


@dataclass(frozen=True)
class EngineWeights:
    """How Reef's engines serve snapshots that hold no weight files: what they load, and the plugin that fetches it.

    Values: ``artifact_format`` is the format of the files that ``weights`` gives for each snapshot. ``weights`` is a
    ``ArtifactWeights`` plugin reference, ``package.module:ClassName`` or a module and config. Purpose: a training
    deployment returns it from ``engine_weights``; the serving assembly writes both into the engine runtime's
    config.
    """

    artifact_format: ArtifactFormat
    weights: str | Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_format, ArtifactFormat):
            raise TypeError("EngineWeights.artifact_format must be a ArtifactFormat")
        ArtifactWeights.reference(self.weights, setting="EngineWeights.weights")


class TrainingDeployment(ABC):
    """Lightweight integration definition; preparation never allocates model resources.

    ``default_serving`` is the serving of a deployment that names none and
    sets no engine setting: ``engines`` or ``trainer``. A subclass that sets
    another value is refused when the class is defined.
    ``requires_local_model`` is whether the host needs the model on disk when
    no local engine serves it. A hosted integration sets False, and deployment
    resolution then keeps the model identifier as written.
    ``takes_objective_options`` is whether the integration takes the options of the recipe's objective
    (``recipe.objective``); ``reef serve`` refuses them for one that does not.
    """

    requires_local_model: bool = True
    supports_teacher_engine: bool = False
    takes_objective_options: bool = False
    default_serving: DefaultServing = "engines"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.default_serving not in get_args(DefaultServing):
            raise TypeError(
                f"{cls.__name__}.default_serving must be one of {get_args(DefaultServing)}, "
                f"got {cls.default_serving!r}"
            )

    @abstractmethod
    def prepare(self, config: dict[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        """Validate integration inputs and describe the processes that the Reef server depends on.

        Bind derived component values in config, using existing process definitions
        for any children. Return an empty tuple for an in-process runtime.
        """

    @abstractmethod
    def component_config(
        self,
        settings: Mapping[str, Any],
        *,
        default_parameters: Mapping[JobDataKind, Mapping[str, Any]],
        objectives: Mapping[str, RecipeObjectives],
    ) -> dict[str, Any]:
        """Describe the training component for ``build_training_component``, without constructing it.

        The config's ``type`` is the dotted reference of the component's ``TrainingComponentFactory``.

        ``default_parameters`` is the recipe's ``configured_parameters``, opaque to Reef: a backend that starts its
        workers with one method reads its own parameters there. ``objectives`` is the recipe's
        ``WeightTrainingRecipe.objectives``: a backend puts its own entry in the config, so that its component
        resolves the recipe's objective names. Both are empty when no recipe is selected yet.
        """

    def http_environment(self, settings: Mapping[str, Any]) -> Mapping[str, str]:
        """Variables the Reef server process gets, where the training component runs.

        Values may name ``${endpoints.<process>}`` of a process that
        :meth:`prepare` returned; ``reef serve`` resolves them before it starts
        the Reef server.
        """
        return {}

    def trainer_serving_config(self, settings: Mapping[str, Any]) -> dict[str, Any] | None:
        """The runtime config of the backend's own serving (``inference.serving: trainer``), or None without one."""
        return None

    def engine_weights(self, settings: Mapping[str, Any]) -> EngineWeights | None:
        """How Reef's engines (``inference.serving: engines``) get weights for snapshots that hold none, or None.

        Reef asks only when the training component's ``artifact_format`` is ``None``. The default is None: engines
        cannot serve such snapshots.
        """
        return None


class InProcessTrainingDeployment(TrainingDeployment):
    """An integration whose training component factory builds its training component in process.

    Subclasses name their ``component_type``, the dotted reference of a
    ``TrainingComponentFactory``. The factory owns option parsing and imports
    its execution dependencies only when it builds the component.
    """

    component_type: str

    def prepare(self, config: dict[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        if {"ray_address", "ray_namespace"} & config["reef"].keys() or "training" in config.get("execution", {}):
            raise DeployConfigError(
                "in-process training owns its execution; remove Ray and training executor settings"
            )
        try:
            factory = training_component_factory_for(self.component_type)
            # Use the component's schema for both CLI and YAML options, without a model.
            factory.parse_config(self.component_config(settings, default_parameters={}, objectives={}), os.environ)
        except RuntimeConfigError as exc:
            raise DeployConfigError(str(exc)) from exc
        return ()

    def component_config(
        self,
        settings: Mapping[str, Any],
        *,
        default_parameters: Mapping[JobDataKind, Mapping[str, Any]],
        objectives: Mapping[str, RecipeObjectives],
    ) -> dict[str, Any]:
        options = {
            key.replace("-", "_"): value
            for key, value in normalize_native_options(settings["training_backend_options"]).items()
        }
        managed = {"type", "model_path", "inference_timeout_s", "train_timeout_s", "connect"}
        if managed & options.keys():
            raise DeployConfigError("training.options cannot override managed runtime fields")
        return {
            **options,
            "type": self.component_type,
            "inference_timeout_s": settings["inference_timeout_s"],
            "train_timeout_s": settings["train_timeout_s"],
        }
