"""Tinker and Spindle full-parameter deployment definitions and runtime factories; no SDK import at discovery.

Tinker trains in the Reef server's process: ``TinkerTrainingComponent`` runs
each job. Serving is the deployment's ``inference`` section
(``reef.api.assembly.serving``). By default Tinker samples too
(``inference.serving: trainer``, ``reef.inference.tinker``). Reef's engines can
serve the checkpoints instead: they load each snapshot's adapter, which
``reef.integration.tinker.weights.TinkerSamplerWeights`` downloads from the manifest's
sampler path.

``spindle_full`` trains all the parameters on a Spindle deployment the same way
(``SpindleFullTrainingComponent``, RFC #996). Each snapshot refers to its
weights, which a Modal function exports to a Hugging Face repo, so Spindle's
sampler serves it by default and Reef's engines can load it too.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.core.config import config_arguments, parse_config_values
from reef.core.errors import DeployConfigError
from reef.core.weight_layout import ArtifactFormat
from reef.execution.executor.arguments import normalize_native_options
from reef.storage.data.job_data import JobDataKind
from reef.train.component import TrainingBackendFacts, TrainingComponent, TrainingComponentFactory
from reef.train.deployment import EngineWeights, InProcessTrainingDeployment
from reef.train.objectives import NO_RECIPE_OBJECTIVES, RecipeObjectives
from reef.train.tinker_backend.facts import SpindleFullFacts, TinkerFacts
from reef.train.tinker_backend.objectives import OBJECTIVES_KEY
from reef.train.tinker_backend.settings import SpindleFullSettings, TinkerServiceSettings, TinkerSettings

#: The key of a Tinker component config that holds the recipe's Tinker objectives (``RecipeObjectives.to_json``).
OBJECTIVES_CONFIG_KEY = "objectives"


def service_settings[T: TinkerServiceSettings](options: Mapping[str, Any], config_type: type[T]) -> T:
    """Parse ``training.options`` into ``config_type``, with the declared types (CLI and YAML values are text)."""
    values = {key.replace("-", "_"): value for key, value in normalize_native_options(options).items()}
    try:
        return config_type(
            **parse_config_values(config_arguments(config_type, prefix=("training", "options")), values)
        )
    except (TypeError, ValueError) as exc:
        raise DeployConfigError(f"training.options: {exc}") from exc


def tinker_settings(options: Mapping[str, Any]) -> TinkerSettings:
    """Parse ``training.options`` into the Tinker settings."""
    return service_settings(options, TinkerSettings)


class TinkerObjectivesDeployment(InProcessTrainingDeployment):
    """An in-process deployment whose component config also holds the recipe's Tinker objectives."""

    def component_config(
        self,
        settings: Mapping[str, Any],
        *,
        default_parameters: Mapping[JobDataKind, Mapping[str, Any]],
        objectives: Mapping[str, RecipeObjectives],
    ) -> dict[str, Any]:
        config = super().component_config(settings, default_parameters=default_parameters, objectives=objectives)
        if OBJECTIVES_CONFIG_KEY in config:
            raise DeployConfigError(f"training.options cannot set {OBJECTIVES_CONFIG_KEY}: the recipe declares them")
        return {**config, OBJECTIVES_CONFIG_KEY: objectives.get(OBJECTIVES_KEY, NO_RECIPE_OBJECTIVES).to_json()}


class TinkerObjectivesFactory(TrainingComponentFactory):
    """A factory of a ``TinkerObjectivesDeployment``: it parses its settings type, and keeps the objectives apart."""

    def parse_config(self, config: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
        objectives = config.get(OBJECTIVES_CONFIG_KEY, {})
        settings = {key: value for key, value in config.items() if key != OBJECTIVES_CONFIG_KEY}
        return {**super().parse_config(settings, environ), OBJECTIVES_CONFIG_KEY: objectives}

    @staticmethod
    def settings_values(config: Mapping[str, Any]) -> dict[str, Any]:
        """The settings fields of a parsed config: every key but ``type`` and the objectives."""
        return {key: value for key, value in config.items() if key not in ("type", OBJECTIVES_CONFIG_KEY)}

    @staticmethod
    def objectives(config: Mapping[str, Any]) -> RecipeObjectives:
        """The recipe's Tinker objectives of a parsed config."""
        return RecipeObjectives.from_json(config[OBJECTIVES_CONFIG_KEY])


class TinkerDeployment(TinkerObjectivesDeployment):
    """Train with Tinker in the Reef server; serve through Tinker's sampler unless the inference section says otherwise."""

    component_type = "reef.train.tinker_backend.launch:component_factory"
    requires_local_model = False
    default_serving = "trainer"

    def prepare(self, config: dict[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        tinker = tinker_settings(settings["training_backend_options"])
        if not os.environ.get(tinker.api_key_env, "").strip():
            raise DeployConfigError(f"Tinker requires the environment variable {tinker.api_key_env}")
        return super().prepare(config, settings)

    def trainer_serving_config(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        """Tinker's sampler, which serves each snapshot's manifest with the training settings' key and project."""
        tinker = tinker_settings(settings["training_backend_options"])
        return {
            "type": "tinker",
            "api_key_env": tinker.api_key_env,
            "project_id": tinker.project_id,
            "base_url": tinker.base_url,
            "timeout_s": tinker.inference_timeout_s,
        }

    def engine_weights(self, settings: Mapping[str, Any]) -> EngineWeights:
        """Each snapshot's adapter at its sampler path, downloaded into ``state_dir/sampler-weights``."""
        tinker = tinker_settings(settings["training_backend_options"])
        return EngineWeights(
            ArtifactFormat("adapter", tinker.lora_rank, ("all",)),
            {
                "module": "reef.integration.tinker.weights:TinkerSamplerWeights",
                "config": {
                    "cache_dir": str(Path(tinker.state_dir).expanduser() / "sampler-weights"),
                    "api_key_env": tinker.api_key_env,
                    "base_url": tinker.base_url,
                    "project_id": tinker.project_id,
                    "timeout_s": tinker.inference_timeout_s,
                },
            },
        )


class TinkerComponentFactory(TinkerObjectivesFactory):
    """Build the in-process Tinker training component."""

    kind = TinkerDeployment.component_type

    def config_type(self) -> type:
        return TinkerSettings

    def facts(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingBackendFacts:
        """The ``TinkerFacts`` of the config's settings: no SDK client, sampler or API key."""
        return TinkerFacts.of(model_path, TinkerSettings(**self.settings_values(config)))

    def __call__(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingComponent:
        from reef.integration.tinker.sampling import TinkerSDKSampler
        from reef.train.tinker_backend.client import TinkerSDKClient
        from reef.train.tinker_backend.component import TinkerTrainingComponent

        settings = TinkerSettings(**self.settings_values(config))
        key = environ.get(settings.api_key_env)
        if not key:
            raise ValueError(f"Tinker requires the environment variable {settings.api_key_env}")
        client = TinkerSDKClient(model_path, settings, key, lora_rank=settings.lora_rank, seed=settings.seed)
        sampler = None
        try:
            # The sampler of the component's own rollouts, for task jobs.
            sampler = TinkerSDKSampler(
                model_path,
                api_key=key,
                project_id=settings.project_id,
                base_url=settings.base_url,
                timeout_s=settings.inference_timeout_s,
            )
            return TinkerTrainingComponent(
                model_path, settings, client, sampler=sampler, objectives=self.objectives(config)
            )
        except BaseException:
            client.close()
            if sampler is not None:
                sampler.close()
            raise


component_factory = TinkerComponentFactory()


def spindle_full_settings(options: Mapping[str, Any]) -> SpindleFullSettings:
    """Parse ``training.options`` into the Spindle full-parameter settings."""
    return service_settings(options, SpindleFullSettings)


class SpindleFullDeployment(TinkerObjectivesDeployment):
    """Train all the parameters on a Spindle deployment in the Reef server; serve through Spindle's sampler.

    The deployment's model is the base's repo (``training.options.base``), which the Spindle deployment's
    full-parameter engine names as its ``model``.
    """

    component_type = "reef.train.tinker_backend.launch:spindle_full_component_factory"
    requires_local_model = False
    default_serving = "trainer"

    def prepare(self, config: dict[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        spindle = spindle_full_settings(settings["training_backend_options"])
        if not os.environ.get(spindle.api_key_env, "").strip():
            raise DeployConfigError(f"Spindle requires the environment variable {spindle.api_key_env}")
        return super().prepare(config, settings)

    def trainer_serving_config(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        """Spindle's sampler, which serves each full-parameter snapshot with the training settings' key."""
        spindle = spindle_full_settings(settings["training_backend_options"])
        return {
            "type": "tinker",
            "api_key_env": spindle.api_key_env,
            "project_id": spindle.project_id,
            "base_url": spindle.base_url,
            "timeout_s": spindle.inference_timeout_s,
            "parameterization": "full",
        }


class SpindleFullComponentFactory(TinkerObjectivesFactory):
    """Build the in-process Spindle full-parameter training component."""

    kind = SpindleFullDeployment.component_type

    def config_type(self) -> type:
        return SpindleFullSettings

    def facts(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingBackendFacts:
        """The ``SpindleFullFacts`` of the config's settings: no SDK client, sampler, exporter or API key."""
        return SpindleFullFacts.of(model_path, SpindleFullSettings(**self.settings_values(config)))

    def __call__(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingComponent:
        from reef.integration.tinker.sampling import TinkerSDKSampler
        from reef.train.tinker_backend.client import TinkerSDKClient
        from reef.train.tinker_backend.full import SpindleFullTrainingComponent
        from reef.train.tinker_backend.spindle_export import ModalCheckpointExporter

        settings = SpindleFullSettings(**self.settings_values(config))
        key = environ.get(settings.api_key_env)
        if not key:
            raise ValueError(f"Spindle requires the environment variable {settings.api_key_env}")
        client = TinkerSDKClient(model_path, settings, key, lora_rank=None)
        sampler = None
        try:
            # The sampler of the component's own rollouts, for task jobs.
            sampler = TinkerSDKSampler(
                model_path,
                api_key=key,
                project_id=settings.project_id,
                base_url=settings.base_url,
                timeout_s=settings.inference_timeout_s,
            )
            return SpindleFullTrainingComponent(
                model_path,
                settings,
                client,
                ModalCheckpointExporter(settings),
                sampler=sampler,
                objectives=self.objectives(config),
            )
        except BaseException:
            client.close()
            if sampler is not None:
                sampler.close()
            raise


spindle_full_component_factory = SpindleFullComponentFactory()
