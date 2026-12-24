"""The Tinker deployment definition and runtime factory; no SDK import at discovery.

Tinker trains in the Reef server's process: ``TinkerTrainingComponent`` runs
each job. Serving is the deployment's ``inference`` section
(``reef.deploy.server.serving``). By default Tinker samples too
(``inference.serving: trainer``, ``reef.inference.tinker``). Reef's engines can
serve the checkpoints instead: they load each snapshot's adapter, which
``reef.integration.tinker.weights.TinkerSamplerWeights`` downloads from the manifest's
sampler path.

``service_settings``, ``settings_values`` and ``TinkerServiceDeployment`` are shared with Spindle's
full-parameter deployment (``reef.train.spindle_backend.launch``).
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
from reef.train.component import TrainingBackendFacts, TrainingComponent, TrainingComponentFactory
from reef.train.deployment import EngineWeights, InProcessTrainingDeployment
from reef.train.tinker_backend.facts import TinkerFacts
from reef.train.tinker_backend.settings import TinkerServiceSettings, TinkerSettings


def service_settings[T: TinkerServiceSettings](options: Mapping[str, Any], config_type: type[T]) -> T:
    """Parse ``training.options`` into ``config_type``, with the declared types (CLI and YAML values are text)."""
    values = {key.replace("-", "_"): value for key, value in normalize_native_options(options).items()}
    try:
        return config_type(
            **parse_config_values(config_arguments(config_type, prefix=("training", "options")), values)
        )
    except (TypeError, ValueError) as exc:
        raise DeployConfigError(f"training.options: {exc}") from exc


def settings_values(config: Mapping[str, Any]) -> dict[str, Any]:
    """The settings fields of a parsed component config: every key but ``type``."""
    return {key: value for key, value in config.items() if key != "type"}


class TinkerServiceDeployment[T: TinkerServiceSettings](InProcessTrainingDeployment):
    """A deployment that trains on a Tinker-compatible service in the Reef server and serves through its sampler.

    Values: the class attributes describe the service. ``service_name`` names it in errors. ``settings_type`` is the
    class of its ``training.options``. ``parameterization`` is the sampler's ``parameterization`` value, or None to
    leave the key out of the sampler's configuration.
    Purpose: ``TinkerDeployment`` and ``SpindleFullDeployment`` subclass it; the deployment assembly calls ``prepare``
    and ``trainer_serving_config``.
    """

    service_name: str
    settings_type: type[T]
    parameterization: str | None = None

    def service_settings(self, settings: Mapping[str, Any]) -> T:
        """Parse the deployment's ``training.options`` into ``settings_type``."""
        return service_settings(settings["training_backend_options"], self.settings_type)

    def prepare(self, config: dict[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        """Raise ``DeployConfigError`` when the API key's environment variable is unset or blank."""
        service = self.service_settings(settings)
        if not os.environ.get(service.api_key_env, "").strip():
            raise DeployConfigError(f"{self.service_name} requires the environment variable {service.api_key_env}")
        return super().prepare(config, settings)

    def trainer_serving_config(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        """The service's sampler, which serves each snapshot with the training settings' key and project."""
        service = self.service_settings(settings)
        serving: dict[str, Any] = {
            "type": "tinker",
            "api_key_env": service.api_key_env,
            "project_id": service.project_id,
            "base_url": service.base_url,
            "timeout_s": service.inference_timeout_s,
        }
        if self.parameterization is not None:
            serving["parameterization"] = self.parameterization
        return serving


class TinkerDeployment(TinkerServiceDeployment[TinkerSettings]):
    """Train with Tinker in the Reef server; serve through Tinker's sampler unless the inference section says otherwise.

    Each scenario trains a LoRA of the model that it names, so the deployment may name no model.
    """

    component_type = "reef.train.tinker_backend.launch:component_factory"
    requires_local_model = False
    trains_scenario_models = True
    default_serving = "trainer"
    service_name = "Tinker"
    settings_type = TinkerSettings

    def engine_weights(self, settings: Mapping[str, Any]) -> EngineWeights:
        """Each snapshot's adapter at its sampler path, downloaded into ``state_dir/sampler-weights``."""
        tinker = self.service_settings(settings)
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


class TinkerComponentFactory(TrainingComponentFactory):
    """Build the in-process Tinker training component."""

    kind = TinkerDeployment.component_type

    def config_type(self) -> type:
        return TinkerSettings

    def facts(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingBackendFacts:
        """The ``TinkerFacts`` of the config's settings: no SDK client, sampler or API key."""
        return TinkerFacts.of(model_path, TinkerSettings(**settings_values(config)))

    def __call__(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingComponent:
        from reef.train.tinker_backend.client import TinkerSDKModelClients
        from reef.train.tinker_backend.component import TinkerTrainingComponent

        settings = TinkerSettings(**settings_values(config))
        key = environ.get(settings.api_key_env)
        if not key:
            raise ValueError(f"Tinker requires the environment variable {settings.api_key_env}")
        # The clients of each job's model, with the sampler of the component's own rollouts for task jobs.
        return TinkerTrainingComponent(model_path or None, settings, TinkerSDKModelClients(settings, key))


component_factory = TinkerComponentFactory()
