"""The Spindle full-parameter deployment definition and runtime factory; no SDK import at discovery.

``spindle_full`` trains all the parameters on a Spindle deployment in the Reef server
(``SpindleFullTrainingComponent``, RFC #996), with Tinker's job loop. Each snapshot
refers to its weights, which a Modal function exports to a Hugging Face repo, so
Spindle's sampler serves it by default and Reef's engines can load it too.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from reef.core.errors import DeployConfigError
from reef.train.component import TrainingBackendFacts, TrainingComponent, TrainingComponentFactory
from reef.train.deployment import InProcessTrainingDeployment
from reef.train.spindle_backend.facts import SpindleFullFacts
from reef.train.spindle_backend.settings import SpindleFullSettings
from reef.train.tinker_backend.launch import service_settings, settings_values


def spindle_full_settings(options: Mapping[str, Any]) -> SpindleFullSettings:
    """Parse ``training.options`` into the Spindle full-parameter settings."""
    return service_settings(options, SpindleFullSettings)


class SpindleFullDeployment(InProcessTrainingDeployment):
    """Train all the parameters on a Spindle deployment in the Reef server; serve through Spindle's sampler.

    The deployment's model is the base's repo (``training.options.base``), which the Spindle deployment's
    full-parameter engine names as its ``model``; ``inference.model-path`` may be left unset (``configured_model``).
    """

    component_type = "reef.train.spindle_backend.launch:spindle_full_component_factory"
    requires_local_model = False
    default_serving = "trainer"

    def prepare(self, config: dict[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        spindle = spindle_full_settings(settings["training_backend_options"])
        if not os.environ.get(spindle.api_key_env, "").strip():
            raise DeployConfigError(f"Spindle requires the environment variable {spindle.api_key_env}")
        return super().prepare(config, settings)

    def configured_model(self, settings: Mapping[str, Any]) -> str | None:
        """The repository of ``training.options.base``."""
        return spindle_full_settings(settings["training_backend_options"]).base_revision.repo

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


class SpindleFullComponentFactory(TrainingComponentFactory):
    """Build the in-process Spindle full-parameter training component."""

    kind = SpindleFullDeployment.component_type

    def config_type(self) -> type:
        return SpindleFullSettings

    def facts(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingBackendFacts:
        """The ``SpindleFullFacts`` of the config's settings: no SDK client, sampler, exporter or API key."""
        return SpindleFullFacts.of(model_path, SpindleFullSettings(**settings_values(config)))

    def __call__(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingComponent:
        from reef.integration.tinker.sampling import TinkerSDKSampler
        from reef.train.spindle_backend.component import SpindleFullTrainingComponent
        from reef.train.spindle_backend.export import ModalCheckpointExporter
        from reef.train.tinker_backend.client import TinkerSDKClient

        settings = SpindleFullSettings(**settings_values(config))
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
            )
        except BaseException:
            client.close()
            if sampler is not None:
                sampler.close()
            raise


spindle_full_component_factory = SpindleFullComponentFactory()
