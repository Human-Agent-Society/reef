"""How a weight-training deployment serves its snapshots, from its ``inference`` settings alone.

The serving runtime is chosen and configured here, not by the training
backend. ``serving_mode`` reads ``inference.serving`` (or its default), and
``serving_runtime_config`` writes the runtime config that the Reef server
builds from the training backend's ``ArtifactFormat``, which the engines need:
the training component's, or the backend's facts' in a process that builds no
component. The training backend contributes only its
default mode and, for ``trainer`` serving, the config of its own serving
runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from reef.config.settings import ServiceSettings
from reef.core.errors import DeployConfigError
from reef.core.weight_layout import ArtifactFormat
from reef.execution.executor.arguments import MANAGED_ENGINE_OPTIONS, native_arguments, normalize_native_options
from reef.execution.executor.config import role_executor_settings
from reef.inference.contracts import InferenceHandler
from reef.inference.deployment import BUILTIN_ENGINES
from reef.train.deployment import NO_INFERENCE_BACKEND, TrainingDeployment

#: Reef's engines on an inference component serve the snapshots.
ENGINES = "engines"
#: The training backend's own serving runtime serves them, such as Tinker's sampler.
TRAINER = "trainer"
#: Nothing serves; the deployment trains on uploaded or imported data.
NONE = "none"

#: Native options that Reef sets itself for a serving engine, in SGLang's names: the managed engine's,
#: and the adapter table that the artifact format and inference.max-loaded-adapters set.
INFERENCE_RESERVED_OPTIONS = MANAGED_ENGINE_OPTIONS | {
    "enable-lora",
    "max-lora-rank",
    "max-loaded-loras",
    "max-loras-per-batch",
    "lora-target-modules",
}

#: The adapters that an engine keeps loaded without ``inference.max-loaded-adapters``: the served one and its successor.
DEFAULT_LOADED_ADAPTERS = 2

#: The settings that configure Reef's engines, with their public names.
ENGINE_SETTINGS = (
    ("inference_backend", "inference.backend"),
    ("inference_num_gpus", "inference.num-gpus"),
    ("tensor_parallel_size", "inference.tensor-parallel-size"),
    ("inference_options", "inference.options"),
    ("inference_profiles", "inference.profiles"),
    ("inference_remote", "inference.remote"),
    ("inference_handler_factory", "inference.handler-factory"),
    ("inference_handler_config", "inference.handler-config"),
)


def inference_handler_factory_for(reference: str | None) -> type[InferenceHandler] | None:
    """The ``InferenceHandler`` class that ``inference.handler-factory`` names as ``package.module:ClassName``.

    None without the setting. Raise ``PluginConfigError`` for a reference that names no such class.
    """
    if reference is None:
        return None
    return InferenceHandler.resolve_class(reference, setting="inference.handler-factory")


def configured_engine_settings(settings: ServiceSettings) -> list[str]:
    """The public names of the engine settings that ``settings`` sets."""
    values = asdict(settings)
    configured = [name for key, name in ENGINE_SETTINGS if values[key] not in (None, {}, False)]
    # One adapter asks nothing of the engines, so a deployment that pins it keeps its serving.
    if settings.inference_max_loaded_adapters not in (None, 1):
        configured.append("inference.max-loaded-adapters")
    if settings.inference_prefix_sharing is not None:
        configured.append("inference.prefix-sharing")
    return configured


def serving_mode(settings: ServiceSettings, backend: TrainingDeployment) -> str:
    """The serving of a weight-training deployment: ``engines``, ``trainer``, ``none`` or a ``module:Factory``.

    ``inference.serving`` names it. Without it, ``inference.backend: none``
    serves nothing, any engine setting selects ``engines``, and otherwise the
    training backend's ``default_serving`` applies. Raise
    ``DeployConfigError`` for a mode that the settings contradict: engine
    settings without ``engines``, ``trainer`` for a backend without its own
    serving, or another unknown name.
    """
    selected = settings.inference_serving
    configured = configured_engine_settings(settings)
    if settings.inference_backend == NO_INFERENCE_BACKEND:
        if selected not in (None, NONE):
            raise DeployConfigError(f"inference.backend: none serves nothing; remove inference.serving: {selected}")
        return NONE
    if selected is None:
        selected = ENGINES if configured else backend.default_serving
    if selected not in (ENGINES, TRAINER, NONE) and ":" not in selected:
        raise DeployConfigError(
            f"inference.serving must be engines, trainer, none or module:Factory, not {selected!r}"
        )
    if selected != ENGINES and configured:
        raise DeployConfigError(f"inference.serving: {selected} runs no Reef engine; remove {', '.join(configured)}")
    if selected == TRAINER and backend.trainer_serving_config(asdict(settings)) is None:
        raise DeployConfigError("inference.serving: trainer needs a training backend that serves its own snapshots")
    if ":" not in selected and settings.inference_serving_config:
        raise DeployConfigError("inference.serving-config configures a module:Factory serving runtime only")
    return selected


@dataclass(frozen=True)
class EngineProfile:
    """The shape of one engine group: its GPUs, its tensor-parallel size and its native options.

    Values: ``name`` is non-empty. ``num_gpus`` and ``tensor_parallel_size`` are positive, and ``num_gpus`` is a
    multiple of ``tensor_parallel_size``: the group runs ``num_gpus // tensor_parallel_size`` engines.
    ``options`` holds the engine's native options by name without leading dashes, without the names that Reef
    sets itself (``INFERENCE_RESERVED_OPTIONS``). Construction raises ``ValueError`` for any other value, with a
    message that names the field as the profile writes it.

    Purpose: ``engine_profile`` reads it from the deployment's ``inference`` settings; ``prepare_engine_serving``
    stores it in ``inference.profiles``, and ``serving_runtime_config`` gives it to the serving runtime.
    """

    name: str
    num_gpus: int
    tensor_parallel_size: int
    options: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a profile needs a name")
        for setting, value in (("num-gpus", self.num_gpus), ("tensor-parallel-size", self.tensor_parallel_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{setting} must be positive")
        if self.num_gpus % self.tensor_parallel_size:
            raise ValueError("num-gpus must be divisible by tensor-parallel-size")
        if not isinstance(self.options, Mapping):
            raise ValueError("options must be an object")
        try:
            # Only the full batch flag is configurable. Keep its abbreviations reserved.
            other = {name: value for name, value in self.options.items() if name != "max-loras-per-batch"}
            native_arguments(other, reserved=set(INFERENCE_RESERVED_OPTIONS))
        except DeployConfigError as exc:
            raise ValueError(f"options: {exc}") from exc
        if any(name.startswith("sglang-") for name in self.options):
            raise ValueError("options use native SGLang names without the sglang- prefix")

    def to_dict(self) -> dict[str, Any]:
        """The profile as ``inference.profiles`` holds it, without its name, which is the key."""
        return {
            "num_gpus": self.num_gpus,
            "tensor_parallel_size": self.tensor_parallel_size,
            "options": dict(self.options),
        }


def engine_profile(settings: ServiceSettings) -> EngineProfile:
    """The one engine profile of ``settings``: the entry of ``inference.profiles``, or else ``default``, which the
    top-level ``inference.num-gpus``, ``tensor-parallel-size`` and ``options`` describe.

    A profile's ``tensor-parallel-size`` defaults to 1 and its ``num-gpus`` to that size. Raise
    ``DeployConfigError`` for more than one profile, for a profile beside the top-level ``tensor-parallel-size`` or
    ``options``, and for a profile that ``EngineProfile`` refuses; the message names the setting as the deployment
    file writes it.
    """
    profiles = settings.inference_profiles
    if not profiles:
        parallel_size = 1 if settings.tensor_parallel_size is None else settings.tensor_parallel_size
        try:
            return EngineProfile(
                "default",
                parallel_size if settings.inference_num_gpus is None else settings.inference_num_gpus,
                parallel_size,
                normalize_native_options(settings.inference_options),
            )
        except ValueError as exc:
            raise DeployConfigError(f"inference.{exc}") from exc
    if len(profiles) > 1:
        raise DeployConfigError(
            "inference.profiles names one profile: choosing a profile for each artifact is not supported yet"
        )
    if settings.tensor_parallel_size is not None or settings.inference_options:
        raise DeployConfigError(
            "with inference.profiles, set tensor-parallel-size and options in the profile, not in inference"
        )
    ((name, value),) = profiles.items()
    setting = f"inference.profiles.{name}"
    if not isinstance(value, Mapping):
        raise DeployConfigError(f"{setting} must be an object")
    values = {str(key).replace("-", "_"): item for key, item in value.items()}
    if unknown := sorted(set(values) - {"num_gpus", "tensor_parallel_size", "options"}):
        raise DeployConfigError(f"{setting} has unknown fields: {', '.join(unknown)}")
    parallel_size = values.get("tensor_parallel_size", 1)
    options = values.get("options", {})
    if not isinstance(options, Mapping):
        raise DeployConfigError(f"{setting}.options must be an object")
    try:
        return EngineProfile(
            str(name), values.get("num_gpus", parallel_size), parallel_size, normalize_native_options(options)
        )
    except ValueError as exc:
        raise DeployConfigError(f"{setting}.{exc}") from exc


def prepare_engine_serving(config: dict[str, Any], settings: ServiceSettings) -> None:
    """Check the engine settings and record their resolved values in ``config["reef"]``.

    Each engine group runs the deployment's profile (``engine_profile``). ``inference.num-gpus`` resolves to the GPUs
    of the inference component that ``reef serve`` starts on this host: with a profile it defaults to the profile's
    ``num-gpus`` and must hold at least one group; without one it is the group's own count. The engines keep each
    request on the weights that it selected, so ``inference.backend`` is ``sglang`` (the default) or ``vllm``, and a
    vLLM group runs one engine. The resolved settings hold the profile under its name in ``inference.profiles``, and
    no top-level ``tensor-parallel-size`` or ``options``, so a second call resolves the same values. Raise
    ``DeployConfigError`` for anything else.
    """
    profile = engine_profile(settings)
    component_gpus = (
        profile.num_gpus
        if settings.inference_num_gpus is None or not settings.inference_profiles
        else settings.inference_num_gpus
    )
    if isinstance(component_gpus, bool) or not isinstance(component_gpus, int) or component_gpus < profile.num_gpus:
        raise DeployConfigError(
            f"inference.num-gpus must hold at least one engine group of the profile's {profile.num_gpus} GPUs"
        )
    engine = settings.inference_backend or "sglang"
    if engine not in BUILTIN_ENGINES:
        raise DeployConfigError(
            f"inference.backend: {engine} cannot serve published snapshots: the inference component keeps each "
            "request on the weights that it selected only for sglang and vllm; another engine needs its own "
            "serving runtime (inference.serving: module:Factory)"
        )
    if engine == "vllm" and profile.num_gpus != profile.tensor_parallel_size:
        # vLLM ships no router, so one engine serves.
        raise DeployConfigError(
            "inference.backend: vllm serves one engine in each group; set the group's num-gpus equal to its "
            "tensor-parallel-size"
        )
    config["reef"].update(
        inference_backend=engine,
        inference_num_gpus=component_gpus,
        inference_profiles={profile.name: profile.to_dict()},
        tensor_parallel_size=None,
        inference_options={},
    )


def serving_runtime_config(
    settings: ServiceSettings, backend: TrainingDeployment, artifact_format: ArtifactFormat | None
) -> dict[str, Any]:
    """The runtime config of the deployment's serving, for snapshots of ``artifact_format``.

    ``engines`` gives a ``remote_serving`` config over the resolved engine
    settings, the inference component of ``inference.remote`` and the
    ``rollout`` role's executor. ``trainer`` gives the backend's own config,
    and ``none`` the null runtime. A ``module:Factory`` gets
    ``inference.serving-config`` and the artifact format as ``artifact_format``
    (``None`` when the snapshots hold no weight files). Raise
    ``DeployConfigError`` when Reef's engines would serve snapshots without
    weight files.
    """
    mode = serving_mode(settings, backend)
    if mode == NONE:
        return {"type": "none", "inference_timeout_s": settings.inference_timeout_s}
    if mode == TRAINER:
        own = backend.trainer_serving_config(asdict(settings))
        if own is None:
            raise DeployConfigError(
                "inference.serving: trainer needs a training backend that serves its own snapshots"
            )
        return own
    if mode != ENGINES:
        return {
            **dict(settings.inference_serving_config),
            "type": mode,
            "artifact_format": None if artifact_format is None else artifact_format.to_dict(),
        }
    weights: str | Mapping[str, Any] | None = None
    if artifact_format is None:
        engine_weights = backend.engine_weights(asdict(settings))
        if engine_weights is None:
            raise DeployConfigError(
                "the training backend's snapshots hold no weight files that engines load, and it names no way to "
                "fetch them; set inference.serving: trainer"
            )
        artifact_format, weights = engine_weights.artifact_format, engine_weights.weights
    if settings.inference_backend is None:
        raise DeployConfigError("engine serving needs the resolved inference.backend")
    profile = engine_profile(settings)
    rollout = role_executor_settings(settings.execution_config, "rollout")
    config: dict[str, Any] = {
        "type": "remote_serving",
        "remote": dict(settings.inference_remote),
        "artifact_format": artifact_format.to_dict(),
        "engine": settings.inference_backend,
        "num_gpus": profile.num_gpus,
        "tensor_parallel_size": profile.tensor_parallel_size,
        "options": dict(profile.options),
        "adapter_capacity": settings.inference_max_loaded_adapters or DEFAULT_LOADED_ADAPTERS,
        "prefix_sharing": True if settings.inference_prefix_sharing is None else settings.inference_prefix_sharing,
        "executor": rollout.backend,
        "executor_options": dict(rollout.options),
        "inference_timeout_s": settings.inference_timeout_s,
        "inference_handler_config": dict(settings.inference_handler_config),
        "weights": weights,
    }
    handler_factory = inference_handler_factory_for(settings.inference_handler_factory)
    if handler_factory is not None:
        config["inference_handler_factory"] = handler_factory
    return config
