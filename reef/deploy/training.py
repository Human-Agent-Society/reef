"""Assemble a weight-training deployment: its training integration, and the serving its inference section selects."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.config.training import training_deployment_for
from reef.core.errors import DeployConfigError
from reef.deploy.inference import local_inference_component, reef_server_process
from reef.deploy.server.serving import ENGINES, NONE, prepare_engine_serving, serving_mode
from reef.inference.remote.config import RemoteInferenceSettings


def local_model_required(config: dict[str, Any]) -> bool:
    """Whether this host loads the model: for local serving engines, or for a training backend that runs it here.

    Provider deployments and local engines need the resolved snapshot on disk.
    A hosted backend whose snapshots engines on a remote component serve, or
    that serves them itself, keeps the model identifier as written.
    """
    backend_name = config.get("reef", {}).get("training_backend")
    if not backend_name:
        return True
    backend = training_deployment_for(backend_name)
    settings = service_config_from_mapping(config)
    if serving_mode(settings, backend) == ENGINES and not settings.inference_remote:
        return True
    return backend.requires_local_model


#: Settings that configure engines or need a served model, with their public names.
NO_INFERENCE_REFUSED_SETTINGS = (
    ("tensor_parallel_size", "inference.tensor-parallel-size"),
    ("inference_options", "inference.options"),
    ("inference_profiles", "inference.profiles"),
    ("inference_url", "inference.url"),
    ("inference_remote", "inference.remote"),
    ("inference_handler_factory", "inference.handler-factory"),
    ("inference_handler_config", "inference.handler-config"),
    ("teacher_model_path", "teacher.model-path"),
    ("generator_settings", "generator"),
)


def validate_no_inference(settings: ServiceSettings) -> None:
    """Refuse what ``inference.backend: none`` cannot run: engines, colocation and anything that calls the model.

    The deployment trains on uploaded or imported data and serves no request.
    Engine settings and GPUs therefore have no engine to configure, and a
    teacher, candidate evaluation, task generation and the runs of a harness
    would call a model that nothing serves.
    """
    values = asdict(settings)
    configured = [name for key, name in NO_INFERENCE_REFUSED_SETTINGS if values[key]]
    if settings.inference_num_gpus:
        configured.insert(0, "inference.num-gpus")
    if configured:
        raise DeployConfigError(
            f"inference.backend: none runs no inference engine and serves no requests; remove {', '.join(configured)}"
        )
    if settings.harness_settings is not None:
        raise DeployConfigError(
            "inference.backend: none cannot evolve a harness: the harness runs call the served model"
        )


def apply_configured_model(config: dict[str, Any]) -> None:
    """Set ``reef.model_path`` of the resolved, normalized ``config`` of a deployment that names a training backend to
    the model that its training options name (``TrainingDeployment.configured_model``), when they name one.

    ``resolve_config`` calls it, so ``reef serve`` and a process that reads the file with ``load_service_settings``
    (each split service of a Cell) see the same model."""
    settings = service_config_from_mapping(config)
    configured = training_deployment_for(settings.training_backend).configured_model(asdict(settings))
    if configured is not None:
        config["reef"]["model_path"] = configured


def assemble_training_processes(config: dict[str, Any]) -> None:
    """Validate common inputs, place the serving engines, and let the integration add its own processes.

    Serving follows the ``inference`` section (``serving_mode``): Reef's
    engines run on the inference component that ``inference.remote`` names,
    or on one that this host starts. The training integration owns only its
    own processes and connections.
    """
    settings = service_config_from_mapping(config)
    backend = training_deployment_for(settings.training_backend)
    mode = serving_mode(settings, backend)
    if mode == NONE:
        validate_no_inference(settings)
    if settings.teacher_model_path and not backend.supports_teacher_engine:
        raise DeployConfigError("selected training backend does not support a teacher engine")
    # ``resolve_config`` set the model that the training options name (``apply_configured_model``).
    if not settings.model_path and not backend.trains_scenario_models:
        raise DeployConfigError(
            "this training backend trains one model, but its training.options name none: each scenario names its "
            "model only on a backend that trains each scenario's model"
        )
    if not settings.host.strip() or not 1 <= settings.port <= 65535:
        raise DeployConfigError("weight training requires a non-empty --reef.host and valid --reef.port")
    if settings.training_ready_timeout <= 0 or settings.inference_timeout_s <= 0:
        raise DeployConfigError("training.ready-timeout and inference.timeout-s must be positive")
    if settings.train_timeout_s is not None and settings.train_timeout_s <= 0:
        raise DeployConfigError("training.timeout-s must be positive")
    if (
        settings.upstream_url
        or settings.upstream_api_key
        or settings.upstream_api != "openai"
        or settings.upstream_apis
    ):
        raise DeployConfigError(
            "automatic weight training requires managed inference; remove upstream provider settings"
        )
    if config.get("reef", {}).get("runtime"):
        raise DeployConfigError(
            "weight training selects its serving through inference.serving; remove inference.runtime"
        )
    if settings.inference_url:
        raise DeployConfigError("inference.url is reserved: Reef starts or names the serving engines itself")
    component = None
    if mode == ENGINES:
        prepare_engine_serving(config, settings)
        settings = service_config_from_mapping(config)
        if not settings.inference_remote:
            component = local_inference_component(config, settings)
            settings = service_config_from_mapping(config)
        # Every later reader gets the validated section, with underscore keys and defaults filled in.
        remote = RemoteInferenceSettings.from_mapping(settings.inference_remote)
        config["reef"]["inference_remote"] = remote.to_dict()
        settings = service_config_from_mapping(config)
        # The Reef server starts the engines before it serves its first request.
        config["ready_timeout"] = max(int(config.get("ready_timeout", 30)), int(settings.training_ready_timeout))
    config["reef"]["training_backend"] = settings.training_backend or "slime"
    dependencies = backend.prepare(config, asdict(settings))
    if component is not None:
        dependencies = (component, *dependencies)
    http = reef_server_process(config, service_config_from_mapping(config))
    environment = backend.http_environment(asdict(settings))
    if environment:
        http["env"] = {**http.get("env", {}), **environment}
    if dependencies:
        http["depends_on"] = [process["name"] for process in dependencies]
    config["processes"] = [*dependencies, http]
