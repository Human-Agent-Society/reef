"""Slime's deployment definition and its runtime factory, without GPU imports at discovery.

Slime trains in the Reef server's process: the runtime factory builds a
``SlimeTrainingComponent`` that owns its Ray session and training workers.
Serving is not Slime's: the deployment's ``inference`` section configures it
(``reef.api.assembly.serving``), and an activated checkpoint reaches the
serving engines as files. Each job runs in a driver of its own, which Slime
places. Slime's native options in ``training.options`` reach it unread,
including those of the rollout engines that a task job's rollouts call
(``rollout-num-gpus``, ``colocate``, ``sglang-*``); only their relative paths
become absolute (``slime_options``). ``training.options`` refuses the training
hyperparameters (``SLIME_JOB_OPTIONS``): each job's parameters carry them. A
distillation teacher runs as its own process.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any

from reef.core.config import config_value, interpolate_config
from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.execution.executor.arguments import MANAGED_ENGINE_OPTIONS, native_arguments, normalize_native_options
from reef.execution.executor.config import role_executor_settings, select_executor
from reef.execution.processes import http_readiness_command
from reef.train.component import TrainingBackendFacts, TrainingComponent, TrainingComponentFactory
from reef.train.deployment import TrainingDeployment
from reef.train.slime_backend.facts import SlimeFacts
from reef.train.slime_backend.parameters import SLIME_JOB_OPTIONS


def require_ray_roles(config: dict[str, Any], *roles: str, backend: str) -> None:
    """Default the named execution roles to Ray and refuse any other executor for them."""
    execution = config.setdefault("execution", {})
    for role in roles:
        execution.setdefault(role, "ray")
        if select_executor(role_executor_settings(config, role), role=role).settings.backend != "ray":
            raise DeployConfigError(f"automatic {backend} training requires execution.{role}.backend: ray")


OptionValue = bool | int | float | str | list["OptionValue"] | dict[str, "OptionValue"] | None


def expand_option_references(
    config: Mapping[str, object], options: Mapping[str, OptionValue]
) -> dict[str, OptionValue]:
    """Resolve configuration references in nested native training and inference options."""

    def _expand(value: OptionValue) -> OptionValue:
        if isinstance(value, str):
            return interpolate_config(config, value)
        if isinstance(value, dict):
            return {key: _expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_expand(item) for item in value]
        return value

    return {name: _expand(value) for name, value in options.items()}


#: The Slime options (Slime's, Megatron's and Reef's) whose value is a file or directory path, or a path template
#: such as ``save-hf``'s ``<root>/hf/{rollout_id}``.
SLIME_PATH_OPTIONS = frozenset(
    {
        "ci-load-grad-norm",
        "ci-save-grad-norm",
        "critic-init",
        "critic-save",
        "custom-config-path",
        "dump-details",
        "hf-checkpoint",
        "load",
        "load-debug-rollout-data",
        "load-forge-rollout-data",
        "megatron-config-path",
        "memory-snapshot-dir",
        "opd-teacher-load",
        "pretrained-checkpoint",
        "prompt-data",
        "ref-load",
        "rollout-data-dir",
        "save",
        "save-debug-rollout-data",
        "save-debug-train-data",
        "save-hf",
        "tensorboard-dir",
        "update-weight-disk-dir",
        "wandb-dir",
    }
)
#: The Slime option whose values are pairs of a dataset name and its path: ``[name, path, name, path, ...]``.
SLIME_NAMED_PATHS_OPTION = "eval-prompt-data"


def absolute_path(path: str) -> str:
    """``path`` with ``~`` expanded and, when relative, joined to this process's working directory."""
    return os.path.abspath(os.path.expanduser(path))


def slime_options(settings: Mapping[str, Any]) -> dict[str, OptionValue]:
    """The deployment's Slime options, with configuration references and relative paths resolved.

    References such as ``${reef.model_path}`` resolve against ``settings``. Each non-empty path of a path option
    (``SLIME_PATH_OPTIONS``, and the paths of ``SLIME_NAMED_PATHS_OPTION``) becomes ``absolute_path`` of it. This
    process is the Reef server, whose working directory is also the base of the relative ``storage`` paths. Each
    job's driver and Slime's workers run in other working directories, so they get only absolute paths.
    """
    options = expand_option_references({"reef": dict(settings)}, settings.get("training_backend_options") or {})
    for name, value in options.items():
        if name in SLIME_PATH_OPTIONS and isinstance(value, str) and value.strip():
            options[name] = absolute_path(value)
        elif name == SLIME_NAMED_PATHS_OPTION and isinstance(value, list):
            options[name] = [
                absolute_path(item) if index % 2 and isinstance(item, str) and item.strip() else item
                for index, item in enumerate(value)
            ]
    return options


#: The variable that carries the teacher engine's URL to the Reef server, where Slime trains.
TEACHER_URL_ENV = "REEF_DISTILL_TEACHER_URL"


def slime_arguments(settings: Mapping[str, Any]) -> list[str]:
    """Adapt the resolved service settings to the pinned Slime parser.

    The arguments configure Slime only, without a loss family: a job's driver adds the options of the job's loss
    family. The serving engines are the inference section's, and a job's driver adds ``--rollout-num-gpus=0`` to a
    job that rolls nothing out. The options are ``slime_options(settings)``.
    """
    return native_arguments(slime_options(settings))


def teacher_options(settings: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, OptionValue]:
    """The options that the teacher engine sets for a distillation family, by name without the family prefix.

    A job's driver gives each one to the workers as ``--<loss_family>-<name>``. The teacher's URL comes from
    ``TEACHER_URL_ENV`` in ``environ``. The result is empty without a teacher engine.
    """
    if not settings.get("teacher_model_path"):
        return {}
    return {
        "teacher-url": environ[TEACHER_URL_ENV],
        "teacher-model-path": absolute_path(settings["teacher_model_path"]),
        "teacher-timeout": settings.get("teacher_timeout", 300.0),
    }


#: The teacher engine's process name; the Reef server, where Slime trains, reads its endpoint as
#: ``${endpoints.distill-teacher}``.
TEACHER_PROCESS = "distill-teacher"
#: SGLang options the teacher section sets itself or that would change which model it serves.
TEACHER_RESERVED_OPTIONS = MANAGED_ENGINE_OPTIONS | {
    "tokenizer-path",
    "tokenizer-mode",
    "revision",
    "tokenizer-revision",
    "enable-lora",
    "lora-paths",
    "load-format",
    "enable-mis",
    "skip-tokenizer-init",
}


def teacher_process(settings: Mapping[str, Any]) -> dict[str, Any] | None:
    """The teacher engine as a process on Ray with its own GPUs, stopped with its deployment."""
    if not settings.get("teacher_model_path"):
        if settings.get("teacher_options"):
            raise DeployConfigError("teacher.options requires teacher.model-path")
        return None
    size = settings["teacher_num_gpus"]
    port = settings["teacher_port"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise DeployConfigError("teacher.num-gpus must be a positive integer")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535 or port == settings["port"]:
        raise DeployConfigError("teacher.port must be valid and distinct from reef.port")
    options = normalize_native_options(settings["teacher_options"])
    arguments = native_arguments(options, reserved=set(TEACHER_RESERVED_OPTIONS))
    python = os.environ.get("REEF_PYTHON", sys.executable)
    return {
        "name": TEACHER_PROCESS,
        "executor": "ray",
        "resources": {"num_gpus": size, "num_cpus": 1},
        "endpoint": f"http://{{host}}:{port}",
        "command": [
            python,
            "-m",
            "sglang.launch_server",
            "--model-path",
            "${reef.teacher_model_path}",
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--tp",
            str(size),
            *arguments,
        ],
        "ready": http_readiness_command(python, f"${{endpoints.{TEACHER_PROCESS}}}/health"),
        "ready_timeout": settings["training_ready_timeout"],
    }


class SlimeDeployment(TrainingDeployment):
    """Train each job with Slime in a driver of its own; the inference section serves its activated checkpoints."""

    supports_teacher_engine = True
    trains_scenario_models = True
    component_type = "reef.train.slime_backend.launch:component_factory"

    def prepare(self, config: dict[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        model = config_value(config, "reef", "model_path")
        require_ray_roles(config, "training", backend="Slime")
        options = normalize_native_options(settings["training_backend_options"])
        native_arguments(options)
        hyperparameters = sorted(options.keys() & SLIME_JOB_OPTIONS)
        if hyperparameters:
            raise DeployConfigError(
                f"training.options sets the training hyperparameters {', '.join(hyperparameters)}: set them in the "
                "recipe file's job-parameters.options, which each job carries"
            )
        if options.get("use-rollout-routing-replay"):
            raise DeployConfigError(
                "training.options.use-rollout-routing-replay needs each rollout's routed experts, "
                "which Reef's served samples do not record"
            )
        checkpoint = options.get("hf-checkpoint")
        if model is None:
            # Each scenario names the model that it trains; each job's driver gets it (--hf-checkpoint).
            if checkpoint is not None:
                raise DeployConfigError(
                    "training.options.hf-checkpoint names a model, but inference.model-path names none: name each "
                    "scenario's model in its recipe file, or set inference.model-path to the same model"
                )
        elif checkpoint is not None and (
            not isinstance(checkpoint, str)
            or os.path.expanduser(interpolate_config(config, checkpoint).strip()) != model
        ):
            raise DeployConfigError("training.options.hf-checkpoint must match inference.model-path")
        else:
            # Resolve/download the model once; Slime and the serving engines read that same path.
            options["hf-checkpoint"] = "${reef.model_path}"
        config["reef"].update(training_backend_options=options)
        # The Reef server parses Slime's arguments, with Megatron's parser, before it serves its first request.
        config["ready_timeout"] = max(int(config.get("ready_timeout", 30)), int(settings["training_ready_timeout"]))
        teacher = teacher_process(settings)
        return () if teacher is None else (teacher,)

    def http_environment(self, settings: Mapping[str, Any]) -> Mapping[str, str]:
        if not settings.get("teacher_model_path"):
            return {}
        return {TEACHER_URL_ENV: f"${{endpoints.{TEACHER_PROCESS}}}"}

    def component_config(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        """The component config, which names no loss family: each job's driver starts the workers with the loss
        family of the job's objective.

        The config names no algorithm: the component resolves each job's objective by a built-in name or as a
        reference. The Slime options are ``training.options``. The config holds no training hyperparameters and no
        options of an algorithm: each job's parameters give them (``SlimeJobParameters.options`` and
        ``algorithm_options``). A job's driver sets ``loss-type`` to the family's unless the job's options set it.
        """
        return {
            "type": self.component_type,
            "ray_address": settings["ray_address"] or os.environ.get("RAY_ADDRESS", ""),
            "namespace": settings["ray_namespace"],
            "execution": dict(settings["execution_config"]),
            "train_timeout_s": settings["train_timeout_s"],
            "settings": {
                **{key: settings[key] for key in ("model_path", "teacher_model_path", "teacher_timeout")},
                "training_backend_options": normalize_native_options(settings["training_backend_options"]),
            },
        }


class SlimeComponentFactory(TrainingComponentFactory):
    """Build the Slime training component, and state its facts from the same config without Slime's parser."""

    kind = SlimeDeployment.component_type

    def facts(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingBackendFacts:
        """The ``SlimeFacts`` of the config's training options, with their configuration references resolved.

        The teacher's options state no fact, so the teacher's URL is not read. ``RuntimeConfigError`` for options
        that state no facts, such as ones without ``hf-checkpoint``.
        """
        try:
            return SlimeFacts.from_arguments(native_arguments(slime_options(config["settings"])))
        except ValueError as exc:
            raise RuntimeConfigError(str(exc)) from exc

    def __call__(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingComponent:
        from reef.train.slime_backend.component import SlimeSettings, SlimeTrainingComponent
        from reef.train.slime_backend.reef_adapters.train_groups import DEFAULT_TRAIN_TIMEOUT_S

        settings = config["settings"]
        ray_address = config["ray_address"]
        if not isinstance(ray_address, str) or not ray_address.strip():
            raise RuntimeConfigError("Slime trains on a Ray cluster: set training.ray-address or RAY_ADDRESS")
        # SlimeSettings checks that the timeout is positive.
        train_timeout_s = config["train_timeout_s"]
        return SlimeTrainingComponent(
            SlimeSettings(
                arguments=tuple(slime_arguments(settings)),
                teacher_options=teacher_options(settings, environ),
                execution=config["execution"],
                ray_address=ray_address,
                namespace=config["namespace"],
                train_timeout_s=DEFAULT_TRAIN_TIMEOUT_S if train_timeout_s is None else float(train_timeout_s),
            )
        )


component_factory = SlimeComponentFactory()
