"""The hinter: frozen model engines that ``reef serve`` starts beside the Reef server.

A deployment with a ``hinter`` section gets one SGLang engine for every ``tensor-parallel-size`` GPUs of
``hinter.num-gpus``. The engines are processes on Ray with their own GPUs, named ``hinter-0``, ``hinter-1`` and so
on, and they stop with the deployment. Engine ``index`` listens on ``hinter.port + index`` and publishes
``${endpoints.hinter-<index>}``; each one answers OpenAI chat requests under ``/v1``.

A hinter is a stronger model that writes hints for a recipe: text that a teacher reads beside a trajectory. It is
not the ``teacher`` section. The teacher engine scores the tokens of a job's samples, and every distillation job
of the deployment gets its address. No training job reads a hinter: a recipe's own script calls the engines, and
the hints it gets reach a job only as sample metadata. The Reef server does not depend on the engines and
records none of their calls.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.config.loading import DeployConfigError
from reef.core.config import Settings, config_metadata, config_option
from reef.execution.executor.arguments import MANAGED_ENGINE_OPTIONS, native_arguments, normalize_native_options
from reef.execution.processes import http_readiness_command

#: The engines are named ``hinter-<index>``, from 0.
HINTER_PROCESS = "hinter"
DEFAULT_PORT = 30100
DEFAULT_READY_TIMEOUT = 1800
#: SGLang options that the section sets itself or that would change which model the engines serve.
HINTER_RESERVED_OPTIONS = MANAGED_ENGINE_OPTIONS | {
    "tokenizer-path",
    "revision",
    "tokenizer-revision",
    "enable-lora",
    "lora-paths",
    "skip-tokenizer-init",
}


@dataclass(frozen=True)
class HinterSettings(Settings):
    """The ``hinter`` section of a deployment.

    Values: ``model_path`` is a Hugging Face model ID or a directory, not blank. ``num_gpus`` and
    ``tensor_parallel_size`` are ints of at least 1, and ``num_gpus`` is a multiple of ``tensor_parallel_size``.
    ``port`` is an int such that every engine's port is in 1..65535. ``options`` are native SGLang options, such
    as a tool-call parser. ``ready_timeout`` is positive.
    Purpose: ``hinter_process_definitions`` reads the section into it to start the engines.
    """

    model_path: str = config_option(help="Hinter model: a Hugging Face model ID or a directory; frozen SGLang.")
    num_gpus: int = config_option(1, help="GPUs of all hinter engines together.")
    tensor_parallel_size: int = config_option(
        1, help="GPUs of one hinter engine. The section starts num-gpus / tensor-parallel-size engines."
    )
    port: int = config_option(DEFAULT_PORT, help="Port of the first hinter engine; engine N listens on port + N.")
    options: Mapping[str, Any] = dataclasses.field(
        default_factory=dict, metadata=config_metadata("Native SGLang options of each hinter engine.")
    )
    ready_timeout: int = config_option(
        DEFAULT_READY_TIMEOUT, help="Seconds reef serve waits for each hinter engine to load its model."
    )

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, str) or not self.model_path.strip():
            raise ValueError("hinter.model-path must name a model")
        for name, value in (("num-gpus", self.num_gpus), ("tensor-parallel-size", self.tensor_parallel_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"hinter.{name} must be a positive integer")
        if self.num_gpus % self.tensor_parallel_size:
            raise ValueError("hinter.num-gpus must be a multiple of hinter.tensor-parallel-size")
        if isinstance(self.port, bool) or not isinstance(self.port, int):
            raise ValueError("hinter.port must be an integer")
        if not self.port >= 1 or self.port + self.engines - 1 > 65535:
            raise ValueError("hinter.port must leave every engine a port between 1 and 65535")
        if self.ready_timeout <= 0:
            raise ValueError("hinter.ready-timeout must be positive")

    @property
    def engines(self) -> int:
        """The number of engines the section starts."""
        return self.num_gpus // self.tensor_parallel_size


def hinter_process_name(index: int) -> str:
    """The process name of engine ``index``, which is also its name under ``endpoints``."""
    return f"{HINTER_PROCESS}-{index}"


def hinter_process_definitions(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The process definition of each hinter engine; none when the deployment has no ``hinter`` section.

    Rewrite the section in ``config`` with its field names and defaults, so that each command reads the model
    path as ``${hinter.model_path}``: the path of the local snapshot once ``reef serve`` has downloaded a model ID.
    Raise ``DeployConfigError`` for a section that is not valid, and for a port that the Reef server holds.
    """
    section = config.get(HINTER_PROCESS)
    if section is None:
        return []
    try:
        hinter = HinterSettings.from_config(section, setting=HINTER_PROCESS)
        arguments = native_arguments(normalize_native_options(hinter.options), reserved=set(HINTER_RESERVED_OPTIONS))
    except ValueError as exc:
        raise DeployConfigError(str(exc)) from exc
    ports = range(hinter.port, hinter.port + hinter.engines)
    if config.get("reef", {}).get("port") in ports:
        raise DeployConfigError("hinter.port must leave reef.port free: engine N listens on hinter.port + N")
    config[HINTER_PROCESS] = dataclasses.asdict(hinter)
    # The same interpreter as every process reef serve starts.
    python = os.environ.get("REEF_PYTHON", sys.executable)
    return [
        {
            "name": hinter_process_name(index),
            "executor": "ray",
            "resources": {"num_gpus": hinter.tensor_parallel_size, "num_cpus": 1},
            "endpoint": f"http://{{host}}:{port}",
            "command": [
                python,
                "-m",
                "sglang.launch_server",
                "--model-path",
                "${hinter.model_path}",
                "--host",
                "0.0.0.0",
                "--port",
                str(port),
                "--tp",
                str(hinter.tensor_parallel_size),
                *arguments,
            ],
            "ready": http_readiness_command(python, f"${{endpoints.{hinter_process_name(index)}}}/health"),
            "ready_timeout": hinter.ready_timeout,
        }
        for index, port in enumerate(ports)
    ]


def attach_hinter_processes(config: dict[str, Any]) -> None:
    """Put the hinter engines before the other processes of ``config["processes"]``.

    No process depends on them: the Reef server serves while they load, and a script that needs them waits for
    their ``/health``.
    """
    engines = hinter_process_definitions(config)
    if not engines:
        return
    processes = config.get("processes", [])
    taken = {entry.get("name") for entry in processes} & {engine["name"] for engine in engines}
    if taken:
        raise DeployConfigError(f"the deployment already has a process named {sorted(taken)[0]}")
    config["processes"] = [*engines, *processes]
