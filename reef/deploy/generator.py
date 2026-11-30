"""The generator process: one more process that ``reef serve`` starts, beside the Reef server and inference.

A deployment with a ``generator`` section gets a ``generator`` process before the Reef server, which depends on
it, so ``${endpoints.generator}`` is published by the time the Reef server and its recipe read their
configuration. The generator reads the same resolved deployment through ``REEF_CONFIG``; it needs no arguments.
Its executor is the ``generator`` role of ``execution:``, so a deployment can place it on a host with the
``harbor`` command line and the Harbor environment ``generator.environment`` selects (Docker by default, or E2B
with no Docker on the host) while the rest stays local. It runs under the same interpreter as the other processes
(``REEF_PYTHON``, otherwise the launcher's).

The generator is not a service (``reef.api.contracts``): it uses no shared store and no work queue, and the
recipe's task generator calls its HTTP API directly (``reef.samples.generator``).
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.config import Settings, config_metadata, config_option
from reef.deploy.config_utils import DeployConfigError
from reef.execution.processes import http_readiness_command
from reef.execution.sandbox.task_environment import checked_task_environment

GENERATOR_PROCESS = "generator"
DEFAULT_PORT = 8910
DEFAULT_CONCURRENCY = 2
DEFAULT_DESIGNER_TIMEOUT_S = 1800.0
DEFAULT_READY_TIMEOUT = 60


@dataclass(frozen=True)
class GeneratorSettings(Settings):
    """The generator's own settings; the Reef address, token and served model come from the ``reef`` section.

    Values: ``tasks_root`` is a directory path that is not blank. ``port`` is an int in 1..65535. ``concurrency``
    is an int of at least 1. ``designer_timeout_s`` and ``ready_timeout`` are positive. ``designer_api`` is None,
    ``openai`` or ``responses``. ``agent`` is None or a Harbor agent config with a ``name`` or an ``import_path``.
    ``environment`` is a name in ``reef.execution.sandbox.task_environment.PROBED_TASK_ENVIRONMENTS``, the Harbor
    environment of every check and rollout.
    ``host`` is a bind address; ``work_dir``, ``agent_host``, ``harbor``, ``designer_url``, ``designer_token`` and
    ``designer_model`` are strings or None, and ``designer_options`` is a mapping or None.
    Purpose: ``generator_process_definition`` reads the deployment's ``generator`` section into it to start the process;
    ``reef.deploy.generator_process`` reads it again to build the server.
    """

    tasks_root: str = config_option(help="The directory generated tasks and Harbor job files live under.")
    host: str = config_option("127.0.0.1", help="The generator's bind address.")
    port: int = config_option(DEFAULT_PORT, help="The generator's bind port.")
    work_dir: str | None = config_option(
        None, help="Where the rollout runner keeps trials; <tasks-root>/.rollouts by default."
    )
    agent: Mapping[str, Any] | None = dataclasses.field(
        default=None,
        metadata=config_metadata(
            "The Harbor agent each rollout runs, with {model}, {base_url} and {api_key} placeholders; "
            "terminus-2 by default."
        ),
    )
    agent_host: str | None = config_option(
        None, help="An address of this host the task container can reach, for an agent that runs inside it."
    )
    harbor: str | None = config_option(
        None, help="The harbor command line for the oracle check; found on PATH by default."
    )
    environment: str = config_option(
        "docker",
        help="The Harbor environment of the checks and rollouts: docker, or e2b or modal on a host without Docker.",
    )
    concurrency: int = config_option(DEFAULT_CONCURRENCY, help="Rollouts in flight across all rollout requests.")
    designer_url: str | None = config_option(
        None, help="A Reef server the designer calls go to instead of this deployment's."
    )
    designer_token: str | None = config_option(None, help="The token for designer-url.")
    designer_model: str | None = config_option(
        None, help="The served model the designer asks for; the deployment's by default."
    )
    designer_timeout_s: float = config_option(
        DEFAULT_DESIGNER_TIMEOUT_S, help="Seconds one designer call may take; inference.timeout-s must allow it too."
    )
    designer_api: str | None = config_option(
        None,
        help=(
            "The API the designer asks through: openai (Chat Completions) or responses. By default responses when "
            "designer calls go to this deployment and its inference.upstream-api is responses, openai otherwise."
        ),
    )
    designer_options: Mapping[str, Any] | None = dataclasses.field(
        default=None,
        metadata=config_metadata(
            'Extra fields of the designer\'s request, e.g. {"reasoning_effort": "none"}; with designer-api '
            'responses, Responses fields such as {"reasoning": {"effort": "low"}}.'
        ),
    )
    ready_timeout: int = config_option(
        DEFAULT_READY_TIMEOUT, help="Seconds reef serve waits for the generator to answer."
    )

    def __post_init__(self) -> None:
        if not isinstance(self.tasks_root, str) or not self.tasks_root.strip():
            raise ValueError("generator.tasks-root must name a directory")
        if not 1 <= self.port <= 65535:
            raise ValueError("generator.port must be between 1 and 65535")
        if self.concurrency < 1:
            raise ValueError("generator.concurrency must be at least 1")
        if self.designer_timeout_s <= 0:
            raise ValueError("generator.designer-timeout-s must be positive")
        if self.designer_api not in (None, "openai", "responses"):
            raise ValueError("generator.designer-api must be openai or responses")
        checked_task_environment(self.environment, "generator.environment")
        if self.ready_timeout <= 0:
            raise ValueError("generator.ready-timeout must be positive")
        if self.agent is not None and not (self.agent.get("name") or self.agent.get("import_path")):
            raise ValueError("generator.agent must carry a Harbor agent name or an import_path")


def generator_process_definition(config: dict[str, Any]) -> dict[str, Any] | None:
    """The generator's process definition, or None when the deployment has no ``generator`` section."""
    section = config.get("generator")
    if section is None:
        return None
    try:
        generator = GeneratorSettings.from_config(section, setting=GENERATOR_PROCESS)
    except ValueError as exc:
        raise DeployConfigError(str(exc)) from exc
    # The same interpreter as every process reef serve starts.
    python = os.environ.get("REEF_PYTHON", sys.executable)
    probe_host = "127.0.0.1" if generator.host in ("0.0.0.0", "") else generator.host
    probe_host = f"[{probe_host}]" if ":" in probe_host and not probe_host.startswith("[") else probe_host
    return {
        "name": GENERATOR_PROCESS,
        "role": "generator",
        "command": [python, "-m", "reef.deploy.generator_process"],
        "endpoint": f"http://{{host}}:{generator.port}",
        "ready": http_readiness_command(python, f"http://{probe_host}:{generator.port}/healthz"),
        "ready_timeout": generator.ready_timeout,
    }


def attach_generator_process(config: dict[str, Any]) -> None:
    """Put the generator before the Reef server in ``config["processes"]`` and make the Reef server depend on it."""
    generator = generator_process_definition(config)
    if generator is None:
        return
    processes = config.get("processes", [])
    server = next((entry for entry in processes if entry.get("name") == "reef"), None)
    if server is None:
        raise DeployConfigError("a generator needs the Reef server in the deployment")
    server["depends_on"] = [*server.get("depends_on", []), GENERATOR_PROCESS]
    config["processes"] = [generator, *processes]
