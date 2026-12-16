"""A local inference engine that starts with the model of the first scenario that it serves (RFC #1972).

A deployment that trains no weights and names ``inference.backend`` runs one
SGLang or vLLM server on this host. The deployment does not start it: the inference worker starts it when the first
scenario's record-only snapshot serves, with that scenario's model, and stops it at shutdown. The engine serves one
base model. A scenario of another model fails its startup with an error that names both models. The engine's Reef
plugin loads the model through the CPU model cache (``reef.inference.engines.cpu_model_cache``).
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
import urllib.request
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.sources import model_directory
from reef.core.config import config_option
from reef.inference.engines.cpu_model_cache import CPU_MODEL_CACHE_HOOK_ENV, cache_switch_environment
from reef.inference.http import InferenceProxyRuntime
from reef.inference.interfaces import InferenceRuntime
from reef.inference.registry import RuntimeFactory, config_string
from reef.inference.startup import StartupFailedError

logger = logging.getLogger(__name__)

#: The fields of an engine command that ``LocalEngineRuntime`` fills with a scenario's model: its local directory and
#: the name under which the engine answers, which is the model as the scenario names it.
MODEL_FIELDS = ("{model_path}", "{served_model_name}")
#: Seconds between two health checks of a starting engine.
HEALTH_INTERVAL_SECONDS = 2.0
#: Seconds that a stopping engine gets after SIGTERM, before SIGKILL.
STOP_TIMEOUT_SECONDS = 30.0


class LocalEngineRuntime(InferenceProxyRuntime):
    """Proxy each request to one local engine, which starts with the model of the first scenario that serves.

    Values: ``command`` is the engine's command line, in which the tokens ``{model_path}`` and
    ``{served_model_name}`` are replaced with a model's local directory and with the model as the scenario names it;
    ``base_url`` is the engine's HTTP address, and ``base_url + health_path`` answers 200 when the engine is ready;
    ``ready_timeout_seconds`` bounds the start. ``environ`` is the environment of the runtime's settings; its
    ``REEF_CPU_MODEL_CACHE``, and this process's, can turn the CPU model cache off for the engine. Before the start,
    ``serving_model`` is None; after it, it is the one model that the engine serves until ``shutdown``.

    Purpose: the inference worker calls ``endpoint_model_name`` for each record-only snapshot that serves. The first
    call starts the engine. Other service processes build the same runtime, never start it, and proxy to
    ``base_url``.
    """

    def __init__(
        self,
        *,
        command: Sequence[str],
        base_url: str,
        health_path: str,
        ready_timeout_seconds: float,
        inference_timeout_s: float = 300.0,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(base_url=base_url, inference_timeout_s=inference_timeout_s)
        if not command or not all(field in command for field in MODEL_FIELDS):
            raise ValueError(f"a local engine command needs the fields {', '.join(MODEL_FIELDS)}")
        if ready_timeout_seconds <= 0:
            raise ValueError("ready_timeout_seconds must be positive")
        self.command = tuple(command)
        self.health_url = self.base_url + health_path
        self.ready_timeout_seconds = ready_timeout_seconds
        #: The cache switch of ``environ``, if it sets one. The runtime keeps no other variable of it.
        self.cache_switch = cache_switch_environment(environ or {})
        #: The model that the engine serves, as the first scenario named it; None before the start.
        self.serving_model: str | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.start_lock = threading.Lock()

    def endpoint_model_name(self, scenario: str, model: str | None = None) -> str | None:
        """Start the engine with ``model`` when it serves nothing yet, and return ``model``: the engine answers under
        that name. ``StartupFailedError``, whose message the startup status shows: ``model`` is None or names no
        model on this host, the engine serves another model, or it does not start. A failed start leaves the engine
        stopped, so the next call starts it again."""
        if model is None:
            raise StartupFailedError(
                f"scenario {scenario!r} names no model, and this deployment's local engine starts with the model of "
                "its first scenario: create the scenario with a model (reef scenario mount --model)"
            )
        with self.start_lock:
            if self.serving_model is None:
                self.start(model)
            if model != self.serving_model:
                raise StartupFailedError(
                    f"scenario {scenario!r} names the model {model!r}, but this deployment's local engine serves "
                    f"{self.serving_model!r}: a local engine serves one base model. Serve the scenario from another "
                    "deployment"
                )
        return model

    def start(self, model: str) -> None:
        """Start the engine with ``model`` and wait until it is ready; ``StartupFailedError`` when it does not start."""
        try:
            directory = model_directory(model)
        except ArtifactSourceError as error:
            raise StartupFailedError(f"the local engine cannot start with model {model!r}: {error}") from error
        bindings = {"{model_path}": str(directory), "{served_model_name}": model}
        command = [bindings.get(token, token) for token in self.command]
        logger.info("starting the local engine for model %s: %s", model, " ".join(command))
        # Only the engine gets the hook marker; any Reef plugin of a built-in engine then installs the CPU model cache.
        environment = {
            **os.environ,
            CPU_MODEL_CACHE_HOOK_ENV: "1",
            **cache_switch_environment(os.environ, self.cache_switch),
        }
        # The engine stays in this process's group, so the deployment stops it with the Reef server.
        process = subprocess.Popen(command, env=environment)
        deadline = time.monotonic() + self.ready_timeout_seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise StartupFailedError(f"the local engine for model {model!r} exited with code {process.returncode}")
            # URLError, a refused connection and a timeout are all OSError: the engine is not ready yet.
            with (
                suppress(OSError),
                urllib.request.urlopen(self.health_url, timeout=HEALTH_INTERVAL_SECONDS) as response,
            ):
                if response.status == 200:
                    self.process, self.serving_model = process, model
                    return
            time.sleep(HEALTH_INTERVAL_SECONDS)
        stop_process(process)
        raise StartupFailedError(
            f"the local engine for model {model!r} was not ready in {self.ready_timeout_seconds:g} seconds; "
            "read the engine's log in the Reef server's output"
        )

    def shutdown(self) -> None:
        """Stop the engine, if it started."""
        if self.process is not None:
            stop_process(self.process)
            self.process = None


def stop_process(process: subprocess.Popen[bytes]) -> None:
    """Send SIGTERM to ``process``, and SIGKILL when it runs ``STOP_TIMEOUT_SECONDS`` later."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(STOP_TIMEOUT_SECONDS)


@dataclass(frozen=True)
class LocalEngineSettings:
    """The ``inference.runtime`` section of a local engine (``type: local_engine``), which ``reef serve`` writes for
    ``inference.backend`` on a deployment that trains no weights.

    Values: ``command`` holds both ``MODEL_FIELDS``; ``base_url`` is non-empty; ``ready_timeout_s`` and
    ``timeout_s`` are positive. ``LocalEngineRuntimeFactory`` reads it.
    """

    command: tuple[str, ...] = config_option(
        (), help="The engine's command line, with {model_path} and {served_model_name}."
    )
    base_url: str = config_option("", help="The engine's HTTP address.")
    health_path: str = config_option("/health", help="The path that answers 200 when the engine is ready.")
    ready_timeout_s: float = config_option(3600.0, help="Seconds that the engine gets to start.")
    timeout_s: float = config_option(300.0, help="Inference request timeout in seconds.")

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValueError("runtime.base_url must be a non-empty string")
        if not all(field in self.command for field in MODEL_FIELDS):
            raise ValueError(f"runtime.command needs the fields {', '.join(MODEL_FIELDS)}")
        if self.ready_timeout_s <= 0 or self.timeout_s <= 0:
            raise ValueError("runtime.ready_timeout_s and runtime.timeout_s must be positive")


class LocalEngineRuntimeFactory(RuntimeFactory):
    """Build a :class:`LocalEngineRuntime` from a ``local_engine`` runtime section."""

    kind = "local_engine"

    def config_type(self) -> type:
        return LocalEngineSettings

    def __call__(
        self,
        config: Mapping[str, Any],
        model_path: str,
        recipe_config: Mapping[str, Any],
        environ: Mapping[str, str],
    ) -> InferenceRuntime:
        return LocalEngineRuntime(
            command=config["command"],
            base_url=config_string(config, "base_url"),
            health_path=config["health_path"],
            ready_timeout_seconds=config["ready_timeout_s"],
            inference_timeout_s=config["timeout_s"],
            environ=environ,
        )


__all__ = ["LocalEngineRuntime", "LocalEngineRuntimeFactory", "LocalEngineSettings"]
