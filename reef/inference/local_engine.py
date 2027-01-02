"""A local inference engine that starts with the model of the first scenario that it serves (RFC #1972).

A deployment that trains no weights and names ``inference.backend`` runs one
SGLang or vLLM server on this host. The deployment does not start it: the inference worker starts it when the first
scenario's record-only snapshot serves, with that scenario's model, and stops it at shutdown. The engine serves one
base model. A scenario of another model fails its startup with an error that names both models.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.client import HTTPException
from typing import Any
from urllib.parse import urlsplit

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.sources import model_directory
from reef.core.config import config_option
from reef.execution.group_guard import GroupGuard
from reef.inference.contracts import InferenceRuntime
from reef.inference.engines.process import (
    ENGINE_PROCESS_TOKEN_ENV,
    PRESERVE_ENVIRON_ENV,
    PortConflictError,
    check_server_owner,
    stop_process_tree,
)
from reef.inference.http import InferenceProxyRuntime
from reef.inference.registry import RuntimeFactory, config_string
from reef.inference.startup import StartupFailedError, StartupStoppedError, redeploying, stopping

logger = logging.getLogger(__name__)

#: The fields of an engine command that ``LocalEngineRuntime`` fills with a scenario's model: its local directory and
#: the name under which the engine answers, which is the model as the scenario names it.
MODEL_FIELDS = ("{model_path}", "{served_model_name}")
#: Seconds between two health checks of a starting engine.
HEALTH_INTERVAL_SECONDS = 2.0
#: Seconds that a stopping engine gets after SIGTERM, before SIGKILL.
STOP_TIMEOUT_SECONDS = 30.0
#: The same for an engine that is not ready yet. It answers no call, and the 30 seconds in which a supervisor stops the
#: service must also do for the return of the request to the queue.
STARTUP_STOP_TIMEOUT_SECONDS = 5.0


def option_names(command: Sequence[str]) -> str:
    """The names of the options of ``command``, for a log. All else can be a secret, such as the value of a token
    option or an assignment before the program."""
    return " ".join(token.partition("=")[0] for token in command if token.startswith("--"))


class LocalEngineRuntime(InferenceProxyRuntime):
    """Proxy each request to one local engine, which starts with the model of the first scenario that serves.

    Values: ``command`` is the engine's command line, in which the tokens ``{model_path}`` and
    ``{served_model_name}`` are replaced with a model's local directory and with the model as the scenario names it;
    ``base_url`` is the engine's HTTP address, and ``base_url + health_path`` answers 200 when the engine is ready;
    ``ready_timeout_seconds`` bounds the start. Before the start, ``serving_model`` is None; after it, it is the one
    model that the engine serves; ``endpoint_model_name`` starts it again if its process exited or on a redeploy.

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
    ) -> None:
        super().__init__(base_url=base_url, apis=("openai",), inference_timeout_s=inference_timeout_s)
        if not command or not all(field in command for field in MODEL_FIELDS):
            raise ValueError(f"a local engine command needs the fields {', '.join(MODEL_FIELDS)}")
        if ready_timeout_seconds <= 0:
            raise ValueError("ready_timeout_seconds must be positive")
        self.command = tuple(command)
        self.health_url = self.base_url + health_path
        self.ready_timeout_seconds = ready_timeout_seconds
        #: The model that the engine serves, as the first scenario named it; None before the start.
        self.serving_model: str | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.process_token: str | None = None
        self.start_lock = threading.Lock()
        self.guard = GroupGuard()

    def endpoint_model_name(self, scenario: str, model: str | None = None) -> str | None:
        """Start the engine with ``model`` when it serves nothing yet, when its process stopped, or on a redeploy,
        and return ``model``: the engine answers under that name. ``StartupFailedError``, whose message the startup
        status shows: ``model`` is None or names no model on this host, the engine serves another model, or it does
        not start. A failed start leaves the engine stopped, so the next call starts it again."""
        if model is None:
            raise StartupFailedError(
                f"scenario {scenario!r} names no model, and this deployment's local engine starts with the model of "
                "its first scenario: create the scenario with a model (reef recipe run --model, or the model "
                "of POST /reef/scenarios)"
            )
        with self.start_lock:
            if self.serving_model is not None and model != self.serving_model:
                raise StartupFailedError(
                    f"scenario {scenario!r} names the model {model!r}, but this deployment's local engine serves "
                    f"{self.serving_model!r}: a local engine serves one base model. Serve the scenario from another "
                    "deployment"
                )
            redeploy = redeploying()
            dead = self.process is None or self.process.poll() is not None
            if self.process is not None and (dead or redeploy):
                self.stop_engine(self.process, self.process_token)
            if dead or redeploy or self.serving_model is None:
                self.start(model)
        return model

    def start(self, model: str) -> None:
        """Start the engine with ``model`` and wait until it is ready; ``StartupFailedError`` when it does not start,
        and ``StartupStoppedError`` when the serving work ends first (``stopping``)."""
        try:
            directory = model_directory(model)
        except ArtifactSourceError as error:
            raise StartupFailedError(f"the local engine cannot start with model {model!r}: {error}") from error
        bindings = {"{model_path}": str(directory), "{served_model_name}": model}
        command = [bindings.get(token, token) for token in self.command]
        logger.info("starting the local engine for model %s with the options %s", model, option_names(self.command))
        token = uuid.uuid4().hex
        # In a group of its own, which the guard stops when this process ends without ``shutdown``.
        process = self.guard.spawn(
            command, env={**os.environ, ENGINE_PROCESS_TOKEN_ENV: token, PRESERVE_ENVIRON_ENV: "1"}
        )
        # Known from its start, so that ``shutdown`` also stops an engine that is not ready yet.
        self.process, self.process_token = process, token
        deadline = time.monotonic() + self.ready_timeout_seconds
        while time.monotonic() < deadline:
            if stopping():
                self.stop_engine(process, token, timeout=STARTUP_STOP_TIMEOUT_SECONDS)
                raise StartupStoppedError(f"the start of the local engine for model {model!r} was stopped")
            if process.poll() is not None:
                self.stop_engine(process, token)
                raise StartupFailedError(f"the local engine for model {model!r} exited with code {process.returncode}")
            try:
                ready = self.is_ready(process)
            except PortConflictError as error:
                self.stop_engine(process, token)
                raise StartupFailedError(
                    f"the local engine for model {model!r} cannot serve: {error}. Stop that process, or give the "
                    "engine another port"
                ) from error
            if ready:
                self.serving_model = model
                return
            time.sleep(HEALTH_INTERVAL_SECONDS)
        self.stop_engine(process, token)
        raise StartupFailedError(
            f"the local engine for model {model!r} was not ready in {self.ready_timeout_seconds:g} seconds; "
            "read the engine's log in the Reef server's output"
        )

    def stop_engine(
        self, process: subprocess.Popen[bytes], token: str | None, *, timeout: float = STOP_TIMEOUT_SECONDS
    ) -> None:
        """Stop ``process`` and its descendants, and then a process of its group that no longer descends from it."""
        stop_process(process, token=token, timeout=timeout)
        self.guard.stop(process.pid, timeout)
        self.process, self.process_token = None, None

    def is_ready(self, process: subprocess.Popen[bytes]) -> bool:
        """Whether ``process`` answers 200 on the health URL; ``PortConflictError`` when another process answers."""
        # A proxy of the environment cannot reach the engine's address, or answers for it.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(self.health_url, timeout=HEALTH_INTERVAL_SECONDS) as response:
                if response.status != 200:
                    return False
        except (OSError, HTTPException):
            return False
        url = urlsplit(self.health_url)
        try:
            port = url.port or (443 if url.scheme == "https" else 80)
            check_server_owner(url.hostname or "", port, process.pid)
        except PortConflictError:
            raise
        except (OSError, RuntimeError):
            # The engine exited or closed its port after the answer, or its host name did not resolve this time.
            # The next look at the process reports an exit.
            return False
        return True

    def shutdown(self) -> None:
        """Stop the engine, if it started."""
        if self.process is not None:
            self.stop_engine(self.process, self.process_token)
        self.guard.close()


def stop_process(
    process: subprocess.Popen[bytes], *, token: str | None = None, timeout: float = STOP_TIMEOUT_SECONDS
) -> None:
    """Stop ``process`` and any descendants tagged with ``token``, killing survivors after ``timeout`` seconds."""
    stop_process_tree(process, token=token, timeout=timeout)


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
        environ: Mapping[str, str],
    ) -> InferenceRuntime:
        return LocalEngineRuntime(
            command=config["command"],
            base_url=config_string(config, "base_url"),
            health_path=config["health_path"],
            ready_timeout_seconds=config["ready_timeout_s"],
            inference_timeout_s=config["timeout_s"],
        )


__all__ = ["LocalEngineRuntime", "LocalEngineRuntimeFactory", "LocalEngineSettings"]
