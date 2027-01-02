"""The native vLLM server process owned by one engine actor.

The server stays in the engine actor's own process group. If the actor dies,
Ray (2.57 or later) kills that group, so the server and its engine cores free
the GPU. Only the server's own shutdown walks the process tree.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence

from reef.inference.engines.process import (
    ENGINE_PROCESS_TOKEN_ENV,
    PRESERVE_ENVIRON_ENV,
    has_live_processes,
    stop_process_tree,
)


class EngineProcess:
    """One ``vllm serve`` process tree: the API server and the engine cores it spawns."""

    def __init__(self, process: subprocess.Popen[bytes], *, token: str | None = None) -> None:
        self._process = process
        self.token = token

    @property
    def pid(self) -> int:
        return self._process.pid

    def is_alive(self) -> bool:
        return self._process.poll() is None

    def has_live_processes(self) -> bool:
        """Return True if the server process or any tagged descendant is still running."""
        return has_live_processes(self._process, token=self.token)

    def shutdown(self, timeout: float = 10) -> None:
        """Ask the server and any tagged descendants to stop, then kill whatever survives ``timeout`` seconds."""
        stop_process_tree(self._process, token=self.token, timeout=timeout)


def launch_server(model_path: str, arguments: Sequence[str], env: Mapping[str, str]) -> EngineProcess:
    """Run ``vllm serve`` from this interpreter with the control routes Reef drives enabled."""
    token = uuid.uuid4().hex
    environment = {
        **os.environ,
        **env,
        "VLLM_SERVER_DEV_MODE": "1",
        ENGINE_PROCESS_TOKEN_ENV: token,
        PRESERVE_ENVIRON_ENV: "1",
    }
    # The inference allocator must not inherit training's expandable segments.
    environment.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    environment.pop("PYTORCH_ALLOC_CONF", None)
    process = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model_path, *arguments], env=environment
    )
    return EngineProcess(process, token=token)
