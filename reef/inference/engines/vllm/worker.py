"""Own vLLM engines, their recovery and weight loads independently of training."""

from __future__ import annotations

from typing import Any

from reef.execution.executor.placement import GpuBundles
from reef.inference.engines.process import EngineStartup
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.engines.vllm.launch import VLLMEngineGroup
from reef.inference.engines.worker import EngineWorker, gathered


class VLLMWorker(EngineWorker):
    """The vLLM engines of one inference service (``EngineWorker``).

    Values: ``config`` is the service's vLLM settings; ``group`` launches the engines and holds their slots.
    """

    def __init__(self, config: VLLMSettings, pg: GpuBundles) -> None:
        self.config = config
        self.group = VLLMEngineGroup(config, pg)
        super().__init__("vLLM", config.pause_mode)

    def start_engines(self) -> None:
        startup = EngineStartup()
        startup.start(self.group)
        startup.wait()

    @property
    def all_engines(self) -> list[Any]:
        return self.group.all_engines

    def relaunch_dead_engines(self) -> None:
        self.group.recover()

    def inference_url(self) -> str:
        if self.config.router_url:
            return self.config.router_url
        (url,) = gathered([self.engines[0].get_url.remote()])
        return url

    def stop_router(self) -> None:
        """Nothing to stop: a vLLM deployment's router, when it has one, runs outside the worker."""
