"""Own SGLang engines, their recovery and weight loads independently of training."""

from __future__ import annotations

from typing import Any

from reef.execution.executor.placement import GpuBundles
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.launch import SGLangCluster
from reef.inference.engines.worker import EngineWorker


class SGLangWorker(EngineWorker):
    """The SGLang engines of one inference service and their locally launched router (``EngineWorker``).

    Values: ``config`` is the service's SGLang settings; ``cluster`` launches the router and the engines, and holds
    the engine group once it exists.
    """

    def __init__(self, config: SGLangSettings, pg: GpuBundles) -> None:
        self.config = config
        self.cluster = SGLangCluster(config, pg)
        super().__init__("SGLang", config.pause_mode)

    def start_engines(self) -> None:
        self.cluster.start()

    @property
    def all_engines(self) -> list[Any]:
        """Empty before the cluster made its engine group."""
        group = self.cluster.group
        return [] if group is None else group.all_engines

    def relaunch_dead_engines(self) -> None:
        if self.cluster.group is not None:
            self.cluster.group.recover()

    def inference_url(self) -> str | None:
        return self.cluster.endpoint

    def stop_router(self) -> None:
        """Terminate each router process, and kill one that does not exit within 5 seconds."""
        for router in self.cluster.routers:
            if router.is_alive():
                router.terminate()
        for router in self.cluster.routers:
            router.join(timeout=5)
            if router.is_alive():
                router.kill()
                router.join(timeout=5)
        self.cluster.routers.clear()
