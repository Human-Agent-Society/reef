"""Default SGLang rollout executor, with all SGLang serving ownership here."""

from __future__ import annotations

from reef.inference.engines.control import EngineExecutor


class SGLangExecutor(EngineExecutor):
    """One control rank manages the SGLang engine group."""

    def create_worker(self) -> object:
        from reef.inference.engines.sglang.worker import SGLangWorker

        return SGLangWorker(**dict(self.config.options))
