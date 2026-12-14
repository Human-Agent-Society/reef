"""SGLang inference lifecycle with borrowed GPU reservations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.inference.engines.control import EngineInferenceService, engine_executor_class
from reef.inference.engines.sglang.backend import SGLangInferenceBackend
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.executor import SGLangExecutor
from reef.inference.engines.sglang.launch import engine_environment


class SGLangInferenceService(EngineInferenceService[SGLangSettings]):
    """Own SGLang engines and the control actor; borrow the deployment allocation."""

    engine_name = "SGLang"
    control_worker_cls = "reef.inference.engines.sglang.control:SGLangControl"
    backend_type = SGLangInferenceBackend

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Validate native settings before allocation and return an unstarted service."""
        values = dict(config)
        values["executor"] = engine_executor_class(values.get("executor", "auto"), SGLangExecutor, "SGLang")
        return cls(SGLangSettings(**values))

    def engine_environment(self) -> dict[str, str]:
        return engine_environment(self.config)
