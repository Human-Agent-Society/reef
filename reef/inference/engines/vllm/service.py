"""vLLM inference lifecycle with borrowed GPU reservations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.inference.engines.control import EngineInferenceService, engine_executor_class
from reef.inference.engines.vllm.backend import VLLMInferenceBackend
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.engines.vllm.control import VLLMExecutor
from reef.inference.engines.vllm.launch import engine_environment

#: The control RPC vocabulary of :class:`reef.inference.engines.vllm.control.VLLMControl`.


class VLLMInferenceService(EngineInferenceService[VLLMSettings]):
    """Own vLLM engines and the control actor; borrow the deployment allocation."""

    engine_name = "vLLM"
    control_worker_cls = "reef.inference.engines.vllm.control:VLLMControl"
    backend_type = VLLMInferenceBackend

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Validate native settings before allocation and return an unstarted service."""
        values = dict(config)
        values["executor"] = engine_executor_class(values.get("executor", "auto"), VLLMExecutor, "vLLM")
        return cls(VLLMSettings(**values))

    def engine_environment(self) -> dict[str, str]:
        return engine_environment(self.config)
