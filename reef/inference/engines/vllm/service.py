"""vLLM inference lifecycle with borrowed GPU reservations."""

from __future__ import annotations

from reef.inference.engines.control import EngineInferenceService
from reef.inference.engines.vllm.config import VLLMSettings


class VLLMInferenceService(EngineInferenceService[VLLMSettings]):
    """Own vLLM engines and the control actor; borrow the deployment allocation.

    Values: the values of ``EngineInferenceService`` whose settings are ``VLLMSettings``.
    Purpose: ``inference.backend: vllm`` selects it; the inference component builds it with ``from_config``.
    """

    settings_type = VLLMSettings
