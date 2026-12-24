"""SGLang inference lifecycle with borrowed GPU reservations."""

from __future__ import annotations

from reef.inference.engines.control import EngineInferenceService
from reef.inference.engines.sglang.config import SGLangSettings


class SGLangInferenceService(EngineInferenceService[SGLangSettings]):
    """Own SGLang engines and the control actor; borrow the deployment allocation.

    Values: the values of ``EngineInferenceService`` whose settings are ``SGLangSettings``.
    Purpose: ``inference.backend: sglang`` selects it; the inference component builds it with ``from_config``.
    """

    settings_type = SGLangSettings
