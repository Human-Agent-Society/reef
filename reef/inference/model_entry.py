"""One entry of the configuration that names a model at a provider: of ``inference.models`` or ``harness.models``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.config import folded_keys
from reef.core.model_metadata import ModelMetadata
from reef.inference.contracts import PROVIDER_APIS

#: The keys of a model entry (``ModelEntry.from_config``).
MODEL_KEYS = frozenset({"url", "model", "api", "timeout_s", "api_key", "api_key_env", "metadata"})


@dataclass(frozen=True)
class ModelEntry:
    """What one entry says about its model.

    Values: ``base_url`` is the provider's non-empty address, without ``/v1`` and without a slash at the end, and
    ``model`` its non-empty model ID. ``api`` is one of ``PROVIDER_APIS``. ``timeout_s`` is the time limit of a call in
    seconds, above 0. ``api_key`` is the provider's key, or None. ``api_key_env`` is the variable that the entry names
    for the key, or None. ``metadata`` is the model's metadata, or None.
    Purpose: ``ModelBinding.from_config`` makes the models of a harness from entries, and ``NamedModels.from_config``
    the models that recipe scripts call.
    """

    base_url: str
    model: str
    api: str
    timeout_s: float
    api_key: str | None
    api_key_env: str | None
    metadata: ModelMetadata | None

    @classmethod
    def from_config(cls, config: Mapping[str, Any], environ: Mapping[str, str], *, where: str) -> ModelEntry:
        """The entry of the section ``config``: ``url``, ``model``, optional ``api`` (default ``openai``),
        ``timeout_s`` (default 600), ``metadata`` (``ModelMetadata.from_config``), and the key as a literal ``api_key``
        or as ``api_key_env``, the name of a variable of ``environ``. The literal key comes first.

        A key takes hyphens or underscores. ``where`` names the section in errors. Raise ``ValueError`` for a key
        outside ``MODEL_KEYS`` and for a bad value. A variable without a value is no error: ``api_key`` is then None.
        """
        section = folded_keys(config, setting=where, known=MODEL_KEYS)

        def text(key: str) -> str | None:
            value = section.get(key)
            if value is None:
                return None
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{where}.{key.replace('_', '-')} must be a non-empty string")
            return value.strip()

        def required(key: str) -> str:
            value = text(key)
            if value is None:
                raise ValueError(f"{where}.{key} must be a non-empty string")
            return value

        api_key = text("api_key")
        api_key_env = text("api_key_env")
        if api_key is None and api_key_env is not None:
            api_key = environ.get(api_key_env, "").strip() or None
        try:
            timeout_s = float(section.get("timeout_s", 600.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}.timeout-s must be a number") from exc
        if not timeout_s > 0:
            raise ValueError(f"{where}.timeout-s must be positive")
        api = text("api") or "openai"
        if api not in PROVIDER_APIS:
            raise ValueError(f"{where}.api must be one of {', '.join(PROVIDER_APIS)}, not {api}")
        try:
            metadata = ModelMetadata.from_config(section["metadata"]) if "metadata" in section else None
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        return cls(required("url").rstrip("/"), required("model"), api, timeout_s, api_key, api_key_env, metadata)


__all__ = ["MODEL_KEYS", "ModelEntry"]
