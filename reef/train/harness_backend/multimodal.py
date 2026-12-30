"""The deployment's multimodal gateway (``harness.multimodal``): images, embeddings, speech and decisions.

One gateway serves the four routes behind a single key: OpenRouter by
default, or an OpenAI-compatible one (OrcaRouter, LiteLLM, ...). The
operator sets it once for the deployment, and a method reads it from its
job's services (``Services.multimodal``). Reefine gives it to its agent's
loopback gateway (:mod:`reef.train.harness_backend.methods.reefine.agent_gateway`),
which the agent and its trials reach without a provider key. Request bodies
pass through unchanged, in the gateway's own format; the preset only decides
where each route lands and how an agent lists the models. Reef's inference
service relays no multimodal call; only served models answer there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self
from urllib.parse import urlsplit

from reef.core.config import folded_keys

#: The multimodal routes that a method's gateway relays to the provider.
MULTIMODAL_ROUTES: tuple[str, ...] = ("/v1/images", "/v1/embeddings", "/v1/audio/speech", "/v1/decisions")


@dataclass(frozen=True)
class ProviderPreset:
    """A kind of multimodal gateway: its default address, its path for each Reef route it serves, and where its
    models are listed (``{base_url}`` and ``{modality}`` are filled in)."""

    name: str
    base_url: str | None
    paths: Mapping[str, str]
    models_url: str


PRESETS = {
    "openrouter": ProviderPreset(
        name="openrouter",
        base_url="https://openrouter.ai/api",
        paths={
            "/v1/images": "/v1/images",
            "/v1/embeddings": "/v1/embeddings",
            "/v1/audio/speech": "/v1/audio/speech",
            # OpenRouter's structured decision API lives outside /v1.
            "/v1/decisions": "/alpha/decisions",
        },
        models_url="{base_url}/v1/models?output_modalities={modality}",
    ),
    # OpenAI's routes, as the OpenAI-compatible gateways (OrcaRouter, LiteLLM, ...) serve them; no decisions.
    "openai-compatible": ProviderPreset(
        name="openai-compatible",
        base_url=None,
        paths={
            "/v1/images": "/v1/images/generations",
            "/v1/embeddings": "/v1/embeddings",
            "/v1/audio/speech": "/v1/audio/speech",
        },
        models_url="{base_url}/v1/models",
    ),
}
DEFAULT_PRESET = "openrouter"
#: The keys of ``harness.multimodal``.
MULTIMODAL_KEYS = frozenset({"preset", "url", "api_key", "api_key_env"})


@dataclass(frozen=True)
class MultimodalProvider:
    """One configured multimodal gateway: a preset, its address (no ``/v1`` suffix) and its key."""

    preset: ProviderPreset
    base_url: str
    api_key: str = field(repr=False)

    def upstream_path(self, route: str) -> str | None:
        """The provider's path for one of Reef's multimodal routes, or ``None`` when it serves none."""
        return self.preset.paths.get(route)

    def models_url(self, modality: str) -> str:
        """Where the provider lists its models of one output modality (``speech``, ``image``, ``embeddings``,
        ``decisions``)."""
        return self.preset.models_url.format(base_url=self.base_url, modality=modality)


def multimodal_gateway(section: object) -> tuple[ProviderPreset, str, str, str | None]:
    """The preset, the gateway's address, the key ("" for none) and the name of the key's environment variable (None
    for none) that ``section`` (``harness.multimodal``) names, with the defaults of the omitted keys.

    A key takes hyphens or underscores. Raise ``ValueError``, which names the setting, for a bad value, a key outside
    ``MULTIMODAL_KEYS``, and a key in both spellings. It reads no environment variable.
    """
    values = folded_keys(section, setting="harness.multimodal", known=MULTIMODAL_KEYS)
    for key, value in values.items():
        if value is not None and not isinstance(value, str):
            raise ValueError(f"harness.multimodal.{key.replace('_', '-')} must be a string")
    name = (values.get("preset") or DEFAULT_PRESET).strip()
    preset = PRESETS.get(name)
    if preset is None:
        raise ValueError(f"harness.multimodal.preset must be one of {', '.join(sorted(PRESETS))}, not {name!r}")
    address = (values.get("url") or preset.base_url or "").strip().rstrip("/")
    if not address:
        raise ValueError(f"harness.multimodal.url is required with the preset {name}: the gateway's address, no /v1")
    try:
        parsed = urlsplit(address)
        usable = parsed.scheme in ("http", "https") and parsed.hostname and "@" not in parsed.netloc
        usable = usable and not (parsed.query or parsed.fragment) and parsed.port != 0
    except ValueError:
        # An address that does not split, such as one with a port that is no number.
        usable = False
    if not usable:
        raise ValueError(
            "harness.multimodal.url must be an absolute http or https URL without credentials, query or fragment"
        )
    if parsed.path.endswith("/v1"):
        raise ValueError("harness.multimodal.url is the gateway's address without /v1: Reef adds it to each route")
    key_variable = (values.get("api_key_env") or "").strip() or None
    if values.get("api_key_env") is not None and key_variable is None:
        raise ValueError("harness.multimodal.api-key-env must name an environment variable")
    return preset, address, (values.get("api_key") or "").strip(), key_variable


@dataclass(frozen=True)
class MultimodalSettings:
    """``harness.multimodal``, read: the deployment's multimodal gateway and the operator's key for it.

    Values: ``preset`` is one of ``PRESETS``. ``base_url`` is the gateway's
    absolute HTTP(S) address, with no trailing slash and no ``/v1`` suffix.
    ``api_key`` is the operator's key, "" for none.
    Purpose: the harness training component reads it from the deployment
    (``from_config``), and each job's services give a method the gateway with
    the key that applies (``provider``).
    """

    preset: ProviderPreset
    base_url: str
    api_key: str = field(default="", repr=False)

    @classmethod
    def from_config(cls, section: object, environ: Mapping[str, str]) -> Self:
        """The settings of ``section`` (``multimodal_gateway``), with the key of ``environ`` that ``api-key-env``
        names when ``api-key`` gives none.

        An empty ``api-key`` is no key, as for ``inference.upstream-api-key``. Raise ``ValueError`` for a section that
        ``multimodal_gateway`` refuses, and for an ``api-key-env`` whose variable it needs and has no value.
        """
        preset, base_url, key, key_variable = multimodal_gateway(section)
        if not key and key_variable is not None:
            key = environ.get(key_variable, "").strip()
            if not key:
                raise ValueError(f"harness.multimodal.api-key-env names {key_variable}, which has no value")
        return cls(preset, base_url, key)

    def provider(self, upstream_url: str | None, upstream_api_key: str | None) -> MultimodalProvider | None:
        """The gateway for a job whose served model is at ``upstream_url`` with the key ``upstream_api_key``.

        Its key is ``api_key``, else the served model's when that model is at the same address. ``None`` without
        either: the job has no multimodal gateway.
        """
        key = self.api_key
        if not key and upstream_url and upstream_url.strip().rstrip("/") == self.base_url:
            key = upstream_api_key or ""
        return MultimodalProvider(preset=self.preset, base_url=self.base_url, api_key=key) if key else None


__all__ = [
    "DEFAULT_PRESET",
    "MULTIMODAL_KEYS",
    "MULTIMODAL_ROUTES",
    "PRESETS",
    "MultimodalProvider",
    "MultimodalSettings",
    "ProviderPreset",
    "multimodal_gateway",
]
