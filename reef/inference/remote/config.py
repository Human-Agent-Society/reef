"""Settings and HTTP routes shared by the remote inference component and its clients."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any
from urllib.parse import urlsplit

from reef.core.config import config_option
from reef.core.values import JsonValue

#: A component's own control routes, and each engine group's, are under this path. Any other path under an engine
#: group's URL (``engine_group_url``) is an inference request for that group's engines.
CONTROL_PATH = "/reef/control/v1"
#: Each engine group of a component has its routes under ``<component URL>/groups/<group>``.
ENGINE_GROUPS_PATH = "/groups"
#: The engine group that serves a deployment's one model.
DEFAULT_ENGINE_GROUP = "default"
#: An engine group's name: 1 to 255 ASCII letters, digits, ``-`` and ``_``, starting with a letter or a digit. A
#: serving runtime's group names carry their model (``reef.inference.engine_groups.engine_group_name``).
ENGINE_GROUP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,254}")
#: The control request header with the sender's serving-owner sequence, a positive decimal integer.
OWNER_SEQUENCE_HEADER = "x-reef-owner-sequence"
DEFAULT_CONTROL_TOKEN_ENV = "REEF_REMOTE_CONTROL_TOKEN"
DEFAULT_INFERENCE_TOKEN_ENV = "REEF_REMOTE_INFERENCE_TOKEN"

#: The options of each built-in engine that keep KV outside the engine: a storage backend, or a KV connector.
#: The pause before a change of weights clears the engine's own prefix cache only, which includes SGLang's
#: host-memory tier (``enable_hierarchical_cache``).
EXTERNAL_KV_CACHE_OPTIONS: dict[str, frozenset[str]] = {
    "sglang": frozenset({"hicache_storage_backend", "enable_lmcache"}),
    "vllm": frozenset({"kv_transfer_config", "kv_offloading_size", "kv_offloading_backend"}),
}


def require_no_external_kv_cache(engine: str, config: Mapping[str, Any]) -> None:
    """Refuse engine input whose KV cache can outlive a change of weights.

    ``engine`` is "sglang" or "vllm". ``config`` is the input of that engine's inference service; its ``options``
    hold the engine's native options, whose names may use dashes or underscores. Raise ``ValueError`` when an
    ``EXTERNAL_KV_CACHE_OPTIONS`` name of ``engine`` has a value other than None and False, which are the values
    of an option that is off.

    A component that keeps each request on its weights applies this before it starts engines, and so does the
    runtime that asks for that protection. Rollout engines and plain endpoints claim no binding to published
    weights, so they do not apply it.
    """
    names = {
        name.replace("-", "_")
        for name, value in config.get("options", {}).items()
        if value is not None and value is not False
    }
    if external := sorted(names & EXTERNAL_KV_CACHE_OPTIONS[engine]):
        raise ValueError(
            f"no pause clears a KV cache outside the {engine} engines, so engines that keep each request on its "
            f"weights cannot use these options: {', '.join(external)}"
        )


def component_url(value: object, setting: str) -> str:
    """The base URL ``value`` of an inference component, without trailing slashes.

    Raise ``ValueError``, which names ``setting``, unless ``value`` is an HTTP(S) URL string with a host and
    without credentials, query or fragment.
    """
    if not isinstance(value, str):
        raise ValueError(f"{setting} must be a string")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{setting} must be an HTTP(S) URL without credentials, query or fragment")
    return value.rstrip("/")


def engine_group_url(component: str, group: str) -> str:
    """The base URL of the engine group ``group`` on the component at the base URL ``component``.

    The group's control routes are under ``CONTROL_PATH`` of this URL, and every other path of it reaches the group's
    engines. Raise ``ValueError`` unless ``group`` matches ``ENGINE_GROUP_NAME``.
    """
    if not ENGINE_GROUP_NAME.fullmatch(group):
        raise ValueError(f"engine group name {group!r} must match {ENGINE_GROUP_NAME.pattern}")
    return f"{component.rstrip('/')}{ENGINE_GROUPS_PATH}/{group}"


@dataclass(frozen=True)
class RemoteComponent:
    """One inference component of a deployment, and the GPUs that the deployment's engine groups may hold on it.

    Values: ``url`` is the component's HTTP(S) base URL (``component_url``), without trailing slashes. ``num_gpus``
    is None, or a positive int: the GPUs that the deployment's engine groups hold on the component together. None
    leaves room for one engine group, whatever its size; the component started with ``--num-gpus`` refuses a group
    that does not fit.

    Purpose: ``RemoteInferenceSettings.components`` holds one for each component; the serving runtime places engine
    groups on them (``engine_groups``).
    """

    url: str
    num_gpus: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "url", component_url(self.url, "url"))
        if self.num_gpus is not None and (
            isinstance(self.num_gpus, bool) or not isinstance(self.num_gpus, int) or self.num_gpus <= 0
        ):
            raise ValueError("num-gpus must be a positive integer")

    def engine_groups(self, group_gpus: int) -> int:
        """How many engine groups of ``group_gpus`` GPUs fit on the component at once: 1 when ``num_gpus`` is None."""
        return 1 if self.num_gpus is None else self.num_gpus // group_gpus

    def to_dict(self) -> dict[str, JsonValue]:
        return {"url": self.url, "num_gpus": self.num_gpus}


@dataclass(frozen=True)
class RemoteInferenceSettings:
    """How the control plane reaches a deployment's remote inference components.

    - ``components`` holds one ``RemoteComponent`` for each inference component, with distinct URLs; at least one.
      Every component runs the same engine with the same options, each engine group on its own GPUs. The first one
      runs the engines of adapter serving and of a trainer's rollouts; full-weight serving places an engine group
      for each served checkpoint on any component with room for it. ``url`` is the first component's URL.
    - ``control_token_env`` and ``inference_token_env`` name two different
      environment variables. They hold the bearer tokens for control routes
      and for inference requests, which every component accepts.
    - ``startup_timeout_s`` is positive and bounds one engine start, including
      the model download on the component.
    - ``model_path`` is the model that each component loads: a Hugging Face
      repository ID or a path on the component's host, or None before
      deployment resolution. Resolution fills it with ``inference.model-path``
      as the file names it, before this host downloads anything, because a
      local snapshot path means nothing on the component's host.
    - ``shared_filesystem`` is True when every component sees the control plane's files at the same paths, as a
      component on the control plane's host does. A full-weight load then sends the snapshot's path, and the
      component, started with ``--shared-filesystem``, reads the files in place. False uploads the files.

    The values come from the ``inference.remote`` section, whose presence runs
    the engines that ``inference.backend`` names on the components. Service
    deployment validates them; the remote inference service reads them.
    """

    components: tuple[RemoteComponent, ...] = config_option(
        help=(
            "The inference components, each with its url and, optionally, num-gpus: the GPUs that the engine "
            "groups may hold on it together. Without num-gpus a component holds one engine group. Full-weight "
            "serving places an engine group for each served checkpoint on a component with room for it."
        )
    )
    control_token_env: str = config_option(
        DEFAULT_CONTROL_TOKEN_ENV,
        help=(
            "Environment variable that holds the component's control token. It must differ from "
            "inference.remote.inference-token-env."
        ),
    )
    inference_token_env: str = config_option(
        DEFAULT_INFERENCE_TOKEN_ENV,
        help=(
            "Environment variable that holds the component's inference token. It must differ from "
            "inference.remote.control-token-env."
        ),
    )
    startup_timeout_s: float = config_option(
        3600.0,
        help="Deadline of one engine start on the component, in seconds, including the model download.",
    )
    model_path: str | None = config_option(
        None,
        help=(
            "Model that the component loads: a Hugging Face repository ID or a path on the component's host. "
            "Unset takes inference.model-path as written."
        ),
    )
    shared_filesystem: bool = config_option(
        False,
        help=(
            "Whether the components see the control plane's files at the same paths. A full-weight load then "
            "sends the path instead of uploading the files; each component must run with --shared-filesystem. "
            "reef serve sets it for the component that it starts on its own host."
        ),
    )

    def __post_init__(self) -> None:
        # A string or a mapping is no list of components.
        if not isinstance(self.components, (list, tuple)) or not self.components:
            raise ValueError("inference.remote.components must be a non-empty list of components")
        components: list[RemoteComponent] = []
        for index, component in enumerate(self.components):
            try:
                components.append(component if isinstance(component, RemoteComponent) else remote_component(component))
            except ValueError as exc:
                raise ValueError(f"inference.remote.components[{index}]: {exc}") from exc
        urls = [component.url for component in components]
        if repeated := sorted({url for url in urls if urls.count(url) > 1}):
            raise ValueError(
                f"inference.remote.components must name each component once; it repeats {', '.join(repeated)}"
            )
        object.__setattr__(self, "components", tuple(components))
        for name, value in (
            ("control-token-env", self.control_token_env),
            ("inference-token-env", self.inference_token_env),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"inference.remote.{name} must be a non-empty string")
        if self.control_token_env == self.inference_token_env:
            raise ValueError("inference.remote control and inference tokens must use different variables")
        if (
            isinstance(self.startup_timeout_s, bool)
            or not isinstance(self.startup_timeout_s, (int, float))
            or not math.isfinite(self.startup_timeout_s)
            or self.startup_timeout_s <= 0
        ):
            raise ValueError("inference.remote.startup-timeout-s must be a positive number")
        if self.model_path is not None and (not isinstance(self.model_path, str) or not self.model_path.strip()):
            raise ValueError("inference.remote.model-path must be a non-empty string")
        if not isinstance(self.shared_filesystem, bool):
            raise ValueError("inference.remote.shared-filesystem must be true or false")

    @property
    def url(self) -> str:
        """The first component's URL."""
        return self.components[0].url

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RemoteInferenceSettings:
        """Read the public section; keys may use dashes or underscores.

        An older section names its components as ``url`` and ``slot-urls``, each a component without ``num-gpus``;
        it cannot also name ``components``.
        """
        if not isinstance(value, Mapping):
            raise ValueError("inference.remote must be an object")
        values = {str(key).replace("-", "_"): item for key, item in value.items()}
        older = {name: values.pop(name) for name in ("url", "slot_urls") if name in values}
        unknown = sorted(set(values) - {field.name for field in fields(cls)})
        if unknown:
            raise ValueError(f"unknown inference.remote fields: {', '.join(unknown)}")
        if older:
            if "components" in values:
                raise ValueError("inference.remote names its components in components, or in url and slot-urls")
            if "url" not in older:
                raise ValueError("inference.remote.slot-urls needs inference.remote.url")
            slot_urls = older.get("slot_urls", ())
            # A string is a sequence of characters, not a list of URLs.
            if not isinstance(slot_urls, (list, tuple)):
                raise ValueError("inference.remote.slot-urls must be a list of URLs")
            urls = [component_url(older["url"], "inference.remote.url")]
            urls.extend(
                component_url(url, f"inference.remote.slot-urls[{index}]") for index, url in enumerate(slot_urls)
            )
            values["components"] = [{"url": url} for url in urls]
        if "components" not in values:
            raise ValueError("inference.remote requires components")
        return cls(**values)

    def to_dict(self) -> dict[str, JsonValue]:
        """The settings as JSON values under their field names; ``components`` is a list of objects.

        ``from_mapping`` reads the mapping back as equal settings, also after a JSON or YAML round trip. The mapping
        names the token variables and holds no token.
        """
        components: list[JsonValue] = [component.to_dict() for component in self.components]
        return {
            "components": components,
            "control_token_env": self.control_token_env,
            "inference_token_env": self.inference_token_env,
            "startup_timeout_s": self.startup_timeout_s,
            "model_path": self.model_path,
            "shared_filesystem": self.shared_filesystem,
        }

    def token(self, variable: str, environ: Mapping[str, str]) -> str:
        """The bearer token in ``variable``; a missing or empty value is an error."""
        token = environ.get(variable, "").strip()
        if not token:
            raise ValueError(f"the remote inference component requires the environment variable {variable}")
        return token


def remote_component(value: object) -> RemoteComponent:
    """The ``RemoteComponent`` that the public mapping ``value`` describes: ``url`` and, optionally, ``num-gpus``."""
    if not isinstance(value, Mapping):
        raise ValueError("a component is an object with a url")
    values = {str(key).replace("-", "_"): item for key, item in value.items()}
    if unknown := sorted(set(values) - {"url", "num_gpus"}):
        raise ValueError(f"unknown component fields: {', '.join(unknown)}")
    if "url" not in values:
        raise ValueError("a component needs a url")
    return RemoteComponent(**values)
