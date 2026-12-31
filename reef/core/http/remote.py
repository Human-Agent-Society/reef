"""Reef control operations on remote inference components and engine groups.

The component lists groups. All other operations address one group. The
controller sends the owner's sequence and the server fences stale requests.
The provider owns the model request body.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Self, cast
from urllib.parse import quote

from reef.core.http.routes import Route, check_routes
from reef.core.weight_layout import WEIGHT_LAYOUTS, WeightLayout
from reef.protocol.base import ReefError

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


LIST_GROUPS = ("GET", "groups")
START = ("PUT", "engines")
STOP = ("DELETE", "engines")
HEALTH = ("GET", "health")
LOAD_IDS = ("GET", "runtime-load-ids")
INITIALIZE = ("POST", "initialize-version")
PAUSE = ("POST", "pause")
RESUME = ("POST", "resume")
RECOVER = ("POST", "recover")
ABORT = ("POST", "abort")
RECEIVER_ACTIONS = (PAUSE, RESUME, RECOVER, ABORT)
RECEIVER = ("POST", "{operation:" + "|".join(action for _, action in RECEIVER_ACTIONS) + "}")
WEIGHTS = ("PUT", "weights")
UNLOAD = ("DELETE", "adapters/{name}")
GROUP_OPERATIONS = (START, STOP, HEALTH, LOAD_IDS, INITIALIZE, RECEIVER, WEIGHTS, UNLOAD)
GROUP_ROOT = ENGINE_GROUPS_PATH + "/{group}"
COMPONENT_GROUPS = Route(LIST_GROUPS[0], CONTROL_PATH + "/" + LIST_GROUPS[1])
GROUP_ROUTES = MappingProxyType(
    {(method, path): Route(method, GROUP_ROOT + CONTROL_PATH + "/" + path) for method, path in GROUP_OPERATIONS}
)
check_routes((COMPONENT_GROUPS, *GROUP_ROUTES.values()))


def unload_adapter(name: str) -> tuple[str, str]:
    """Return the control method and relative path for one escaped adapter name."""
    return UNLOAD[0], UNLOAD[1].format(name=quote(name, safe=""))


def engine_group_url(component: str, group: str) -> str:
    """The base URL of the engine group ``group`` on the component at the base URL ``component``.

    The group's control routes are under ``CONTROL_PATH`` of this URL, and every other path of it reaches the group's
    engines. Raise ``ValueError`` unless ``group`` matches ``ENGINE_GROUP_NAME``.
    """
    if not ENGINE_GROUP_NAME.fullmatch(group):
        raise ValueError(f"engine group name {group!r} must match {ENGINE_GROUP_NAME.pattern}")
    return f"{component.rstrip('/')}{ENGINE_GROUPS_PATH}/{group}"


def owner_sequence(value: str | None) -> int:
    """Parse the required positive ASCII decimal header. The server compares it with the current owner."""
    if value is None or not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise ValueError("a serving-owner sequence is required")
    return int(value)


class PinningConflictError(ReefError, ValueError):
    """A pinned group cannot switch to an unpinned start before a component restart."""


@dataclass(frozen=True)
class EngineStart:
    """One request to start a named backend with its configuration and a positive GPU count.

    A pinned request supplies an adapter or full layout and a positive
    finite drain timeout in seconds. Unpinned starts omit those fields on the wire.
    The component decides which backend can run, and whether enough GPUs are free.
    """

    backend: str
    config: Mapping[str, Any]
    num_gpus: int
    request_pinning: bool = False
    weight_layout: WeightLayout = "full"
    drain_timeout_s: float = 300.0

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend or not isinstance(self.config, Mapping):
            raise ValueError("the engine request needs a backend name and its config object")
        if type(self.num_gpus) is not int or self.num_gpus <= 0:
            raise ValueError("the engine request needs a positive num_gpus")
        if not isinstance(self.request_pinning, bool):
            raise ValueError("request_pinning must be a bool")
        if self.weight_layout not in WEIGHT_LAYOUTS:
            raise ValueError("request pinning requires a built-in engine and a weight layout")
        if (
            isinstance(self.drain_timeout_s, bool)
            or not isinstance(self.drain_timeout_s, (int, float))
            or not math.isfinite(self.drain_timeout_s)
            or self.drain_timeout_s <= 0
        ):
            raise ValueError("drain_timeout_s must be positive and finite")

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {"backend": self.backend, "config": dict(self.config), "num_gpus": self.num_gpus}
        if self.request_pinning:
            payload.update(
                request_pinning=True, weight_layout=self.weight_layout, drain_timeout_s=self.drain_timeout_s
            )
        return payload

    @classmethod
    def from_json(cls, body: object, *, engine: str, pinned: bool) -> Self:
        """Decode the legacy and pinned forms for the component's engine and current pinning state."""
        if not isinstance(body, Mapping):
            raise ValueError("the engine request must be a JSON object")
        backend, config = body.get("backend"), body.get("config")
        if not isinstance(backend, str) or not backend or not isinstance(config, Mapping):
            raise ValueError("the engine request needs a backend name and its config object")
        if backend != engine:
            raise ValueError(f"this component starts only {engine!r} engines, not {backend!r}")
        num_gpus = body.get("num_gpus")
        pinning = body.get("request_pinning", False)
        if type(num_gpus) is not int or num_gpus <= 0:
            raise ValueError("the engine request needs a positive num_gpus")
        if pinned and pinning is False:
            raise PinningConflictError("restart the component before disabling request pinning")
        if pinning is True and backend not in ("sglang", "vllm"):
            raise ValueError("request pinning requires a built-in engine and a weight layout")
        return cls(
            backend,
            config,
            num_gpus,
            pinning,
            body.get("weight_layout", "full") if pinning else "full",
            body.get("drain_timeout_s", 300.0) if pinning else 300.0,
        )


def weight_query(layout: WeightLayout, adapter_name: str | None, runtime_load_id: str | None) -> dict[str, str]:
    """Encode the weight metadata common to directory and streamed uploads."""
    query: dict[str, str] = {"layout": layout}
    if adapter_name is not None:
        query["adapter_name"] = adapter_name
    if runtime_load_id is not None:
        query["runtime_load_id"] = runtime_load_id
    return query


def weight_fields(query: Mapping[str, str]) -> tuple[WeightLayout, str | None, str | None, str | None]:
    """Read the layout, adapter, load ID and optional host path before the server checks file access."""
    layout = query.get("layout")
    adapter_name = query.get("adapter_name")
    if layout not in WEIGHT_LAYOUTS or (adapter_name is None) != (layout == "full"):
        raise ValueError("weights need layout full, or layout adapter with an adapter_name")
    return cast(WeightLayout, layout), adapter_name, query.get("runtime_load_id"), query.get("path")


def health_report(
    instance: str, *, engines: bool, pinned: bool, uncertain: bool, engines_healthy: bool = True
) -> dict[str, object]:
    """Return the process and engine state. Only pinned engines expose binding and engine health."""
    return {
        "ok": True,
        "instance": instance,
        "engines": engines,
        **(
            {"request_pinning": True, "binding_uncertain": uncertain, "engines_healthy": engines_healthy}
            if pinned
            else {}
        ),
    }


def version_id(body: object) -> str:
    """Read the nonempty load ID for version initialization."""
    value = body.get("runtime_load_id") if isinstance(body, Mapping) else None
    if not isinstance(value, str) or not value:
        raise ValueError("initialize-version needs a runtime_load_id")
    return value


def started_instance(answer: object, *, pinned: bool) -> str:
    """Return the process that confirmed this start, requiring confirmation of requested pinning."""
    if not isinstance(answer, Mapping) or not isinstance(answer.get("instance"), str) or not answer["instance"]:
        raise RuntimeError(f"remote inference started engines without naming its process: {answer!r}")
    if pinned and answer.get("request_pinning") is not True:
        raise RuntimeError("the inference component did not confirm request pinning")
    return answer["instance"]


def adapter_loads_while_serving(answer: object) -> bool:
    """Whether the component that gave this start answer loads and unloads adapters while its engines generate.

    A component of an earlier Reef names no such field and refuses these loads.
    """
    return isinstance(answer, Mapping) and answer.get("adapter_loads_while_serving") is True


def engines_lost(answer: object, instance: str | None) -> bool:
    """Whether the health reply names another process or reports stopped engines."""
    if not isinstance(answer, Mapping) or not isinstance(answer.get("engines"), bool):
        raise RuntimeError(f"remote inference returned an invalid health report: {answer!r}")
    return answer.get("instance") != instance or not answer["engines"]


def loaded_versions(answer: object) -> list[str]:
    """Read the ordered IDs reported by a running engine group."""
    versions = answer.get("runtime_load_ids") if isinstance(answer, Mapping) else None
    if not isinstance(versions, list) or not all(isinstance(version, str) for version in versions):
        raise RuntimeError(f"remote inference returned invalid runtime load IDs: {answer!r}")
    return versions


def replaced_engines(answer: object) -> int:
    """Read the count of engines replaced during recovery."""
    replaced = answer.get("replaced") if isinstance(answer, Mapping) else None
    if isinstance(replaced, bool) or not isinstance(replaced, int) or replaced < 0:
        raise RuntimeError(f"remote inference returned an invalid replaced-engine count: {answer!r}")
    return replaced
