"""Runtime routing decision and adapter built from a validated routing manifest."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from reef.core.http.wire import SCENARIO_HEADER, decode_header_value
from reef.inference.http import HttpInferenceHandler, ProviderRequestHeaders
from reef.routing.manifest import (
    DEFAULT_RULE,
    MAX_READINESS_TIMEOUT_SECONDS,
    RESERVED_HEADER_PREFIX,
    RESERVED_HEADERS,
    RULE_NAME,
    SHA256_DIGEST,
    SINGLE_VALUE_HEADERS,
    RoutingRequestError,
    RoutingScenario,
    RoutingSnapshot,
    RoutingTarget,
    finite_positive_seconds,
    is_router_config_hash,
    manifest_string,
    reserved_model_name,
)


@dataclass(frozen=True)
class RoutingDecision:
    """The target one routed request uses, and why, under the snapshot it was admitted with.

    Values: ``target`` is an enabled ``RoutingTarget``. ``snapshot_version`` is a ``sha256:<hex>`` digest, and
    ``scenario`` and ``original_selector`` are manifest strings. The ``reason`` cases are exhaustive:

    - ``explicit_pin``: the caller named the target, so ``original_selector == target.target_id``, and
      ``rule_name`` and ``router_config_hash`` are None.
    - ``default``: the router chose the Scenario's default, so ``rule_name == DEFAULT_RULE``.
    - ``rule``: the router matched a keyword or domain rule, so ``rule_name`` matches ``RULE_NAME`` and is not
      ``DEFAULT_RULE``.

    For ``default`` and ``rule``, ``router_config_hash`` is a router runtime hash: that of the router that
    selected.
    Purpose: ``RoutingAdapter.explicit_decision`` makes pins and ``checked_selection`` makes the other two,
    with the snapshot's automatic model as ``original_selector``. ``explicit_decision`` and
    ``RoutingPreviewClient.select`` first check that the Scenario is the snapshot's own. Both makers then
    check that the target belongs to that Scenario. A decision alone can check neither. The request keeps
    one decision for its provider call and every retry; ``metadata`` is its stored record form.
    """

    target: RoutingTarget
    snapshot_version: str
    scenario: str
    original_selector: str
    reason: Literal["default", "rule", "explicit_pin"]
    rule_name: str | None = None
    #: The Semantic Router runtime that selected an automatic request; None for an explicit pin.
    router_config_hash: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target, RoutingTarget) or not self.target.enabled:
            raise ValueError("a routing decision must use an enabled routing target")
        if not isinstance(self.snapshot_version, str) or not SHA256_DIGEST.fullmatch(self.snapshot_version):
            raise ValueError("a routing decision's snapshot_version must be a sha256 digest")
        manifest_string(self.scenario, "routing decision scenario")
        manifest_string(self.original_selector, "routing decision selector")
        if self.reason == "explicit_pin":
            if (
                self.original_selector != self.target.target_id
                or self.rule_name is not None
                or self.router_config_hash is not None
            ):
                raise ValueError("an explicit pin names its own target and has no rule or router runtime")
            return
        if self.reason == "default":
            selected_by_rule = self.rule_name == DEFAULT_RULE
        elif self.reason == "rule":
            selected_by_rule = (
                isinstance(self.rule_name, str)
                and RULE_NAME.fullmatch(self.rule_name) is not None
                and self.rule_name != DEFAULT_RULE
            )
        else:
            raise ValueError("a routing decision's reason must be default, rule or explicit_pin")
        if not selected_by_rule:
            raise ValueError(f"a {self.reason} decision has the wrong rule name")
        if not is_router_config_hash(self.router_config_hash):
            raise ValueError("an automatic routing decision needs the selecting router's runtime hash")

    def metadata(self) -> dict[str, object]:
        """Return server-owned selection fields for the stored record only."""
        return {
            "target_id": self.target.target_id,
            "role": self.target.role,
            "provider_model": self.target.provider_model,
            "model_revision": self.target.revision,
            "identity_source": "deployment_manifest",
            "policy_id": "static",
            "policy_version": self.snapshot_version,
            "snapshot_version": self.snapshot_version,
            "router_config_hash": self.router_config_hash,
            "original_selector": self.original_selector,
            "reason": self.reason,
            "rule_name": self.rule_name,
        }


@dataclass(frozen=True)
class RoutingAdapter:
    """One published routing policy: the manifest, its router runtime, and a separate HTTP handler per target.

    Values: ``snapshot`` is a ``RoutingSnapshot``. ``router_config_hash`` is None or a router runtime hash
    (``is_router_config_hash``). ``handlers`` (to ``HttpInferenceHandler`` values) and ``api_keys`` are
    read-only mappings whose keys are target IDs of ``snapshot``; either may be partial or empty. Each
    credential is a non-empty string. ``readiness_timeout_s`` is finite with
    ``0 < readiness_timeout_s ≤ MAX_READINESS_TIMEOUT_SECONDS``. ``inference_timeout_s`` is finite and
    positive. ``credential_environment`` is a read-only copy of a mapping from environment variable names to
    values; it is excluded from ``repr`` and equality.
    Purpose: ``from_snapshot`` makes an adapter with one handler per enabled target, each waiting up to
    ``inference_timeout_s``, and with a credential only for an enabled target that names ``api_key_env``,
    read from ``credential_environment``; the others call their provider without one. ``from_manifest``
    makes the first adapter of a service from its startup environment. ``RoutingPublication`` makes every
    later one with ``from_snapshot`` and the current adapter's ``credential_environment`` and
    ``inference_timeout_s``, so a published policy gets new handlers for its own targets and endpoints.
    A request captures one adapter when it is admitted and keeps it for selection, its provider call and
    every retry. With ``router_config_hash`` None no automatic request can select: a managed child starts
    this way, closed. ``handler_for`` reports a target without a handler as unavailable (503).
    """

    snapshot: RoutingSnapshot
    #: The verified Semantic Router runtime whose previews select for this policy. None until the owner
    #: verifies one: a managed child starts this way, closed, and no automatic request can select.
    router_config_hash: str | None
    handlers: Mapping[str, HttpInferenceHandler]
    api_keys: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    readiness_timeout_s: float = MAX_READINESS_TIMEOUT_SECONDS
    #: The longest one provider call of a handler may take; a later policy's handlers get the same.
    inference_timeout_s: float = 300.0
    #: Where a later policy's handlers read the credentials that its targets name.
    credential_environment: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, RoutingSnapshot):
            raise ValueError("a routing adapter needs a routing snapshot")
        if self.router_config_hash is not None and not is_router_config_hash(self.router_config_hash):
            raise ValueError("router_config_hash must be 64 lowercase hexadecimal characters")
        object.__setattr__(self, "handlers", MappingProxyType(dict(self.handlers)))
        object.__setattr__(self, "api_keys", MappingProxyType(dict(self.api_keys)))
        object.__setattr__(self, "credential_environment", MappingProxyType(dict(self.credential_environment)))
        if not (set(self.handlers) | set(self.api_keys)).issubset(self.snapshot.targets):
            raise ValueError("routing handlers and credentials must belong to the snapshot's targets")
        if not all(isinstance(handler, HttpInferenceHandler) for handler in self.handlers.values()):
            raise ValueError("routing handlers must be HTTP inference handlers")
        if any(not isinstance(key, str) or not key for key in self.api_keys.values()):
            raise ValueError("routing credentials must be non-empty strings")
        if not all(
            isinstance(name, str) and isinstance(value, str) for name, value in self.credential_environment.items()
        ):
            raise ValueError("a routing credential environment must map variable names to strings")
        readiness = self.readiness_timeout_s
        if not finite_positive_seconds(readiness) or readiness > MAX_READINESS_TIMEOUT_SECONDS:
            raise ValueError(f"routing readiness timeout must be in (0, {MAX_READINESS_TIMEOUT_SECONDS:g}] seconds")
        if not finite_positive_seconds(self.inference_timeout_s):
            raise ValueError("routing inference timeout must be finite positive seconds")

    @classmethod
    def from_snapshot(
        cls,
        snapshot: RoutingSnapshot,
        *,
        router_config_hash: str | None,
        credential_environment: Mapping[str, str],
        timeout_s: float,
    ) -> RoutingAdapter:
        """An adapter of ``snapshot`` with a new handler per enabled target, each waiting up to ``timeout_s``.

        A credential is read only for an enabled target that names ``api_key_env``; a variable that is present
        is usable even when no earlier policy named it. Credential values are kept out of metadata and errors.

        Raises:
            ValueError: An enabled target names a variable that ``credential_environment`` lacks or holds
                empty, or a value is outside its domain.
        """
        handlers: dict[str, HttpInferenceHandler] = {}
        api_keys: dict[str, str] = {}
        for target in snapshot.targets.values():
            if not target.enabled:
                continue
            key = credential_environment.get(target.api_key_env) if target.api_key_env is not None else None
            if target.api_key_env is not None and not key:
                raise ValueError(
                    f"routing target {target.target_id!r} requires environment variable {target.api_key_env}"
                )
            if key is not None:
                api_keys[target.target_id] = key
            handlers[target.target_id] = HttpInferenceHandler(
                target.url,
                request_headers=ProviderRequestHeaders(key) if key is not None else None,
                timeout_s=timeout_s,
            )
        return cls(
            snapshot,
            router_config_hash,
            handlers,
            api_keys,
            min(timeout_s, MAX_READINESS_TIMEOUT_SECONDS),
            timeout_s,
            credential_environment,
        )

    @classmethod
    def from_manifest(
        cls,
        path: str | Path,
        *,
        router_config_hash: str | None,
        environ: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
    ) -> RoutingAdapter:
        """The adapter of the manifest at ``path``, reading credentials from ``environ`` (default: this process's
        environment as it is now); see ``from_snapshot``."""
        return cls.from_snapshot(
            RoutingSnapshot.load(path),
            router_config_hash=router_config_hash,
            credential_environment=os.environ if environ is None else environ,
            timeout_s=timeout_s,
        )

    async def check_ready(self) -> None:
        """Check configured model availability; this does not verify model weights.

        Each endpoint must answer ``/v1/models`` with HTTP 200 and a JSON model list that names every configured
        model. The list is read as JSON whatever its media type: SGLang's model gateway labels its JSON as text.
        """
        from aiohttp import ClientError, ClientSession, ClientTimeout

        probes: dict[tuple[str, str | None], set[str]] = {}
        for target in self.snapshot.targets.values():
            if target.enabled:
                endpoint = (target.url.rstrip("/"), self.api_keys.get(target.target_id))
                probes.setdefault(endpoint, set()).add(target.provider_model)
        semaphore = asyncio.Semaphore(8)

        async def probe_endpoint(
            session: ClientSession, endpoint: tuple[str, str | None], expected_models: set[str]
        ) -> None:
            url, key = endpoint
            headers = {"Authorization": f"Bearer {key}"} if key is not None else {}
            async with semaphore:
                try:
                    async with session.get(f"{url}/v1/models", headers=headers) as response:
                        if response.status != 200:
                            raise RoutingRequestError(
                                f"routing readiness check returned HTTP {response.status}",
                                code="target_unavailable",
                                status=503,
                            )
                        payload: object = await response.json(content_type=None)
                except (ClientError, TimeoutError, ValueError) as exc:  # ValueError: a body that is not JSON text
                    raise RoutingRequestError(
                        "routing readiness check failed", code="target_unavailable", status=503
                    ) from exc
            model_entries = payload.get("data") if isinstance(payload, Mapping) else None
            if not isinstance(model_entries, list):
                raise RoutingRequestError(
                    "routing readiness response must contain a model list", code="target_unavailable", status=503
                )
            actual_models = {
                item["id"] for item in model_entries if isinstance(item, Mapping) and isinstance(item.get("id"), str)
            }
            if not expected_models.issubset(actual_models):
                raise RoutingRequestError(
                    "routing provider does not expose all configured models", code="target_unavailable", status=503
                )

        async with ClientSession(timeout=ClientTimeout(total=self.readiness_timeout_s)) as session:
            try:
                async with asyncio.TaskGroup() as group:
                    for endpoint, expected_models in probes.items():
                        group.create_task(probe_endpoint(session, endpoint, expected_models))
            except ExceptionGroup as exc_group:
                for sub_exc in exc_group.exceptions:
                    if isinstance(sub_exc, RoutingRequestError):
                        raise sub_exc from None
                raise exc_group.exceptions[0] from None

    def check_request(self, headers: Iterable[tuple[str, str]], path: str) -> RoutingScenario:
        """The Scenario a routed request names, checked before its body is read.

        ``headers`` are the received headers with every repeat, so a header
        sent twice is refused instead of one copy winning.
        """
        if path != "/v1/chat/completions":
            raise RoutingRequestError("routing supports only /v1/chat/completions", code="unsupported_route")
        values: dict[str, list[str]] = {}
        for name, value in headers:
            values.setdefault(name.lower(), []).append(value)
        for name, items in values.items():
            if len(items) > 1 and (name in SINGLE_VALUE_HEADERS or name.startswith("x-reef-")):
                raise RoutingRequestError(f"request repeats the {name} header", code="duplicate_header")
            if name in RESERVED_HEADERS or name.startswith(RESERVED_HEADER_PREFIX):
                raise RoutingRequestError(f"{name} is not accepted from clients", code="reserved_header")
        if values.get("x-reef-artifact-id", [""])[0].strip():
            raise RoutingRequestError("routed external targets do not accept x-reef-artifact-id", code="release_pin")
        name = decode_header_value(values.get(SCENARIO_HEADER, [""])[0])
        if not name:
            raise RoutingRequestError("routing requires x-reef-scenario", code="missing_scenario")
        scenario = self.snapshot.scenarios.get(name)
        if scenario is None:
            raise RoutingRequestError("routing Scenario is not configured", code="unknown_scenario", status=403)
        return scenario

    def explicit_decision(self, scenario: RoutingScenario, payload: Mapping[str, object]) -> RoutingDecision | None:
        """The decision for a request naming one of ``scenario``'s targets, made without the router.

        Returns None for a request of the automatic model, which the router selects.

        Raises:
            ValueError: ``scenario`` is not equal to this snapshot's Scenario of the same name.
            RoutingRequestError: The request names no model, or a target it cannot use.
        """
        if self.snapshot.scenarios.get(scenario.name) != scenario:
            raise ValueError("Scenario is not part of the routing snapshot")
        selector = payload.get("model")
        if not isinstance(selector, str) or not selector:
            raise RoutingRequestError("request body must name a model", code="missing_model")
        if selector == self.snapshot.automatic_model:
            return None
        if reserved_model_name(selector):
            raise RoutingRequestError("private router entrypoints cannot be requested", code="unknown_target")
        target = self.snapshot.targets.get(selector)
        if target is None:
            raise RoutingRequestError("routing selector is missing or unknown", code="unknown_target")
        if selector not in scenario.target_ids:
            raise RoutingRequestError(
                "routing target is not available to the Scenario", code="target_not_allowed", status=403
            )
        if not target.enabled:
            raise RoutingRequestError("routing target is disabled", code="target_unavailable", status=503)
        return RoutingDecision(target, self.snapshot.version, scenario.name, selector, "explicit_pin")

    def handler_for(self, decision: RoutingDecision) -> HttpInferenceHandler:
        """Return the handler captured for this snapshot, never rebinding a shared one."""
        if (
            decision.snapshot_version != self.snapshot.version
            or self.snapshot.targets.get(decision.target.target_id) != decision.target
        ):
            raise RoutingRequestError(
                "routing decision belongs to another snapshot", code="snapshot_mismatch", status=409
            )
        handler = self.handlers.get(decision.target.target_id)
        if handler is None:
            raise RoutingRequestError("routing target is unavailable", code="target_unavailable", status=503)
        return handler
