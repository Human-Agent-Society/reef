"""Inference wire identities, errors, request admission, and stream/artifact value types.

``reef.inference.contracts`` defines ``InferenceHandler`` and ``InferenceRuntime`` on top of these values.
``reef.inference.engine_contracts`` defines engine-layer contracts on top of them.
"""

from __future__ import annotations

import base64
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from reef.artifact.artifact import Artifact
from reef.core.errors import InferenceUnavailableError, InternalError
from reef.protocol.base import JsonValue, ReefError

# -- Identities and errors ----------------------------------------------------

#: The provider wire dialects that Reef forwards and binds to, in canonical order.
PROVIDER_APIS: tuple[str, ...] = ("openai", "responses", "anthropic")


def normalize_provider_apis(
    api: str | None = None,
    apis: Sequence[str] | None = None,
    *,
    label: str = "api",
) -> tuple[str, ...]:
    """Validate and order one runtime's supported provider API dialects.

    When both ``api`` and ``apis`` are None, returns ``("openai",)``. When ``apis`` is None, returns ``(api,)``.
    When ``apis`` is given, it must be a non-empty sequence of dialect names from :data:`PROVIDER_APIS` (not a
    bare string or bytes); duplicates are removed while preserving first-seen order. When both ``api`` and
    ``apis`` are given, ``api`` must appear in ``apis`` and is placed first.
    """
    if api is not None and (not isinstance(api, str) or api not in PROVIDER_APIS):
        raise ValueError(f"{label} must be one of {PROVIDER_APIS}, got {api!r}")
    if apis is None:
        return ("openai",) if api is None else (api,)
    if isinstance(apis, (str, bytes)) or not isinstance(apis, Sequence):
        raise ValueError(f"{label}s must be a sequence of dialects from {PROVIDER_APIS}")
    ordered: list[str] = []
    for entry in apis:
        if not isinstance(entry, str) or entry not in PROVIDER_APIS:
            raise ValueError(f"{label}s entries must be in {PROVIDER_APIS}, got {entry!r}")
        if entry not in ordered:
            ordered.append(entry)
    if not ordered:
        raise ValueError(f"{label}s must list at least one dialect from {PROVIDER_APIS}")
    if api is None:
        return tuple(ordered)
    if api not in ordered:
        raise ValueError(f"primary {label} {api!r} must appear in {label}s {tuple(ordered)!r}")
    return (api, *(entry for entry in ordered if entry != api))


def converted_apis(native_apis: tuple[str, ...]) -> tuple[str, ...]:
    """The dialects in which a client can call a backend that serves ``native_apis`` (``InferenceHandler.native_apis``),
    in preference order: the native ones, then every other dialect of :data:`PROVIDER_APIS` when Chat Completions is
    native, because Reef converts those calls to it."""
    if "openai" not in native_apis:
        return native_apis
    return (*native_apis, *(api for api in PROVIDER_APIS if api not in native_apis))


class RuntimeEndpoint:
    """The part of an inference runtime needed to call its model.

    A harness binds to this endpoint without importing the service's handlers and HTTP connection pool.
    """

    def __init__(self, *, base_url: str, inference_timeout_s: float = 300.0) -> None:
        if not base_url:
            raise ValueError("base_url must be non-empty")
        if not inference_timeout_s > 0:
            raise ValueError("inference_timeout_s must be positive")
        self.endpoint_url = base_url.rstrip("/")
        self.inference_timeout_s = inference_timeout_s

    @property
    def base_url(self) -> str:
        """The endpoint URL that the constructor got, without a trailing slash. A runtime whose engines move
        overrides it."""
        return self.endpoint_url

    @property
    def model_path(self) -> str:
        """The served model name, or empty when requests must select a model."""
        return ""

    @property
    def api(self) -> str:
        """The primary API dialect in which Reef calls the model itself: ``openai`` (Chat Completions),
        ``responses`` or ``anthropic``. The default is ``openai``: an engine serves Chat Completions."""
        return "openai"

    @property
    def apis(self) -> tuple[str, ...]:
        """The API dialects that this runtime serves, in preference order, starting with ``api``.

        Values: a non-empty tuple of distinct dialect names from :data:`PROVIDER_APIS` whose first entry equals
        ``api``. The default is ``(self.api,)``. A runtime behind a multi-protocol endpoint overrides ``apis`` to
        list every dialect it accepts, so each harness adapter selects the first dialect it supports.
        """
        return (self.api,)

    @property
    def client_apis(self) -> tuple[str, ...]:
        """The API dialects in which a client can call this runtime through Reef, in preference order.

        Values: a non-empty tuple of distinct names from :data:`PROVIDER_APIS`. The default is ``apis``. A runtime
        whose handlers all declare ``native_apis`` (``InferenceHandler``) gives ``converted_apis`` of them: Reef's
        model endpoints convert a call for them. A caller of ``base_url`` itself reads ``apis``.
        """
        return self.apis

    @property
    def provider_key(self) -> str | None:
        """The key with which the runtime calls a provider; the default is None, for a runtime that calls no
        provider."""
        return None


def new_runtime_load_id_incarnation() -> str:
    """Return a fresh namespace for Reef's serving-version sequence."""
    return uuid.uuid4().hex


@dataclass(frozen=True)
class RuntimeLoadId:
    """Globally unique identity for one serving-runtime weight load."""

    incarnation: str
    sequence: int

    def __post_init__(self) -> None:
        if not self.incarnation or ":" in self.incarnation:
            raise ValueError("runtime-load incarnation must be non-empty and contain no ':'")
        if not isinstance(self.sequence, int) or isinstance(self.sequence, bool) or self.sequence < 0:
            raise ValueError("runtime-load sequence must be a non-negative integer")

    def __str__(self) -> str:
        return f"{self.incarnation}:{self.sequence}"

    @classmethod
    def parse(cls, value: str) -> RuntimeLoadId:
        if not isinstance(value, str):
            raise TypeError("runtime load id must be a string")
        incarnation, separator, sequence = value.rpartition(":")
        if not separator or not sequence.isascii() or not sequence.isdecimal():
            raise ValueError("runtime load id must use '<incarnation>:<sequence>'")
        return cls(incarnation, int(sequence))


class RuntimeContractError(ReefError):
    """A runtime or backend violated its contract with Reef.

    Raised for malformed runtime results and missing capabilities that a
    correctly configured deployment would never produce — distinct from user
    input errors, which surface as more specific ``ReefError`` subclasses.
    """


class RuntimeLoadMismatchError(RuntimeContractError):
    """The binding selected for a request does not hold.

    The engine refused the selected model name before it generated (HTTP 421). The inference replica holds such
    a request and tries it again, within a bound, while the client has received no response.
    """


class InferenceOwnerLostError(RuntimeContractError, InternalError, RuntimeError):
    """The receiver has accepted a later serving owner and refuses this owner's control operations.

    A remote component's control client raises it for HTTP 412. The serving worker then gives up its ownership
    and reports a lost work lease, so the selection stays for the later owner.
    """


class EngineAnswerError(ReefError, ValueError):
    """The engine's answer is not usable: it lacks the sample or another field that the handler reads from it.

    Values: the message names the field that the answer lacks or that has the wrong form.
    Purpose: a ``NativeGenerateClient.parse`` or ``anthropic_response`` raises it for data that the engine supplied;
    the handler turns it into an ``UpstreamStatusError`` of 502. A ``ValueError`` from other code is a defect in
    that code, not an answer of the engine, and keeps its own meaning.
    """


class RequestRefusedError(ReefError, ValueError):
    """The handler refuses the body of a call before it asks the engine; the same body would be refused again.

    Values: the message says which part of the body, as the client can read it.
    Purpose: a token-native handler raises it while it prepares a call. An evaluation then lays the failure on the
    agent that made the body, and every other ``ValueError`` of a handler on the service.
    """


class HandlerFaultError(ReefError, ValueError):
    """The deployment cannot prepare a call, whatever its body says.

    Values: the message names the setting or the part of the model that is wrong.
    Purpose: a token-native handler raises it for a missing setting, such as the tool-call parser, and for a tokenizer
    or chat template that gives no token IDs. No agent can avoid it, so an evaluation lays it on the service.
    """


#: The prefix of every name that ``full_weight_name`` makes; a name without it is an ordinary model name.
FULL_WEIGHT_NAME_PREFIX = "reef-weights-"


def full_weight_name(model_path: str, runtime_load_id: str) -> str:
    """The route model name of one full-weight load: the model at ``model_path`` under ``runtime_load_id``.

    The name is ``FULL_WEIGHT_NAME_PREFIX``, the unpadded base64url form of ``model_path``, a ``.`` and
    ``runtime_load_id``, so ``parse_full_weight_name`` returns both values. Raise ``ValueError`` for an empty
    ``model_path`` or a ``runtime_load_id`` that ``RuntimeLoadId.parse`` refuses.
    """
    if not model_path:
        raise ValueError("a full-weight route needs a model path")
    RuntimeLoadId.parse(runtime_load_id)
    encoded = base64.urlsafe_b64encode(model_path.encode()).decode().rstrip("=")
    return f"{FULL_WEIGHT_NAME_PREFIX}{encoded}.{runtime_load_id}"


def parse_full_weight_name(name: str) -> tuple[str, str] | None:
    """The ``(model_path, runtime_load_id)`` of a name that ``full_weight_name`` made.

    None for a name without ``FULL_WEIGHT_NAME_PREFIX``, which is an ordinary model name. Raise ``ValueError`` for
    any other name that ``full_weight_name`` does not make.
    """
    if not name.startswith(FULL_WEIGHT_NAME_PREFIX):
        return None
    encoded, separator, version = name[len(FULL_WEIGHT_NAME_PREFIX) :].partition(".")
    if not separator or not encoded:
        raise ValueError("invalid full-weight route name")
    model_path = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True).decode()
    if full_weight_name(model_path, version) != name:
        raise ValueError("invalid full-weight route name")
    return model_path, version


# -- Request admission --------------------------------------------------------


class InferenceAdmissionHandle:
    """A handle for one admitted inference, released after model execution."""

    def __init__(self, controller: InferenceAdmissionController) -> None:
        self._controller = controller
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._controller.release()


class InferenceAdmissionController:
    """Thread-safe inference admission: it counts the admitted requests, and once closed it admits none.

    Values: ``open`` is True until ``close``, and never True again; ``active``
    is the non-negative count of admitted requests not yet released.
    ``status`` reports both. The runtime's ``acquire_inference`` makes the
    handles, and the runtime closes admission when it shuts down.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._open = True
        self._active = 0

    async def acquire(self) -> InferenceAdmissionHandle:
        """Count one active request; ``InferenceUnavailableError`` once admission is closed."""
        with self._lock:
            if not self._open:
                raise InferenceUnavailableError("the inference runtime is shutting down")
            self._active += 1
            return InferenceAdmissionHandle(self)

    def close(self) -> None:
        """Admit no new request from now on; admitted requests continue."""
        with self._lock:
            self._open = False

    @property
    def status(self) -> Mapping[str, Any]:
        with self._lock:
            return {"open": self._open, "active": self._active}

    def release(self) -> None:
        """Count one admitted request as finished."""
        with self._lock:
            if self._active <= 0:
                raise RuntimeError("inference admission handle released without an active request")
            self._active -= 1


# -- Request handling ---------------------------------------------------------


class InferenceStream:
    """One open provider response whose bytes can be forwarded incrementally.

    ``chunks`` must end only after capture finalization and transport validation. When
    ``record_response_pending`` is true, a successful stream supplies ``record_response`` before that end.
    Reef records ``record_response`` in place of the forwarded bytes, and records those bytes when it is None.
    A terminal frame alone is not successful completion. ``close`` releases transport resources.
    ``capture`` is empty, or holds the ``training`` block of a stream that is recorded as its bytes
    (``reef.inference.training_capture``) once its terminal event was read.
    """

    def __init__(
        self,
        *,
        status: int,
        headers: Mapping[str, str],
        chunks: AsyncIterator[bytes],
        close: Callable[[], Awaitable[None]] | None = None,
        record_response: Mapping[str, Any] | None = None,
        record_response_pending: bool = False,
    ) -> None:
        self.status = status
        self.headers = dict(headers)
        self.chunks = chunks
        self._close = close
        self._closed = False
        self.record_response = None if record_response is None else dict(record_response)
        # Some custom handlers can only construct their exact, provider-neutral
        # recording response after the upstream stream reaches its terminal
        # event. The inference replica exhausts the stream and checks that this
        # capture arrived before accepting the record as complete.
        self.record_response_pending = record_response_pending
        self.capture: Mapping[str, Any] = {}

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._close is not None:
            await self._close()


@dataclass(frozen=True)
class InferenceArtifact:
    """The selected component identity and request-time requirements for inference.

    ``artifact_id`` is a nonempty component ID. ``local_path`` is None or a
    Path supplied by local evaluation. ``served_model`` is None or the
    nonempty model name of the route that ``served_models`` selected for the
    request; a handler sends it to an engine receiver that keeps each request
    on the weights that the name selects. ``serving_config`` maps string field
    names to JSON values: the override that ``InferenceHandler.request_payload``
    received for the same call (RFC #1097), so that a handler can apply a
    scenario's field to the answer too. During evaluation this is the snapshot
    admitted for the candidate. Without an override it is empty. This value
    contains no storage locator. Serving and evaluation construct it; handlers
    read its fields without I/O.
    """

    artifact_id: str
    local_path: Path | None = None
    served_model: str | None = None
    serving_config: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("inference requires a nonempty artifact_id")
        if self.local_path is not None and not isinstance(self.local_path, Path):
            raise TypeError("inference local_path must be a Path or None")
        if self.served_model is not None and (not isinstance(self.served_model, str) or not self.served_model):
            raise ValueError("served_model must be a nonempty string or None")
        if not isinstance(self.serving_config, Mapping) or not all(
            isinstance(key, str) for key in self.serving_config
        ):
            raise TypeError("serving_config must map field names to JSON values")

    @classmethod
    def from_artifact(cls, artifact: Artifact) -> InferenceArtifact:
        """Copy the artifact's identity and its available path."""
        return cls(artifact.artifact_id, artifact.local_path)


#: The state of the engine behind a route (RFC #1269): ``warm`` answers now, ``starting`` runs but does not answer
#: yet, ``idle`` runs no engine, and a request starts one.
EngineState = Literal["warm", "starting", "idle"]


#: The session key of the model call that runs in this context, or None. All calls of one conversation have the same
#: key, and calls of other conversations have other keys. A handler can send the calls of one key to the same engine
#: replica, so that each turn reuses the prefix cache of the turns before it. An evaluation's ``ArtifactEndpoint`` sets
#: it to its rollout. The inference service sets it from the ``x-reef-session-key`` header of a request.
REQUEST_SESSION_KEY: ContextVar[str | None] = ContextVar("REQUEST_SESSION_KEY", default=None)
