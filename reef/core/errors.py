"""Common error hierarchy for Reef.

All Reef-raised exceptions derive from :class:`ReefError` so callers can
catch any domain error with one exception type. Each class name ends in
``Error``. :class:`ConfigError` is the base of every configuration error.
:class:`InternalError` is the base of every failure that the caller's
request did not cause. ``inference_aborted`` reads how a response reports
an engine abort, for the service, the training pipeline and the training
components alike. ``UpstreamLimit`` names the provider limit that refused a
request, for the handler that reads the provider's reply and for the evaluation
that acts on it. ``CONTEXT_LENGTH_EXCEEDED`` starts the message of a refused
prompt that fills the model's context, for each chat that Reef answers itself,
and ``CONTEXT_LENGTH_EXCEEDED_CODE`` is the OpenAI error code of that refusal.
"""

import math
from collections.abc import Mapping
from enum import Enum

from reef.protocol.base import ReefError


class MissingResourceError(ReefError):
    """The requested resource does not exist; shared HTTP handling answers 404.

    Concrete domain errors retain their own identities and constructors. This marker lets callers recognize
    missing resources without importing each store or service that can report one.
    """


class ResourceConflictError(ReefError):
    """The requested change conflicts with existing state; shared HTTP handling answers 409.

    Concrete domain errors inherit this marker so transport code can recognize conflicts without importing
    the implementation that refused the change.
    """


class ServiceUnavailableError(ReefError):
    """The operation needs an unavailable service or storage capability; shared HTTP handling answers 503.

    Concrete domain errors inherit this marker. An error that also marks a missing resource or a conflict uses
    that more specific answer, while an InternalError remains an untranslated internal failure.
    """


#: Explicit request statuses that shared HTTP handling translates with a machine-readable code.
REQUEST_ERROR_STATUSES = frozenset({400, 403, 409, 413, 429, 502, 503, 504})


class RequestStatusError(ReefError):
    """A request refusal with an explicit status and machine-readable code.

    ``status`` is an int in ``REQUEST_ERROR_STATUSES`` and ``code`` is a non-empty string. ``max_body_bytes``
    is a positive int exactly when status is 413, and None otherwise. Shared HTTP handling returns the status
    with ``"<code>: <message>"``; the 413 also carries the producer's body limit. Domain subclasses can narrow
    these values while keeping transport code independent of their implementation.
    """

    def __init__(self, message: str, *, code: str, status: int, max_body_bytes: int | None = None) -> None:
        if not isinstance(code, str) or not code:
            raise ValueError("request error code must be a non-empty string")
        if type(status) is not int or status not in REQUEST_ERROR_STATUSES:
            raise ValueError(f"request error status must be one of {sorted(REQUEST_ERROR_STATUSES)}")
        if status == 413:
            if type(max_body_bytes) is not int or max_body_bytes <= 0:
                raise ValueError("a 413 request error requires a positive max_body_bytes")
        elif max_body_bytes is not None:
            raise ValueError("max_body_bytes is only set on a 413 request error")
        super().__init__(message)
        self.code = code
        self.status = status
        self.max_body_bytes = max_body_bytes


class InternalError(ReefError):
    """A failure inside Reef or its environment that the caller's request did not cause.

    It names a failure of a process, an engine, a sandbox, a store or a deployment step. Its one purpose is to
    separate such a failure from a refused request: the HTTP layer does not translate it, so a route answers 500,
    and a worker handles it as any other unexpected error.
    """


class ScenarioNotFoundError(MissingResourceError):
    """The scenario does not exist and the caller may not create it implicitly."""


class ScenarioDeletedError(ResourceConflictError):
    """The scenario ID belonged to a scenario that was deleted. A scenario ID is never used again after its delete,
    so a new scenario needs a new ID."""


class ScenarioLimitReachedError(ResourceConflictError):
    """The service holds its maximum number of registered scenarios. It refuses a new scenario."""


class ScenarioCapacityFullError(ServiceUnavailableError):
    """The service holds its maximum number of loaded scenarios, and too few of them are idle to unload."""

    def __init__(self, message: str, *, retry_after_seconds: int = 30) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class ConfigError(ReefError, ValueError):
    """A configuration cannot be loaded or is invalid.

    Each subclass names the configuration: a deployment, a ``runtime`` section or training component, a recipe, or
    a plugin setting. It is a ``ValueError``, so code that reads a config value can refuse it in one way.
    """


class DeployConfigError(ConfigError):
    """A ``reef serve`` deployment config cannot be loaded or is invalid."""


class InferenceUnavailableError(ServiceUnavailableError):
    """The deployment serves no inference requests, for example one with ``inference.backend: none``."""


class CommitPendingError(ResourceConflictError):
    """A training result waits for its scenario commit, so an activation or a new training start must wait too."""


class TrainingStartRefusedError(ReefError):
    """A trainer cannot start training from the artifact it was given; nothing changed."""


class UpstreamLimit(Enum):
    """The kind of limit that refused a request, as the provider's status, ``Retry-After`` and structured fields say.

    Values: ``RATE`` is a limit that ends with time, so the same request can pass later unchanged. ``PAYMENT`` is a
    payment the provider requires for this request, so the same request does not pass again on its own. ``ACCESS`` is
    a refusal of the credential (a 401, or a 403 that names no other limit and no flagged content), so no request
    passes until the credential or its permissions change. Each value is also the error ``code`` with which the
    evaluation endpoint and the service's error translation answer such a refusal.

    Purpose: ``reef.inference.http.upstream_limit`` makes it from a provider's reply. The evaluation endpoint sends a
    call that ``RATE`` refused again, and sends no call again that ``PAYMENT`` or ``ACCESS`` refused.
    ``reef.core.http.errors`` relays it to the caller of a service route as that error ``code``.
    """

    RATE = "rate_limit"
    PAYMENT = "payment_required"
    ACCESS = "access_denied"


class UpstreamStatusError(ReefError):
    """An upstream service failed an inference request: it answered with an error status, or with a 2xx status
    whose body is not a usable answer.

    Carries ``status`` so the service can hand the caller the upstream's own
    4xx and message rather than collapsing both into an opaque 500. That
    distinction is load-bearing: agents correct themselves from these bodies
    (shrinking ``max_tokens`` when the engine reports a context overflow, for
    instance), and an opaque 500 leaves them retrying the identical request
    until they give up.

    ``retry_after_seconds`` is the wait that the upstream asked for before the next try, from its ``Retry-After``
    header: a finite number of seconds of at least 0, or None when the upstream named no valid wait. ``limit`` is the
    limit that refused the request (``UpstreamLimit``), or None when the reply names none. The constructor raises
    ``ValueError`` for another ``retry_after_seconds`` and ``TypeError`` for another ``limit``.

    ``status`` is the status that the service hands its caller. ``is_unusable_answer`` tells which of the two
    failures this is. When it is False, the upstream answered with an error status and ``status`` is that status.
    When it is True, the upstream answered with a 2xx status whose body is not a usable answer: it is not one JSON
    object, or it is one without a usable sample or another field that the handler reads from it. ``status`` is
    502, and ``retry_after_seconds`` and ``limit`` are None. The upstream processed that request, so a caller
    that sends a refused request again does not send this one again. The constructor raises ``ValueError`` for
    another combination. ``HttpInferenceHandler.post_json`` makes both kinds, ``TokenNativeChatHandler`` makes
    the second kind for an answer without a usable sample, and the evaluation endpoint reads the flag.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int,
        retry_after_seconds: float | None = None,
        limit: UpstreamLimit | None = None,
        is_unusable_answer: bool = False,
    ) -> None:
        super().__init__(message)
        if retry_after_seconds is not None and not (math.isfinite(retry_after_seconds) and retry_after_seconds >= 0):
            raise ValueError("retry_after_seconds is a finite number of seconds of at least 0, or None")
        if limit is not None and not isinstance(limit, UpstreamLimit):
            raise TypeError("limit is an UpstreamLimit or None")
        if is_unusable_answer and (status != 502 or retry_after_seconds is not None or limit is not None):
            raise ValueError("an unusable answer has status 502, no retry_after_seconds and no limit")
        self.status = status
        self.retry_after_seconds = retry_after_seconds
        self.limit = limit
        self.is_unusable_answer = is_unusable_answer


class RuntimeConfigError(ConfigError):
    """A ``runtime`` section or a training component config is invalid or misses a required key."""


#: The OpenAI error ``code`` of a context overflow, which Slime's rollout engine chat sets on its own HTTP 400.
CONTEXT_LENGTH_EXCEEDED_CODE = "context_length_exceeded"
#: The wording of a context overflow, which agents and LiteLLM match to end or compact their history. A chat that Reef
#: answers itself (Tinker's sampler, Slime's rollout engines) starts the message of its HTTP 400 with it.
CONTEXT_LENGTH_EXCEEDED = f"{CONTEXT_LENGTH_EXCEEDED_CODE}: the prompt exceeds this model's maximum context length."


#: Delivery diagnostic retained by older records that stripped the abort finish reason.
#: Stored records keep this text and ``inference_aborted`` compares it exactly. Do not change it.
INFERENCE_ABORT_ERROR = "upstream engine aborted the generation"
#: The delivery errors of a stream that the client ended. Stored records keep these texts and
#: ``unfinished_reason`` compares them exactly. Do not change them.
CLIENT_DISCONNECT_ERROR = "the client disconnected"
STREAM_CANCELLED_ERROR = "the stream was cancelled"
ROUTED_DISCONNECT_ERROR = "client disconnected"
ROUTED_CANCELLED_ERROR = "request cancelled"
CLIENT_CUT_ERRORS = frozenset(
    {CLIENT_DISCONNECT_ERROR, STREAM_CANCELLED_ERROR, ROUTED_DISCONNECT_ERROR, ROUTED_CANCELLED_ERROR}
)


def inference_aborted(response: Mapping[str, object]) -> bool:
    """Whether a native, provider, or stored response reports an engine abort.

    Read finish reasons without requiring training tensors. Older stored
    Anthropic aborts kept only the stream-delivery error after stripping tensors.
    """
    delivery = response.get("stream_delivery")
    if isinstance(delivery, Mapping) and delivery.get("error") == INFERENCE_ABORT_ERROR:
        return True

    def aborted(value: object) -> bool:
        return value == "abort" or (isinstance(value, Mapping) and value.get("type") == "abort")

    meta = response.get("meta_info")
    if aborted(response.get("finish_reason")) or (isinstance(meta, Mapping) and aborted(meta.get("finish_reason"))):
        return True
    training = response.get("training")
    if isinstance(training, Mapping) and aborted(training.get("finish_reason")):
        return True
    choices = response.get("choices")
    return isinstance(choices, list) and any(
        isinstance(choice, Mapping)
        and (
            aborted(choice.get("finish_reason"))
            or (isinstance(choice.get("meta_info"), Mapping) and aborted(choice["meta_info"].get("finish_reason")))
        )
        for choice in choices
    )


def inference_incomplete(response: Mapping[str, object]) -> bool:
    """Whether a response explicitly reports an abort or incomplete stream delivery.

    Such a reply trains nothing (``unfinished_reason``). Older buffered records without
    delivery metadata retain their existing eligibility; a provider's own ``complete`` field is not a receipt.
    """
    delivery = response.get("stream_delivery")
    return (
        inference_aborted(response)
        or (isinstance(delivery, Mapping) and delivery.get("complete") is False)
        or (response.get("stream") is True and response.get("complete") is False)
    )


def unfinished_reason(response: Mapping[str, object]) -> str | None:
    """Why a recorded reply did not reach its end, as a finish reason; None for a reply that is not incomplete
    (``inference_incomplete``).

    It is ``abort`` for an engine abort, ``cancelled`` for a stream that the client ended, as when a user interrupts
    an agent, and ``error`` for any other stream that ended early.
    """
    if not inference_incomplete(response):
        return None
    if inference_aborted(response):
        return "abort"
    delivery = response.get("stream_delivery")
    error = delivery.get("error") if isinstance(delivery, Mapping) else response.get("error")
    return "cancelled" if error in CLIENT_CUT_ERRORS else "error"
