"""The error-to-status table is the service's whole error contract.

Every route raises domain errors and lets ``translate_errors`` answer, so the
table in ``reef/core/http/errors.py`` decides what a client sees. Two properties
carry the contract and neither is visible from a single route test: the table's
most-specific-first ordering (a subclass must not inherit its base's status),
and the upstream relay, which passes a provider's own 4xx through so an agent
can repair the next attempt but refuses to blame the caller for a 5xx.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.artifact.artifact import ArtifactConflictError, ArtifactNotFoundError, ArtifactSourceError
from reef.artifact.snapshot_chain import SnapshotNotRestorableError
from reef.control.operations.data import DataStoreUnavailableError
from reef.core.errors import (
    CommitPendingError,
    InferenceUnavailableError,
    InternalError,
    RequestStatusError,
    ScenarioCapacityFullError,
    ScenarioDeletedError,
    ScenarioLimitReachedError,
    ScenarioNotFoundError,
    TrainingStartRefusedError,
    UpstreamLimit,
    UpstreamStatusError,
)
from reef.core.http.errors import translate_error, translate_errors
from reef.evaluation.service.artifact_endpoint import refusal_limit
from reef.inference.api.routed_inference import InferenceRetryTimeoutError
from reef.protocol.base import ReefError
from reef.storage.data.items import ItemConflictError, ItemNotFoundError
from reef.storage.data.sets import SetNotFoundError
from reef.storage.data.task_collections import CollectionNotFoundError
from reef.storage.data.tasks import TaskConflictError, TaskFilesNotFoundError
from reef.storage.scenario.evaluations import EvaluationStartConflictError, EvaluationStateConflictError
from reef.storage.scenario.records import RecordConflictError


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "status"),
    [
        # Missing-resource and conflict markers precede service-unavailable even when
        # the concrete exception retains ArtifactError as its first base class.
        (ArtifactNotFoundError("no such artifact"), 404),
        (ArtifactConflictError("artifact moved under you"), 409),
        (ArtifactSourceError("source unreachable"), 503),
        (ScenarioNotFoundError("no such scenario"), 404),
        (ItemNotFoundError("no such item"), 404),
        (SetNotFoundError("no such set"), 404),
        (CollectionNotFoundError("no such collection"), 404),
        (TaskFilesNotFoundError("no task files"), 404),
        (ItemConflictError("item id already used"), 409),
        (DataStoreUnavailableError("no data store"), 503),
        (ScenarioDeletedError("scenario already deleted"), 409),
        (ScenarioLimitReachedError("too many scenarios"), 409),
        (ScenarioCapacityFullError("loaded scenario capacity full"), 503),
        (SnapshotNotRestorableError("snapshot has no durable bytes"), 400),
        (CommitPendingError("a training result waits for its commit"), 409),
        (TrainingStartRefusedError("the trainer cannot start from this snapshot"), 400),
        (RecordConflictError("record id already used"), 409),
        (EvaluationStartConflictError("evaluation id already used"), 409),
        (EvaluationStateConflictError("evaluation already ended"), 409),
        (InferenceRetryTimeoutError("inference deadline exceeded"), 503),
        (InferenceUnavailableError("this deployment serves no inference requests"), 503),
        (TaskConflictError("task is already published"), 400),
        (ReefError("generic reef failure"), 400),
        (ValueError("bad field"), 400),
    ],
)
def test_domain_errors_translate_to_their_status(error: Exception, status: int) -> None:
    translated = translate_error(error)

    assert translated is not None, type(error).__name__
    assert translated.status == status
    # The message travels: agents read these bodies to repair the next attempt.
    assert str(error) in translated.text


@pytest.mark.unit
def test_scenario_capacity_keeps_its_retry_after_wait() -> None:
    translated = translate_error(ScenarioCapacityFullError("loaded scenario capacity full", retry_after_seconds=17))

    assert translated is not None and translated.status == 503
    assert translated.headers["Retry-After"] == "17"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "code", "max_body_bytes"),
    [(500, "refused", None), (400, "", None), (413, "too_large", None), (413, "too_large", 0), (400, "refused", 1)],
)
def test_explicit_request_errors_reject_undefined_responses(
    status: int, code: str, max_body_bytes: int | None
) -> None:
    with pytest.raises(ValueError):
        RequestStatusError("refused", code=code, status=status, max_body_bytes=max_body_bytes)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("upstream_status", "status"),
    [
        (400, 400),
        (401, 401),
        (402, 402),
        (403, 403),
        (404, 404),
        (408, 408),
        (409, 409),
        (422, 422),
        (429, 429),
        # 413's aiohttp class needs a max_size argument, so it is deliberately
        # absent from the relay table and falls back to 400 rather than crash.
        (413, 400),
        (451, 400),
        # The upstream's own fault, not the caller's request.
        (500, 502),
        (503, 502),
    ],
)
def test_upstream_statuses_relay_or_become_a_bad_gateway(upstream_status: int, status: int) -> None:
    error = UpstreamStatusError(f"upstream said {upstream_status}", status=upstream_status)

    translated = translate_error(error)

    assert translated is not None
    assert translated.status == status
    assert str(error) in translated.text


@pytest.mark.unit
@pytest.mark.parametrize("upstream_status", [402, 429])
@pytest.mark.parametrize(("wait_seconds", "retry_after"), [(None, None), (0.0, "0"), (2.2, "3")])
def test_an_upstream_refusal_keeps_its_retry_after_wait(
    upstream_status: int, wait_seconds: float | None, retry_after: str | None
) -> None:
    error = UpstreamStatusError("slow down", status=upstream_status, retry_after_seconds=wait_seconds)

    translated = translate_error(error)

    assert translated is not None
    assert translated.status == upstream_status
    # Whole seconds, rounded up, so the caller never tries before the upstream's wait ends.
    assert translated.headers.get("Retry-After") == retry_after


@pytest.mark.unit
@pytest.mark.parametrize(
    ("upstream_status", "limit", "code"),
    [
        (402, UpstreamLimit.PAYMENT, "payment_required"),
        (402, UpstreamLimit.RATE, "rate_limit"),
        (429, UpstreamLimit.RATE, "rate_limit"),
        (429, UpstreamLimit.PAYMENT, "payment_required"),
        # A spending cap and a refused key share this status and differ only by the limit.
        (403, UpstreamLimit.PAYMENT, "payment_required"),
        (403, UpstreamLimit.ACCESS, "access_denied"),
        (401, UpstreamLimit.ACCESS, "access_denied"),
    ],
)
def test_a_refusal_that_names_a_limit_answers_with_its_code(
    upstream_status: int, limit: UpstreamLimit, code: str
) -> None:
    error = UpstreamStatusError("refused", status=upstream_status, limit=limit)

    translated = translate_error(error)

    assert translated is not None
    assert translated.status == upstream_status
    assert translated.content_type == "application/json"
    body = json.loads(translated.text)
    assert body == {"error": {"message": "refused", "code": code}}
    # The producer's body is the one the evaluation endpoint's reader understands.
    assert refusal_limit(upstream_status, body) is limit


@pytest.mark.unit
@pytest.mark.parametrize("upstream_status", [402, 403, 429])
def test_a_refusal_without_a_limit_keeps_its_plain_message(upstream_status: int) -> None:
    error = UpstreamStatusError("refused", status=upstream_status)

    translated = translate_error(error)

    assert translated is not None
    assert translated.status == upstream_status
    assert translated.content_type == "text/plain"
    assert translated.text == "refused"


@pytest.mark.unit
def test_a_refusal_carries_both_its_limit_and_its_retry_after_wait() -> None:
    error = UpstreamStatusError("slow down", status=429, retry_after_seconds=2.2, limit=UpstreamLimit.RATE)

    translated = translate_error(error)

    assert translated is not None
    assert translated.headers.get("Retry-After") == "3"
    assert json.loads(translated.text)["error"]["code"] == "rate_limit"


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [RuntimeError("boom"), KeyError("missing"), TypeError("wrong type"), InternalError("engine down")],
)
def test_unmapped_errors_stay_untranslated(error: Exception) -> None:
    assert translate_error(error) is None


@pytest.mark.unit
def test_middleware_answers_mapped_errors_and_lets_the_rest_become_a_500(caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        app = web.Application(middlewares=[translate_errors])

        async def conflict(request: web.Request) -> web.Response:
            raise RecordConflictError("record id already used")

        async def unmapped(request: web.Request) -> web.Response:
            raise RuntimeError("boom")

        async def refused(request: web.Request) -> web.Response:
            raise ReefError("the request is refused")

        async def internal(request: web.Request) -> web.Response:
            raise InternalError("the engine went down")

        app.router.add_get("/conflict", conflict)
        app.router.add_get("/unmapped", unmapped)
        app.router.add_get("/refused", refused)
        app.router.add_get("/internal", internal)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            answered = await client.get("/conflict")
            assert answered.status == 409
            assert "record id already used" in await answered.text()

            # An unmapped error is a bug, not a client-facing contract: it
            # stays a 500 and never leaks a translated status.
            crashed = await client.get("/unmapped")
            assert crashed.status == 500

            answered = await client.get("/refused")
            assert answered.status == 400
            assert "the request is refused" in await answered.text()

            # An internal error is not the caller's fault: no translated status, and no text of the error.
            caplog.clear()
            crashed = await client.get("/internal")
            assert crashed.status == 500
            assert "the engine went down" not in await crashed.text()
            assert not [record for record in caplog.records if record.name == "reef.core.http.errors"]
        finally:
            await client.close()

    asyncio.run(run())
