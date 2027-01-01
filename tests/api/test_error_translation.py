"""The error-to-status table and the JSON error body are the service's whole error contract.

Every route raises domain errors and lets ``translate_errors`` answer, so the
table in ``reef/core/http/errors.py`` decides what a client sees. Three properties
carry the contract and none is visible from a single route test: the table's
most-specific-first ordering (a subclass must not inherit its base's status),
the one JSON error body with the error's own code, and the upstream relay,
which passes a provider's own 4xx through so an agent can repair the next
attempt but refuses to blame the caller for a 5xx. Model routes keep the
bodies that model clients read.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, served, upload_live

from reef.artifact.artifact import (
    ArtifactConflictError,
    ArtifactNotFoundError,
    ArtifactSourceError,
    SnapshotNotRestorableError,
)
from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.scenarios import register_recipe_source_routes
from reef.control.data_access import DataStoreUnavailableError
from reef.core.errors import (
    CommitPendingError,
    InferenceUnavailableError,
    InternalError,
    RequestStatusError,
    ScenarioCapacityFullError,
    ScenarioDeletedError,
    ScenarioLimitReachedError,
    ScenarioNotFoundError,
    ServiceUnavailableError,
    TrainingStartRefusedError,
    UpstreamLimit,
    UpstreamStatusError,
)
from reef.core.http.errors import (
    MODEL_ROUTES,
    error_response,
    translate_error,
    translate_errors,
    translate_model_error,
)
from reef.core.http.public import ROUTES
from reef.core.http.web import service_application
from reef.data.routes import problem
from reef.evaluation.service.artifact_endpoint import refusal_limit
from reef.inference.api.routed_inference import InferenceRetryTimeoutError
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.http import HttpInferenceHandler
from reef.protocol.base import ERROR_CODE_PATTERN, MessageError, ReefError
from reef.storage.data.items import ItemConflictError, ItemNotFoundError
from reef.storage.data.sets import SetInUseError, SetNotFoundError, SetRevisionConflictError
from reef.storage.data.task_collections import CollectionNotFoundError
from reef.storage.data.tasks import TaskFilesNotFoundError
from reef.storage.scenario.evaluations import EvaluationStartConflictError, EvaluationStateConflictError
from reef.storage.scenario.records import RecordConflictError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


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
        (SetInUseError("set is in use"), 409),
        (SetRevisionConflictError("stale revision"), 412),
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
        (ReefError("generic reef failure"), 400),
        (ValueError("bad field"), 400),
    ],
)
def test_domain_errors_translate_to_their_status(error: Exception, status: int) -> None:
    translated = translate_error(error)

    assert translated is not None, type(error).__name__
    assert translated.status == status
    body = error_body(translated)
    # The message travels: agents read these bodies to repair the next attempt.
    assert body["error"]["message"] == str(error)
    if isinstance(error, ReefError):
        assert (body["error"]["code"], body["error"]["retryable"]) == (error.code, error.retryable)
    else:
        assert (body["error"]["code"], body["error"]["retryable"]) == ("invalid_request", False)


def error_body(answer: web.Response) -> dict:
    """The JSON error body of ``answer``, checked against the envelope that every service route answers."""
    assert answer.content_type == "application/json"
    body = json.loads(answer.text)
    assert set(body) == {"error", "request_id"}
    assert set(body["error"]) == {"code", "message", "retryable", "details"}
    assert ERROR_CODE_PATTERN.fullmatch(body["error"]["code"])
    assert isinstance(body["error"]["message"], str)
    assert isinstance(body["error"]["retryable"], bool)
    assert isinstance(body["error"]["details"], dict)
    assert isinstance(body["request_id"], str) and len(body["request_id"]) == 32
    assert answer.headers["X-Request-ID"] == body["request_id"]
    # A cache may keep a 404 that names no lifetime, and the thing can exist a moment later.
    assert answer.headers["Cache-Control"] == "no-store"
    return body


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (ScenarioNotFoundError("no such scenario"), "scenario_not_found", False),
        (ArtifactNotFoundError("no such artifact"), "artifact_not_found", False),
        (ArtifactSourceError("source unreachable"), "artifact_source_unavailable", True),
        (CommitPendingError("a training result waits for its commit"), "commit_pending", True),
        (InferenceUnavailableError("no inference"), "inference_unavailable", False),
        (SetInUseError("set is in use"), "set_in_use", False),
        (SetRevisionConflictError("stale revision"), "precondition_failed", False),
        (RequestStatusError("slow down", code="busy", status=429), "busy", True),
        (RequestStatusError("refused", code="refused", status=400), "refused", False),
        (UpstreamStatusError("refused", status=400), "upstream_error", False),
        (UpstreamStatusError("down", status=503), "upstream_error", True),
        (UpstreamStatusError("not JSON", status=502, is_unusable_answer=True), "upstream_error", False),
        (UpstreamStatusError("cap", status=403, limit=UpstreamLimit.PAYMENT), "payment_required", False),
        (UpstreamStatusError("wait", status=429, limit=UpstreamLimit.RATE), "rate_limit", True),
    ],
)
def test_an_error_answers_its_own_code_and_retryable(error: ReefError, code: str, retryable: bool) -> None:
    translated = translate_error(error)

    assert translated is not None
    body = error_body(translated)
    assert (body["error"]["code"], body["error"]["retryable"]) == (code, retryable)


@pytest.mark.unit
def test_the_details_carry_the_fields_of_the_failure() -> None:
    too_large = RequestStatusError("too large", code="too_large", status=413, max_body_bytes=1024)
    message = MessageError("model must be a string", key="model")
    upstream = UpstreamStatusError("down", status=503)

    assert [error_body(translate_error(error))["error"]["details"] for error in (too_large, message, upstream)] == [
        {"max_body_bytes": 1024},
        {"key": "model"},
        {"upstream_status": 503},
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "code", "retryable"), [(399, "refused", False), (600, "refused", False), (400, "Refused", False)]
)
def test_an_error_answer_refuses_an_undefined_body(status: int, code: str, retryable: bool) -> None:
    with pytest.raises(ValueError):
        error_response(status, code, "refused", retryable=retryable)


@pytest.mark.unit
def test_an_error_class_with_an_invalid_code_is_refused() -> None:
    with pytest.raises(ValueError):
        type("BadCodeError", (ReefError,), {"code": "Bad Code"})
    with pytest.raises(ValueError):
        type("BadRetryError", (ReefError,), {"retryable": "yes"})


@pytest.mark.unit
def test_scenario_capacity_keeps_its_retry_after_wait() -> None:
    translated = translate_error(ScenarioCapacityFullError("loaded scenario capacity full", retry_after_seconds=17))

    assert translated is not None and translated.status == 503
    assert translated.headers["Retry-After"] == "17"
    assert error_body(translated)["error"]["retryable"] is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "code", "max_body_bytes"),
    [
        (500, "refused", None),
        (400, "", None),
        (400, "Not A Code", None),
        (413, "too_large", None),
        (413, "too_large", 0),
        (400, "refused", 1),
    ],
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
        # 413 is absent from the relay table and falls back to 400, as it always has.
        (413, 400),
        (451, 400),
        # The upstream's own fault, not the caller's request.
        (500, 502),
        (503, 502),
    ],
)
def test_upstream_statuses_relay_or_become_a_bad_gateway(upstream_status: int, status: int) -> None:
    error = UpstreamStatusError(f"upstream said {upstream_status}", status=upstream_status)

    for translated in (translate_error(error), translate_model_error(error)):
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

    for translated in (translate_error(error), translate_model_error(error)):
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

    translated = translate_model_error(error)

    assert translated is not None
    assert translated.status == upstream_status
    assert translated.content_type == "application/json"
    body = json.loads(translated.text)
    # A model route keeps the provider's body.
    assert body == {"error": {"message": "refused", "code": code}}
    # The producer's body is the one the evaluation endpoint's reader understands.
    assert refusal_limit(upstream_status, body) is limit
    # The JSON error body of the other routes carries the same code.
    service_answer = translate_error(error)
    assert service_answer is not None and service_answer.status == upstream_status
    assert refusal_limit(upstream_status, error_body(service_answer)) is limit


@pytest.mark.unit
@pytest.mark.parametrize("upstream_status", [402, 403, 429])
def test_a_refusal_without_a_limit_keeps_its_plain_message(upstream_status: int) -> None:
    error = UpstreamStatusError("refused", status=upstream_status)

    translated = translate_model_error(error)

    assert translated is not None
    assert translated.status == upstream_status
    assert translated.content_type == "text/plain"
    assert translated.text == "refused"


# Fixes: 12487c007
@pytest.mark.unit
@given(st.sampled_from([401, 402, 403, 429]), st.sampled_from(tuple(UpstreamLimit)), st.floats(0, 86400))
@example(403, UpstreamLimit.PAYMENT, 2.2)
@example(429, UpstreamLimit.RATE, 0)
def test_both_error_translators_keep_the_provider_limit_and_never_shorten_the_wait(status, limit, delay):
    error = UpstreamStatusError("denied", status=status, limit=limit, retry_after_seconds=delay)
    for translated in (translate_error(error), translate_model_error(error)):
        assert translated.status == status
        wait = int(translated.headers["Retry-After"])
        assert wait - 1 < delay <= wait
        body = json.loads(translated.text)
        assert body["error"]["code"] == limit.value
        assert refusal_limit(status, body) is limit


@pytest.mark.unit
def test_a_refusal_carries_both_its_limit_and_its_retry_after_wait() -> None:
    error = UpstreamStatusError("slow down", status=429, retry_after_seconds=2.2, limit=UpstreamLimit.RATE)

    for translated in (translate_error(error), translate_model_error(error)):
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
    assert translate_model_error(error) is None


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

        async def raised(request: web.Request) -> web.Response:
            raise web.HTTPMethodNotAllowed("GET", ["POST"], text="send a POST")

        async def already_json(request: web.Request) -> web.Response:
            raise web.HTTPServiceUnavailable(text='{"error": {"type": "starting"}}', content_type="application/json")

        async def model(request: web.Request) -> web.Response:
            raise RequestStatusError("no such target", code="unknown_target", status=400)

        app.router.add_get("/conflict", conflict)
        app.router.add_get("/raised", raised)
        app.router.add_get("/json", already_json)
        app[MODEL_ROUTES] = {app.router.add_get("/v1/model", model), app.router.add_get("/v1/raised", raised)}
        app.router.add_get("/unmapped", unmapped)
        app.router.add_get("/refused", refused)
        app.router.add_get("/internal", internal)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            answered = await client.get("/conflict")
            assert answered.status == 409
            body = await answered.json()
            assert body["error"]["code"] == "record_conflict"
            assert body["error"]["message"] == "record id already used"

            # An HTTP error that a route raises as text gets the same body, by its status, and keeps its headers.
            answered = await client.get("/raised")
            assert answered.status == 405 and answered.headers["Allow"] == "POST"
            assert (await answered.json())["error"] == {
                "code": "method_not_allowed",
                "message": "send a POST",
                "retryable": False,
                "details": {},
            }
            # A path that no route matches, too.
            answered = await client.get("/nowhere")
            assert answered.status == 404 and (await answered.json())["error"]["code"] == "not_found"
            # A body that is JSON already is left as it is.
            answered = await client.get("/json")
            assert answered.status == 503 and await answered.json() == {"error": {"type": "starting"}}

            # A model route keeps the bodies that model clients read.
            answered = await client.get("/v1/model")
            assert answered.status == 400 and await answered.text() == "unknown_target: no such target"
            answered = await client.get("/v1/raised")
            assert answered.status == 405 and await answered.text() == "send a POST"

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
            request_id = crashed.headers["X-Request-ID"]
            assert (await crashed.json())["request_id"] == request_id
            assert any(request_id in record.getMessage() and record.exc_info for record in caplog.records)
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.unit
def test_every_refusal_logs_its_request_id(caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        app = service_application("secret")

        async def own_body(request: web.Request) -> web.Response:
            return error_response(409, "conflict", "taken", retryable=False)

        async def raised(request: web.Request) -> web.Response:
            raise web.HTTPNotFound(text="no such page")

        app.router.add_get("/own", own_body)
        app.router.add_get("/raised", raised)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            credential = {"Authorization": "Bearer secret"}
            for path, headers in (("/own", credential), ("/raised", credential), ("/own", {})):
                caplog.clear()
                with caplog.at_level(logging.WARNING, logger="reef.core.http.errors"):
                    answered = await client.get(path, headers=headers)
                assert answered.status >= 400
                messages = [record.getMessage() for record in caplog.records if record.name == "reef.core.http.errors"]
                assert messages == [
                    f"GET {path!r} answered HTTP {answered.status} (request {answered.headers['X-Request-ID']})"
                ]
            # Percent-encoded newlines are escaped so one refusal stays on one log line.
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="reef.core.http.errors"):
                answered = await client.get("/own%0aforged", headers=credential)
            assert answered.status == 404
            messages = [record.getMessage() for record in caplog.records if record.name == "reef.core.http.errors"]
            assert len(messages) == 1 and "\n" not in messages[0] and "\\nforged" in messages[0]
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.unit
def test_missing_boto3_is_not_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from reef.artifact.sources import S3Reader
    from reef.core.http.errors import translate_error

    real_import = builtins.__import__

    def block_boto3(name: str, *args, **kwargs):
        if name == "boto3":
            raise ImportError("no boto3")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_boto3)
    with pytest.raises(Exception) as raised:
        S3Reader().open("s3://bucket/prefix")
    response = translate_error(raised.value)
    assert response is not None and response.status == 503
    assert json.loads(response.text or "")["error"]["retryable"] is False


def concrete_path(template: str) -> str:
    """``template`` with each variable filled: ``1`` for a number, the first value of a list of choices, else
    ``missing``. A variable's pattern can hold braces, such as ``{step:\\d{1,9}}``."""

    def value(match: re.Match[str]) -> str:
        pattern = match.group(2) or ""
        if pattern == r"\d{1,9}":
            return "1"
        if pattern and pattern != ".+":
            return pattern.split("|")[0]
        return "missing"

    return re.sub(r"\{(\w+)(?::((?:[^{}]|\{[^{}]*\})*))?\}", value, template)


@pytest.mark.unit
def test_concrete_path_fills_a_variable_whose_pattern_holds_braces() -> None:
    assert concrete_path(r"/reef/harness/artifacts/{step:\d{1,9}}/page") == "/reef/harness/artifacts/1/page"
    assert concrete_path("/reef/data/{item_id:.+}/archive") == "/reef/data/missing/archive"
    assert concrete_path("/reef/{transfer:uploads|downloads}") == "/reef/uploads"


@pytest.mark.integration
def test_every_error_of_a_control_or_data_route_is_the_json_error_body(tmp_path) -> None:
    """Each public route, without a credential and with a refused body, answers its errors in the one JSON body.

    The model routes are left out: they answer as a model provider does.
    """
    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    checked: list[str] = []

    async def check(client: TestClient) -> None:
        credential = {"Authorization": f"Bearer {TOKEN}"}
        created = await client.post("/reef/scenarios", headers=credential, json={"name": "math"})
        assert created.status == 201, await created.text()
        for operation, route in ROUTES.items():
            if operation.startswith("inference.post_") or operation in (
                "service.get_health",
                "inference.get_readiness",
            ):
                continue
            for scenario in ("missing", "math"):
                path = concrete_path(route.path).replace("/scenarios/missing", f"/scenarios/{scenario}", 1)
                assert "{" not in path and "}" not in path, (operation, path)
                for headers in ({}, credential):
                    body = {} if route.method in ("GET", "DELETE") else {"json": {"unknown_field": 1}}
                    response = await client.request(route.method, path, headers=headers, **body)
                    if response.status < 400:
                        continue
                    text = await response.text()
                    assert response.content_type == "application/json", (operation, path, response.status, text)
                    answer = web.Response(
                        status=response.status,
                        text=text,
                        content_type="application/json",
                        headers={name: response.headers[name] for name in ("X-Request-ID", "Cache-Control")},
                    )
                    error_body(answer)
                    checked.append(operation)

    served(dispatcher, check)
    # Each route refuses at least the request without a credential.
    assert set(checked) >= {
        operation
        for operation in ROUTES
        if not operation.startswith("inference.post_")
        and operation not in ("service.get_health", "inference.get_readiness")
    }


@pytest.mark.unit
def test_a_queue_route_refusal_is_the_json_error_body() -> None:
    answer = problem(409, "lease_lost", "the assignment is no longer current")

    body = error_body(answer)
    assert body["error"] == {
        "code": "lease_lost",
        "message": "the assignment is no longer current",
        "retryable": False,
        "details": {},
    }
    assert error_body(problem(503, "unavailable", "queue storage is unavailable"))["error"]["retryable"] is True


@pytest.mark.integration
def test_control_route_domain_errors_return_json_envelopes(tmp_path) -> None:
    """One control route per converted status returns the JSON error envelope with its code."""
    dispatcher = dispatcher_for(tmp_path, live=upload_live())

    async def assert_envelope(response, status: int, code: str) -> None:
        assert response.status == status
        answer = web.Response(
            status=response.status,
            text=await response.text(),
            content_type=response.content_type,
            headers={name: response.headers[name] for name in ("X-Request-ID", "Cache-Control")},
        )
        error = error_body(answer)["error"]
        assert (error["code"], error["retryable"]) == (code, False)

    async def check(client: TestClient) -> None:
        credential = {"Authorization": f"Bearer {TOKEN}"}
        created = await client.post("/reef/scenarios", headers=credential, json={"name": "math"})
        assert created.status == 201, await created.text()
        await assert_envelope(
            await client.post("/reef/scenarios/math/artifacts", headers=credential, json={"uri": "file:///x"}),
            400,
            "invalid_request",
        )
        await assert_envelope(
            await client.get("/reef/scenarios/math/evaluations/missing", headers=credential),
            404,
            "not_found",
        )
        await assert_envelope(
            await client.post("/reef/scenarios", headers=credential, json={"name": "math", "model": "provider/large"}),
            409,
            "conflict",
        )
        await assert_envelope(
            await client.get(f"/reef/recipe-sources/{'a' * 64}", headers=credential),
            501,
            "not_implemented",
        )
        # Without auth middleware setting SERVICE_CREDENTIAL, holds_service_token returns False and raises 403.
        no_service_app = web.Application(middlewares=[translate_errors])
        register_recipe_source_routes(no_service_app, request_handling=RequestHandling(dispatcher))
        async with TestClient(TestServer(no_service_app)) as no_service_client:
            await assert_envelope(
                await no_service_client.get(f"/reef/recipe-sources/{'a' * 64}"),
                403,
                "forbidden",
            )

    served(dispatcher, check)


@pytest.mark.unit
def test_inference_domain_errors_match_non_model_and_model_contracts(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Non-model inference routes return JSON envelopes; model routes keep plain-text bodies."""
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    app = build_inference_app(
        coordination,
        storage,
        FixedEngineClients(HttpInferenceHandler("http://engine.invalid")),
        tokens=TOKEN,
    )
    credential = {"Authorization": f"Bearer {TOKEN}"}

    async def assert_envelope(response, status: int, code: str, message: str, *, retryable: bool) -> None:
        assert response.status == status
        answer = web.Response(
            status=response.status,
            text=await response.text(),
            content_type=response.content_type,
            headers={name: response.headers[name] for name in ("X-Request-ID", "Cache-Control")},
        )
        error = error_body(answer)["error"]
        assert (error["code"], error["message"], error["retryable"]) == (code, message, retryable)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            await assert_envelope(
                await client.get("/reef/scenarios/math/inference/target?model=", headers=credential),
                400,
                "invalid_request",
                "model must contain 1 to 256 characters.",
                retryable=False,
            )
            await assert_envelope(
                await client.get("/reef/scenarios/math/inference/target?model=missing", headers=credential),
                404,
                "not_found",
                "The requested model has no serving route.",
                retryable=False,
            )

            sequences = itertools.count(1)
            monkeypatch.setattr(coordination.served_models, "changed_sequence", lambda: next(sequences))
            await assert_envelope(
                await client.get("/reef/scenarios/math/inference/target?model=active", headers=credential),
                503,
                "unavailable",
                "The serving state changed during target resolution.",
                retryable=True,
            )

            unknown = await client.post("/reef/scenarios/math/artifacts/a/v1/unknown", headers=credential, json={})
            assert unknown.status == 404
            assert unknown.content_type == "text/plain"
            assert await unknown.text() == "/v1/unknown is not an inference route"
            assert "X-Request-ID" not in unknown.headers

            bad_json = await client.post(
                "/v1/chat/completions",
                headers={**credential, "x-reef-scenario": "math", "Content-Type": "application/json"},
                data=b"{bad",
            )
            assert bad_json.status == 400
            assert bad_json.content_type == "text/plain"
            assert await bad_json.text() == "request body must be valid JSON"
            assert "X-Request-ID" not in bad_json.headers

            # The answer repeats the client's scenario name; the log does not.
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="reef.core.http.errors"):
                unserved = await client.post(
                    "/v1/chat/completions",
                    headers={**credential, "x-reef-scenario": "client-text"},
                    json={"messages": []},
                )
            messages = [record.getMessage() for record in caplog.records if record.name == "reef.core.http.errors"]
            assert (unserved.status, messages) == (
                404,
                ["POST '/v1/chat/completions' failed with MissingResourceError (HTTP 404)"],
            )
            assert "client-text" in await unserved.text()

    try:
        asyncio.run(run())
    finally:
        storage.close()
        coordination.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("failure", "expect_text_on_model_route"),
    [
        (ValueError("secret client payload"), False),
        (ReefError("secret client payload"), False),
        (ServiceUnavailableError("secret client payload"), False),
        (UpstreamStatusError("upstream detail", status=502), True),
        (web.HTTPBadRequest(text="secret client payload", reason="secret client payload"), False),
    ],
)
@pytest.mark.parametrize("is_model_route", [False, True], ids=["service-route", "model-route"])
def test_translate_errors_aborts_started_stream_without_second_response(
    caplog: pytest.LogCaptureFixture, failure: Exception, expect_text_on_model_route: bool, is_model_route: bool
) -> None:
    """Once ``mark_response_started`` ran, ``translate_errors`` aborts instead of writing a second response."""

    async def run() -> None:
        app = service_application("secret")

        async def failing_stream(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b"data: first\n\n")
            raise failure

        route = app.router.add_get("/stream", failing_stream)
        if is_model_route:
            app[MODEL_ROUTES] = {route}
        async with TestClient(TestServer(app)) as client:
            assert client.port is not None
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                reader, writer = await asyncio.open_connection("127.0.0.1", client.port)
                raw = bytearray()
                try:
                    writer.write(b"GET /stream HTTP/1.1\r\nHost: reef\r\nAuthorization: Bearer secret\r\n\r\n")
                    await writer.drain()
                    async with asyncio.timeout(5):
                        try:
                            while data := await reader.read(65536):
                                raw.extend(data)
                        except ConnectionResetError:
                            pass
                finally:
                    writer.close()
                    await writer.wait_closed()
            assert re.findall(rb"HTTP/1\.[01] \d{3}", raw) == [b"HTTP/1.1 200"], bytes(raw)
            assert b"data: first\n\n" in raw
            messages = [record.getMessage() for record in caplog.records if record.name == "reef.core.http.errors"]
            expected_kind = (
                f"HTTP {failure.status}" if isinstance(failure, web.HTTPException) else type(failure).__name__
            )
            assert len(messages) == 1
            assert expected_kind in messages[0] and "after response headers were sent" in messages[0]
            formatter = logging.Formatter("%(name)s:%(levelname)s:%(message)s")
            formatted_logs = [formatter.format(record) for record in caplog.records]
            server_logs = [entry for entry in formatted_logs if entry.startswith("aiohttp.server:ERROR:")]
            assert server_logs
            payload = failure.text if isinstance(failure, web.HTTPException) else str(failure)
            assert payload is not None
            if is_model_route and not expect_text_on_model_route:
                # Check formatted records including aiohttp.server tracebacks so chained causes cannot leak.
                assert all(payload not in entry for entry in formatted_logs), formatted_logs
            elif expect_text_on_model_route:
                assert payload in messages[0]
                assert any(payload in entry for entry in server_logs)

            async with asyncio.timeout(5), client.get("/stream", headers={"Authorization": "Bearer secret"}) as answer:
                assert answer.status == 200
                with pytest.raises(aiohttp.ClientError):
                    await answer.read()

    asyncio.run(run())


# Fixes: c09af02c5
@pytest.mark.unit
@settings(max_examples=12, deadline=None)
@given(
    st.booleans(),
    st.integers(0, 6),
    st.sampled_from([web.HTTPBadRequest, web.HTTPTooManyRequests, web.HTTPBadGateway]),
)
@example(False, 0, web.HTTPTooManyRequests)
@example(True, 3, web.HTTPBadGateway)
def test_only_an_unstarted_stream_can_be_replaced_by_an_http_error(model_route, written, failure):
    async def run():
        app = service_application("test")

        async def stream(request):
            if written:
                response = web.StreamResponse()
                await response.prepare(request)
                for index in range(written):
                    await response.write(f"frame-{index}\n".encode())
            raise failure(text="interrupted")

        route = app.router.add_get("/stream", stream)
        if model_route:
            app[MODEL_ROUTES] = {route}
        async with TestClient(TestServer(app)) as client:
            reader, writer = await asyncio.open_connection("127.0.0.1", client.port)
            raw = bytearray()
            try:
                writer.write(
                    b"GET /stream HTTP/1.1\r\nHost: reef\r\nAuthorization: Bearer test\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                async with asyncio.timeout(5):
                    try:
                        while chunk := await reader.read(1024):
                            raw.extend(chunk)
                    except ConnectionResetError:
                        assert written
            finally:
                writer.close()
                await writer.wait_closed()
            expected = 200 if written else failure.status_code
            assert re.findall(rb"HTTP/1\.[01] (\d{3})", raw) == [str(expected).encode()]
            if written:
                assert b"interrupted" not in raw
                assert not raw.endswith(b"0\r\n\r\n")
                assert re.findall(rb"frame-(\d+)\n", raw) == [str(i).encode() for i in range(written)]
            else:
                assert b"interrupted" in raw

    asyncio.run(run())
