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
from reef.storage.data.items import ItemConflictError, ItemDigestConflictError, ItemNotFoundError
from reef.storage.data.sets import SetInUseError, SetNotFoundError, SetRevisionConflictError
from reef.storage.data.task_collections import CollectionNotFoundError
from reef.storage.data.tasks import TaskFilesNotFoundError
from reef.storage.scenario.evaluations import EvaluationStartConflictError, EvaluationStateConflictError
from reef.storage.scenario.records import RecordConflictError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.polling import WAIT_SECONDS
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, served, upload_live


@pytest.mark.integration
@pytest.mark.parametrize(
    ("error", "status", "code", "retryable"),
    [
        # Missing-resource and conflict markers precede service-unavailable even when
        # the concrete exception retains ArtifactError as its first base class.
        (ArtifactNotFoundError("no such artifact"), 404, "artifact_not_found", False),
        (ArtifactConflictError("artifact moved under you"), 409, "artifact_conflict", False),
        (ArtifactSourceError("source unreachable"), 503, "artifact_source_unavailable", True),
        (ScenarioNotFoundError("no such scenario"), 404, "scenario_not_found", False),
        (ItemNotFoundError("no such item"), 404, "item_not_found", False),
        (SetNotFoundError("no such set"), 404, "set_not_found", False),
        (SetInUseError("set is in use"), 409, "set_in_use", False),
        (SetRevisionConflictError("stale revision"), 412, "precondition_failed", False),
        (ItemDigestConflictError("other content"), 412, "precondition_failed", False),
        (CollectionNotFoundError("no such collection"), 404, "collection_not_found", False),
        (TaskFilesNotFoundError("no task files"), 404, "task_files_not_found", False),
        (ItemConflictError("item id already used"), 409, "item_conflict", False),
        (DataStoreUnavailableError("no data store"), 503, "data_store_unavailable", False),
        (ScenarioDeletedError("scenario already deleted"), 409, "scenario_deleted", False),
        (ScenarioLimitReachedError("too many scenarios"), 409, "scenario_limit_reached", False),
        (
            ScenarioCapacityFullError("loaded scenario capacity full", retry_after_seconds=17),
            503,
            "scenario_capacity_full",
            True,
        ),
        (SnapshotNotRestorableError("snapshot has no durable bytes"), 400, "snapshot_not_restorable", False),
        (CommitPendingError("a training result waits for its commit"), 409, "commit_pending", True),
        (
            TrainingStartRefusedError("the trainer cannot start from this snapshot"),
            400,
            "training_start_refused",
            False,
        ),
        (RecordConflictError("record id already used"), 409, "record_conflict", False),
        (EvaluationStartConflictError("evaluation id already used"), 409, "evaluation_start_conflict", False),
        (EvaluationStateConflictError("evaluation already ended"), 409, "evaluation_state_conflict", False),
        (InferenceRetryTimeoutError("inference deadline exceeded"), 503, "inference_retry_timeout", True),
        (
            InferenceUnavailableError("this deployment serves no inference requests"),
            503,
            "inference_unavailable",
            False,
        ),
        (ReefError("generic reef failure"), 400, "invalid_request", False),
        (ValueError("bad field"), 400, "invalid_request", False),
        (MessageError("model must be a string", key="model"), 400, "invalid_request", False),
        (RequestStatusError("slow down", code="busy", status=429), 429, "busy", True),
        (RequestStatusError("refused", code="refused", status=400), 400, "refused", False),
        (UpstreamStatusError("not JSON", status=502, is_unusable_answer=True), 502, "upstream_error", False),
        (NotImplementedError("unsupported"), 501, "not_implemented", False),
    ],
)
def test_domain_errors_reach_clients_with_their_status_code_and_retry_policy(error, status, code, retryable):
    async def refuse(request):
        raise error

    async def check():
        app = web.Application(middlewares=[translate_errors])
        app.router.add_get("/service", refuse)
        app[MODEL_ROUTES] = {app.router.add_get("/model", refuse)}
        async with TestClient(TestServer(app)) as client:
            service = await client.get("/service")
            model = await client.get("/model")
            assert service.status == model.status == status
            answer = web.Response(status=status, body=await service.read(), headers=service.headers)
            body = error_body(answer)["error"]
            assert (body["code"], body["retryable"], body["message"]) == (code, retryable, str(error))
            if isinstance(error, MessageError):
                assert body["details"] == {"key": "model"}
            if isinstance(error, ScenarioCapacityFullError):
                assert service.headers["Retry-After"] == "17"
            if isinstance(error, ReefError):
                assert (error.code, error.retryable) == (code, retryable)
            assert model.content_type == "text/plain"
            assert await model.text() == (f"{code}: {error}" if isinstance(error, RequestStatusError) else str(error))

    asyncio.run(check())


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


@pytest.mark.property
def test_error_classes_and_wire_bodies_require_the_same_machine_readable_fields() -> None:
    for code, retryable in [("Bad Code", False), ("Refused", False), ("", True), ("refused", "yes"), ("refused", 1)]:
        with pytest.raises(ValueError):
            type("BadError", (ReefError,), {"code": code, "retryable": retryable})
        with pytest.raises(ValueError):
            error_response(400, code, "refused", retryable=retryable)
    for status in (399, 600, True, 400.0):
        with pytest.raises(ValueError):
            error_response(status, "refused", "refused", retryable=False)


@pytest.mark.property
def test_request_errors_accept_a_body_limit_exactly_for_status_413() -> None:
    allowed = {400, 401, 403, 409, 412, 413, 429, 502, 503, 504}
    for status in range(400, 600):
        for limit in (None, 0, 1, 1024):
            valid_limit = (limit is not None and limit > 0) if status == 413 else limit is None
            if status not in allowed or not valid_limit:
                with pytest.raises(ValueError):
                    RequestStatusError("refused", code="refused", status=status, max_body_bytes=limit)
                continue
            error = RequestStatusError("refused", code="refused", status=status, max_body_bytes=limit)
            answer = translate_error(error)
            assert answer.status == status
            body = error_body(answer)["error"]
            assert body["details"] == ({"max_body_bytes": limit} if status == 413 else {})
            assert body["retryable"] == (status in (429, 502, 503, 504))
    for code in ("", "Not A Code"):
        with pytest.raises(ValueError):
            RequestStatusError("refused", code=code, status=400)


@pytest.mark.property
def test_every_upstream_error_maps_to_the_same_status_on_model_and_service_routes() -> None:
    relayed = {400, 401, 402, 403, 404, 408, 409, 422, 429}

    async def refuse(request):
        status = int(request.match_info["status"])
        raise UpstreamStatusError(f"upstream said {status}", status=status)

    async def check():
        app = web.Application(middlewares=[translate_errors])
        app.router.add_get("/service/{status}", refuse)
        app[MODEL_ROUTES] = {app.router.add_get("/model/{status}", refuse)}
        requests = set()
        async with TestClient(TestServer(app)) as client:
            for status in range(400, 600):
                service = await client.get(f"/service/{status}")
                model = await client.get(f"/model/{status}")
                fallback = 400 if status < 500 else 502
                assert service.status == model.status == (status if status in relayed else fallback), status
                assert model.content_type == "text/plain" and await model.text() == f"upstream said {status}"
                envelope = error_body(
                    web.Response(status=service.status, body=await service.read(), headers=service.headers)
                )
                assert envelope["request_id"] not in requests
                requests.add(envelope["request_id"])
                assert envelope["error"] == {
                    "code": "upstream_error",
                    "message": f"upstream said {status}",
                    "retryable": status in (408, 429) or status >= 500,
                    "details": {"upstream_status": status},
                }

    asyncio.run(check())


# Fixes: 12487c007
@pytest.mark.property
@given(
    st.sampled_from([401, 402, 403, 429]),
    st.none() | st.sampled_from(tuple(UpstreamLimit)),
    st.none() | st.floats(0, 86400),
)
@example(403, UpstreamLimit.PAYMENT, 2.2)
@example(429, UpstreamLimit.RATE, 0)
@example(403, UpstreamLimit.ACCESS, None)
@example(402, None, 0.1)
def test_both_error_translators_keep_the_provider_limit_and_never_shorten_the_wait(status, limit, delay):
    codes = {
        UpstreamLimit.PAYMENT: "payment_required",
        UpstreamLimit.RATE: "rate_limit",
        UpstreamLimit.ACCESS: "access_denied",
    }
    error = UpstreamStatusError("denied", status=status, limit=limit, retry_after_seconds=delay)
    service, model = translate_error(error), translate_model_error(error)
    for answer in (service, model):
        assert answer.status == status
        if delay is None:
            assert "Retry-After" not in answer.headers
        else:
            wait = int(answer.headers["Retry-After"])
            assert wait - 1 < delay <= wait
    envelope = error_body(service)
    if limit is None:
        assert model.content_type == "text/plain" and model.text == "denied"
        assert envelope["error"]["code"] == "upstream_error"
        return
    assert model.content_type == "application/json"
    body = json.loads(model.text)
    assert body == {"error": {"message": "denied", "code": codes[limit]}}
    assert refusal_limit(status, body) is refusal_limit(status, envelope) is limit
    assert envelope["error"]["code"] == codes[limit]
    assert envelope["error"]["retryable"] == (limit is UpstreamLimit.RATE)


@pytest.mark.integration
@pytest.mark.parametrize(
    "error",
    [RuntimeError("boom"), KeyError("missing"), TypeError("wrong type"), InternalError("engine down")],
)
def test_unmapped_errors_stay_untranslated(error: Exception) -> None:
    assert translate_error(error) is None
    assert translate_model_error(error) is None

    async def fail(request):
        raise error

    async def check():
        app = web.Application(middlewares=[translate_errors])
        app.router.add_get("/service", fail)
        app[MODEL_ROUTES] = {app.router.add_get("/model", fail)}
        async with TestClient(TestServer(app)) as client:
            for path in ("/service", "/model"):
                response = await client.get(path)
                assert response.status == 500
                assert str(error) not in await response.text()

    asyncio.run(check())


@pytest.mark.integration
def test_middleware_keeps_json_and_model_errors_distinct_during_concurrent_recovery(
    caplog: pytest.LogCaptureFixture,
) -> None:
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
            responses = await asyncio.gather(
                *(client.get(path) for path in ("/conflict", "/refused", "/raised", "/conflict", "/nowhere"))
            )
            ids = {request_id}
            for response, expected in zip(responses, (409, 400, 405, 409, 404), strict=True):
                assert response.status == expected
                assert response.headers["Cache-Control"] == "no-store"
                identifier = response.headers["X-Request-ID"]
                assert identifier == (await response.json())["request_id"]
                assert identifier not in ids
                ids.add(identifier)
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.integration
def test_repeated_refusals_log_one_distinct_request_id_and_escape_control_characters(
    caplog: pytest.LogCaptureFixture,
) -> None:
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
            ids = set()
            for path, headers in (("/own", credential), ("/raised", credential), ("/own", {})) * 2:
                caplog.clear()
                with caplog.at_level(logging.WARNING, logger="reef.core.http.errors"):
                    answered = await client.get(path, headers=headers)
                assert answered.status == (401 if not headers else 404 if path == "/raised" else 409)
                assert answered.headers["X-Request-ID"] not in ids
                ids.add(answered.headers["X-Request-ID"])
                assert (await answered.json())["request_id"] == answered.headers["X-Request-ID"]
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


@pytest.mark.integration
def test_a_missing_storage_dependency_stays_non_retryable_through_http_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    from reef.artifact.sources import S3Reader
    from reef.core.http.errors import translate_error

    real_import = builtins.__import__

    def block_boto3(name: str, *args, **kwargs):
        if name == "boto3":
            raise ImportError("no boto3")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_boto3)
    from reef.artifact.sources import ArtifactSourceError

    with pytest.raises(ArtifactSourceError) as raised:
        S3Reader().open("s3://bucket/prefix")
    response = translate_error(raised.value)
    assert response is not None and response.status == 503
    expected = error_body(response)
    assert expected["error"]["retryable"] is False

    async def run() -> None:
        app = web.Application(middlewares=[translate_errors])

        async def read(request: web.Request) -> web.Response:
            S3Reader().open("s3://bucket/" + request.match_info["key"])
            raise AssertionError("missing package was ignored")

        app.router.add_get("/{key}", read)
        async with TestClient(TestServer(app)) as client:
            seen = {expected["request_id"]}
            for key in ("a", "b", "a"):
                answer = await client.get("/" + key)
                assert answer.status == 503
                body = await answer.json()
                assert body["error"] == expected["error"]
                assert body["request_id"] == answer.headers["X-Request-ID"]
                assert body["request_id"] not in seen
                seen.add(body["request_id"])

    asyncio.run(run())


def concrete_path(template: str) -> str:
    """``template`` with each variable filled: ``1`` for a number, the first value of a list of choices, else
    ``missing``. A variable's pattern can hold braces, such as ``{step:\\d{1,9}}``."""

    def value(match: re.Match[str]) -> str:
        pattern = match.group(2) or ""
        if pattern == r"\d{1,9}":
            return "1"
        if pattern and pattern not in (".+", r"[\s\S]+"):
            return pattern.split("|")[0]
        return "missing"

    return re.sub(r"\{(\w+)(?::((?:[^{}]|\{[^{}]*\})*))?\}", value, template)


@pytest.mark.property
def test_concrete_path_fills_a_variable_whose_pattern_holds_braces() -> None:
    assert concrete_path(r"/reef/harness/artifacts/{step:\d{1,9}}/page") == "/reef/harness/artifacts/1/page"
    assert concrete_path("/reef/data/{item_id:.+}/archive") == "/reef/data/missing/archive"
    assert concrete_path("/reef/{transfer:uploads|downloads}") == "/reef/uploads"
    for route in ROUTES.values():
        path = concrete_path(route.path)
        assert re.fullmatch(route.path_pattern(), path), (route, path)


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


@pytest.mark.property
def test_only_unavailable_queue_errors_are_retryable() -> None:
    for status in range(400, 600):
        code = {409: "lease_lost", 503: "unavailable"}.get(status, "refused")
        message = f"assignment {status} is no longer current"
        answer = problem(status, code, message)
        assert answer.status == status
        assert error_body(answer)["error"] == {
            "code": code,
            "message": message,
            "retryable": status == 503,
            "details": {},
        }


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


@pytest.mark.integration
def test_model_and_service_requests_keep_their_wire_contract_across_a_serving_state_change(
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
            stable = coordination.served_models.changed_sequence
            monkeypatch.setattr(coordination.served_models, "changed_sequence", lambda: next(sequences))
            await assert_envelope(
                await client.get("/reef/scenarios/math/inference/target?model=active", headers=credential),
                503,
                "unavailable",
                "The serving state changed during target resolution.",
                retryable=True,
            )

            monkeypatch.setattr(coordination.served_models, "changed_sequence", stable)
            await assert_envelope(
                await client.get("/reef/scenarios/math/inference/target?model=active", headers=credential),
                404,
                "not_found",
                "The requested model has no serving route.",
                retryable=False,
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


@pytest.mark.integration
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
def test_each_failure_aborts_both_response_formats_and_leaves_the_next_request_usable(
    caplog: pytest.LogCaptureFixture, failure: Exception, expect_text_on_model_route: bool
) -> None:
    """Once ``mark_response_started`` ran, ``translate_errors`` aborts instead of writing a second response."""

    async def run(is_model_route: bool) -> None:
        app = service_application("secret")

        async def failing_stream(request: web.Request) -> web.StreamResponse:
            if "recover" in request.query:
                return web.Response(text="recovered")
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
                    async with asyncio.timeout(WAIT_SECONDS):
                        try:
                            while data := await reader.read(65536):
                                raw.extend(data)
                        except ConnectionResetError:
                            pass
                finally:
                    writer.close()
                    await writer.wait_closed()
            assert re.findall(rb"HTTP/1\.[01] \d{3}", raw) == [b"HTTP/1.1 200"], bytes(raw)
            assert raw.count(b"data: first\n\n") == 1
            assert b"secret client payload" not in raw and b"upstream detail" not in raw
            assert not raw.endswith(b"0\r\n\r\n")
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

            async with (
                asyncio.timeout(WAIT_SECONDS),
                client.get("/stream", headers={"Authorization": "Bearer secret"}) as answer,
            ):
                assert answer.status == 200
                with pytest.raises(aiohttp.ClientError):
                    await answer.read()

            healthy = await client.get("/stream?recover", headers={"Authorization": "Bearer secret"})
            assert healthy.status == 200 and await healthy.text() == "recovered"

    for model in (False, True):
        asyncio.run(run(model))


# Fixes: c09af02c5
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.booleans(),
    st.integers(-1, 12),
    st.sampled_from([web.HTTPBadRequest, web.HTTPTooManyRequests, web.HTTPBadGateway]),
)
@example(False, -1, web.HTTPTooManyRequests)
@example(False, 0, web.HTTPTooManyRequests)
@example(True, 0, web.HTTPBadRequest)
@example(True, 3, web.HTTPBadGateway)
def test_only_failures_before_prepare_can_replace_the_response_even_before_any_frame(model_route, written, failure):
    async def run():
        # -1 fails before prepare, 0 fails after headers and before the first body byte.
        app = service_application("test")

        async def stream(request):
            if written >= 0:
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
                async with asyncio.timeout(WAIT_SECONDS):
                    try:
                        while chunk := await reader.read(1024):
                            raw.extend(chunk)
                    except ConnectionResetError:
                        assert written >= 0
            finally:
                writer.close()
                await writer.wait_closed()
            expected = 200 if written >= 0 else failure.status_code
            assert re.findall(rb"HTTP/1\.[01] (\d{3})", raw) == [str(expected).encode()]
            if written >= 0:
                headers, separator, frames = raw.partition(b"\r\n\r\n")
                assert separator and b"transfer-encoding: chunked" in headers.lower()
                assert b"content-length:" not in headers.lower()
                assert b"interrupted" not in raw
                assert not frames.endswith(b"0\r\n\r\n")
                assert re.findall(rb"frame-(\d+)\n", frames) == [str(i).encode() for i in range(written)]
            else:
                assert b"interrupted" in raw

    asyncio.run(run())
