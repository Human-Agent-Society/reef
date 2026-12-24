"""Bearer authentication middleware tests (issue #145)."""

from __future__ import annotations

import asyncio
import hashlib
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.core.errors import RequestStatusError
from reef.core.http.auth import (
    ROUND_TOKEN_PREFIX,
    BearerTokenAuthorizer,
    Caller,
    ClientCredential,
    RequestAuthorizer,
    RoundCredential,
    add_signed_download,
    authorized_caller,
    client_credential,
    client_token_for,
    create_authentication_middleware,
    download_signature,
    evaluation_token_for,
    holds_service_token,
    page_key_for_digest,
    page_query,
    round_credential,
    round_token_for,
    signed_download_url,
)
from reef.core.http.errors import MODEL_ROUTES
from reef.core.http.public import ROUTES
from reef.core.http.routes import PublicRoute, RouteTarget
from reef.core.http.web import add_public_route, service_application


def _make_client(tokens, evaluation_tokens=None) -> TestClient:
    from reef.core.http.auth import create_authentication_middleware

    app = web.Application(middlewares=[create_authentication_middleware(tokens, evaluation_tokens=evaluation_tokens)])

    async def _ok(request: web.Request) -> web.Response:
        del request
        return web.Response(text="ok")

    async def _page_query(request: web.Request) -> web.Response:
        return web.Response(text=page_query(request, "mine"))

    async def _service_token(request: web.Request) -> web.Response:
        return web.Response(text=str(holds_service_token(request)))

    app.router.add_get("/protected", _ok)
    app.router.add_get("/page-query", _page_query)
    app.router.add_get("/healthz", _ok)
    # The two harness pages a browser opens by a link, and their neighbours that are no page.
    app.router.add_get("/reef/harness/requests/{record_id}/page", _ok)
    app.router.add_get(r"/reef/harness/artifacts/{step:\d{1,9}}/page", _ok)
    app.router.add_post("/reef/harness/requests/{record_id}/page", _ok)
    app.router.add_get("/reef/harness/artifacts", _ok)
    app.router.add_get(r"/reef/harness/artifacts/{step:\d{1,9}}/records", _ok)
    app.router.add_get("/reef/harness/requests/{record_id}/progress", _ok)
    # An evaluation route that answers whether the request holds the service token.
    app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/service-token", _service_token)
    app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", _ok)
    app.router.add_post("/reef/scenarios/{scenario}/components/{component}/evaluation/v1/{route:.+}", _ok)
    app.router.add_post("/reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route:.+}", _ok)
    app.router.add_post("/reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route:.+}", _ok)
    app.router.add_get("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", _ok)
    app.router.add_post("/reef/scenarios/{scenario}/models/{model}/v1/service-token", _service_token)
    app.router.add_post("/reef/scenarios/{scenario}/models/{model}/v1/{route:.+}", _ok)
    app.router.add_get("/reef/scenarios/{scenario}/models/{model}/v1/{route:.+}", _ok)

    async def _round(request: web.Request) -> web.Response:
        credential = round_credential(request)
        return web.Response(text="none" if credential is None else f"{credential.phase} {credential.round}")

    app.router.add_get("/reef/scenarios/{scenario}/rounds/v1/{route:.+}", _round)
    app.router.add_post("/reef/scenarios/{scenario}/rounds/v1/{route:.+}", _round)
    app.router.add_post("/v1/chat/completions", _ok)
    app.router.add_post("/reef/scenarios/{scenario}/update", _ok)
    return TestClient(TestServer(app))


def test_bearer_tokens_check_the_credential_and_leave_health_public() -> None:
    async def run() -> None:
        async with _make_client(["secret", "older-token"]) as client:
            for authorization, status in (
                ("Bearer secret", 200),
                ("bearer secret", 200),
                ("BEARER secret", 200),
                ("BeArEr secret", 200),
                ("BEARER older-token", 200),
                ("Bearer SECRET", 401),
                ("Bearer nope", 401),
                ("Basic secret", 401),
                ("BearerSecret secret", 401),
                ("Bearer", 401),
                ("Bearer ", 401),
                ("", 401),
                (None, 401),
            ):
                headers = {} if authorization is None else {"Authorization": authorization}
                response = await client.get("/protected", headers=headers)
                assert response.status == status, authorization
            assert (await client.get("/healthz")).status == 200

    asyncio.run(run())


def test_the_anthropic_dialect_presents_the_token_in_its_own_header() -> None:
    """An evaluation rollout or a method bound through the Anthropic dialect sends x-api-key, not Bearer."""

    async def run() -> None:
        client = _make_client("secret")
        async with client:
            resp = await client.get("/protected", headers={"x-api-key": "secret"})
            assert resp.status == 200
            resp = await client.get("/protected", headers={"x-api-key": "wrong"})
            assert resp.status == 401
            # The Bearer header is judged when both are present.
            resp = await client.get("/protected", headers={"Authorization": "Bearer wrong", "x-api-key": "secret"})
            assert resp.status == 401

    asyncio.run(run())


def test_an_evaluation_token_opens_the_evaluation_routes_alone() -> None:
    """The token a recipe's evaluation calls carry runs candidate code: it samples the served artifact through the
    evaluation routes, in either header, and every other route refuses it."""

    async def run() -> None:
        client = _make_client("secret", evaluation_tokens="rollout")
        async with client:
            for path in (
                "/reef/scenarios/agent/evaluation/v1/chat/completions",
                "/reef/scenarios/team%2Fagent/evaluation/v1/messages",
                "/reef/scenarios/agent/components/harness/evaluation/v1/responses",
                # An evaluation rollout of a candidate artifact, which the evaluation service runs.
                "/reef/scenarios/agent/artifacts/r1/evaluation/v1/chat/completions",
            ):
                resp = await client.post(path, headers={"Authorization": "Bearer rollout"})
                assert resp.status == 200, path
                resp = await client.post(path, headers={"x-api-key": "rollout"})
                assert resp.status == 200, path
                resp = await client.post(path, headers={"Authorization": "Bearer secret"})
                assert resp.status == 200, path
            for method, path in (
                ("GET", "/protected"),
                ("GET", "/reef/scenarios/agent/evaluation/v1/chat/completions"),
                ("POST", "/v1/chat/completions"),
                ("POST", "/reef/scenarios/agent/update"),
                # The recorded URL of a served artifact stays closed to the evaluation token.
                ("POST", "/reef/scenarios/agent/artifacts/r1/v1/chat/completions"),
            ):
                resp = await client.request(method, path, headers={"Authorization": "Bearer rollout"})
                assert resp.status == 401, (method, path)

    asyncio.run(run())


def test_the_token_is_never_read_from_a_query() -> None:
    """The token belongs in a header: a page link carries a page key instead, so ``?token=`` opens nothing, not
    even the two pages, and a header still decides a page request that carries one."""

    async def run() -> None:
        client = _make_client("secret")
        async with client:
            for path in (
                "/reef/harness/requests/3f1c2a9d0b7e/page",
                "/reef/harness/artifacts/3/page",
                "/protected",
                "/reef/harness/artifacts",
            ):
                resp = await client.get(path, params={"token": "secret"})
                assert resp.status == 401, path
            path = "/reef/harness/artifacts/3/page"
            resp = await client.get(path, params={"token": "nope"}, headers={"Authorization": "Bearer secret"})
            assert resp.status == 200

    asyncio.run(run())


def test_a_page_key_opens_the_two_pages_of_its_scenario_and_nothing_else() -> None:
    """The links a session's model reads carry the scenario's page key, never the token: the key opens that
    scenario's request and step pages, and 401s on another scenario and on every other route."""

    def page_key(token: str, scenario: str) -> str:
        return page_key_for_digest(hashlib.sha256(token.encode()).digest(), scenario)

    async def run() -> None:
        client = _make_client(["old", "secret"])
        key = page_key("secret", "mine")
        async with client:
            for path in ("/reef/harness/requests/3f1c2a9d0b7e/page", "/reef/harness/artifacts/3/page"):
                resp = await client.get(path, params={"scenario": "mine", "key": key})
                assert resp.status == 200, path
                resp = await client.get(path, params={"scenario": "mine", "key": page_key("old", "mine")})
                assert resp.status == 200, path
                # Another scenario, by the query or by the header the page would render instead.
                resp = await client.get(path, params={"scenario": "theirs", "key": key})
                assert resp.status == 401, path
                resp = await client.get(
                    path, params={"scenario": "mine", "key": key}, headers={"x-reef-scenario": "b"}
                )
                assert resp.status == 401, path
                for params in ({"key": key}, {"scenario": "mine", "key": page_key("nope", "mine")}):
                    resp = await client.get(path, params=params)
                    assert resp.status == 401, path
            for path in (
                "/protected",
                "/reef/harness/artifacts",
                "/reef/harness/artifacts/3/records",
                "/reef/harness/requests/3f1c2a9d0b7e/progress",
            ):
                resp = await client.get(path, params={"scenario": "mine", "key": key})
                assert resp.status == 401, path
            resp = await client.post(
                "/reef/harness/requests/3f1c2a9d0b7e/page", params={"scenario": "mine", "key": key}
            )
            assert resp.status == 401

    asyncio.run(run())


def test_a_page_key_matches_the_raw_path_for_encoded_braces() -> None:
    from aiohttp.test_utils import make_mocked_request
    from multidict import CIMultiDict

    from reef.core.http.auth import page_key_opens

    digest = hashlib.sha256(b"secret").digest()
    key = page_key_for_digest(digest, "mine")
    request = make_mocked_request("GET", f"/reef/harness/requests/req%7B1%7D/page?scenario=mine&key={key}")
    assert page_key_opens(request, (digest,)) is True
    # Repeated scenario headers must all name the key's scenario.
    mixed = CIMultiDict([("x-reef-scenario", "mine"), ("X-Reef-Scenario", "mine"), ("x-reef-scenario", "other")])
    forged = make_mocked_request("GET", f"/reef/harness/requests/r1/page?scenario=mine&key={key}", headers=mixed)
    assert page_key_opens(forged, (digest,)) is False
    same = CIMultiDict([("x-reef-scenario", "mine"), ("X-Reef-Scenario", "mine")])
    allowed = make_mocked_request("GET", f"/reef/harness/requests/r1/page?scenario=mine&key={key}", headers=same)
    assert page_key_opens(allowed, (digest,)) is True
    # An encoded slash stays inside one segment; a literal slash does not match a nested path.
    encoded_slash = make_mocked_request("GET", f"/reef/harness/requests/a%2Fb/page?scenario=mine&key={key}")
    assert page_key_opens(encoded_slash, (digest,)) is True
    slash = make_mocked_request("GET", f"/reef/harness/requests/a/b/page?scenario=mine&key={key}")
    assert page_key_opens(slash, (digest,)) is False


def test_a_page_query_carries_the_key_of_the_service_token_the_request_presented() -> None:
    """A route hands out page links whose query carries the page key of the token that opened it, by the Bearer
    header or x-api-key; an evaluation token, which opens no page, gets none, and with authentication off the query
    names the scenario alone."""
    expected = "scenario=mine&key=" + page_key_for_digest(hashlib.sha256(b"secret").digest(), "mine")

    async def run() -> None:
        client = _make_client(["secret"], evaluation_tokens=["eval"])
        async with client:
            for headers in ({"Authorization": "Bearer secret"}, {"x-api-key": "secret"}):
                resp = await client.get("/page-query", headers=headers)
                assert resp.status == 200 and await resp.text() == expected
            assert (await client.get("/page-query", headers={"Authorization": "Bearer eval"})).status == 401
        client = _make_client(None)
        async with client:
            assert await (await client.get("/page-query")).text() == "scenario=mine"

    asyncio.run(run())


def test_only_a_service_token_or_a_service_without_tokens_holds_the_service_credential() -> None:
    """A route that changes what the control process runs, such as the mount of a recipe, asks
    ``holds_service_token``: an evaluation token opens its route but holds no service credential."""
    path = "/reef/scenarios/agent/evaluation/v1/service-token"

    async def run() -> None:
        client = _make_client(["secret"], evaluation_tokens=["eval"])
        async with client:
            for token, holds in (("secret", "True"), ("eval", "False")):
                resp = await client.post(path, headers={"Authorization": f"Bearer {token}"})
                assert resp.status == 200 and await resp.text() == holds
        client = _make_client(None)
        async with client:
            assert await (await client.post(path)).text() == "True"

    asyncio.run(run())


def round_token(scenario: str = "mine", *, expires_at: int | None = None, phase: str = "src") -> str:
    """The round token of round 3, attempt 1, of ``scenario`` for the service token ``secret``."""
    credential = RoundCredential(scenario, "run-1", 3, 1, phase, expires_at or int(time.time()) + 600)  # type: ignore[arg-type]
    token = round_token_for("secret", credential)
    assert token is not None
    return token


def test_a_round_token_opens_the_round_routes_of_its_scenario_alone() -> None:
    async def run() -> None:
        async with _make_client("secret") as client:
            headers = {"Authorization": f"Bearer {round_token()}"}
            response = await client.get("/reef/scenarios/mine/rounds/v1/round", headers=headers)
            assert (response.status, await response.text()) == (200, "src 3")
            response = await client.post("/reef/scenarios/mine/rounds/v1/propose", headers=headers)
            assert response.status == 200
            # Another scenario and a route that is no round route stay closed.
            for method, path in (
                ("GET", "/reef/scenarios/other/rounds/v1/round"),
                # A path below the round routes that names no round route.
                ("GET", "/reef/scenarios/mine/rounds/v1/context"),
                ("GET", "/protected"),
                ("POST", "/reef/scenarios/mine/update"),
            ):
                response = await client.request(method, path, headers=headers)
                assert response.status == 401, path
            # A scenario name with an escaped character is one path segment, and the token of that name opens it.
            escaped = {"Authorization": f"Bearer {round_token('a/b')}"}
            response = await client.get("/reef/scenarios/a%2Fb/rounds/v1/round", headers=escaped)
            assert response.status == 200
            # The router keeps an invalid escape as it is; the token of a name that decodes it otherwise stays out.
            invalid = {"Authorization": f"Bearer {round_token('a\ufffdb')}"}
            response = await client.get("/reef/scenarios/a%FFb/rounds/v1/round", headers=invalid)
            assert response.status == 401
            literal = {"Authorization": f"Bearer {round_token('a%FFb')}"}
            response = await client.get("/reef/scenarios/a%25FFb/rounds/v1/round", headers=literal)
            assert response.status == 200

    asyncio.run(run())


@pytest.mark.parametrize("model", ["evaluation", "models/judge"], ids=["served model", "named model"])
def test_a_src_token_opens_the_unrecorded_model_calls_of_its_scenario_alone(model: str) -> None:
    call = f"/reef/scenarios/mine/{model}/v1/chat/completions"

    async def run() -> None:
        async with _make_client("secret") as client:
            # An OpenAI client sends the token as a Bearer credential, an Anthropic one in x-api-key.
            for headers in ({"Authorization": f"Bearer {round_token()}"}, {"x-api-key": round_token()}):
                response = await client.post(call, headers=headers)
                assert response.status == 200
            service_token = f"/reef/scenarios/mine/{model}/v1/service-token"
            response = await client.post(service_token, headers={"x-api-key": round_token()})
            assert (response.status, await response.text()) == (200, "False")

            refused = [
                ("POST", call, round_token(phase="tests")),
                ("POST", call, round_token("other")),
                ("POST", call, round_token(expires_at=int(time.time()) - 1)),
                ("GET", call, round_token()),
                ("POST", "/reef/scenarios/mine/models/v1/chat/completions", round_token()),
                ("POST", "/reef/scenarios/mine/models/a/b/v1/chat/completions", round_token()),
                # Calls that make a record, and evaluation calls that name an artifact or a component.
                ("POST", "/v1/chat/completions", round_token()),
                ("POST", "/reef/scenarios/mine/v1/chat/completions", round_token()),
                ("POST", "/reef/scenarios/mine/artifacts/r1/evaluation/v1/chat/completions", round_token()),
                ("POST", "/reef/scenarios/mine/components/harness/evaluation/v1/chat/completions", round_token()),
            ]
            for method, path, token in refused:
                response = await client.request(method, path, headers={"Authorization": f"Bearer {token}"})
                assert response.status == 401, (method, path)

    asyncio.run(run())


def test_an_expired_or_altered_round_token_or_one_of_another_service_is_refused() -> None:
    async def run() -> None:
        expired = round_token(expires_at=int(time.time()) - 1)
        prefix, claims, signature = round_token().split(".")
        other_claims = round_token("other").split(".")[1]
        foreign = round_token_for(
            "another-secret", RoundCredential("mine", "run-1", 3, 1, "src", int(time.time()) + 600)
        )
        async with _make_client("secret") as client:
            for token in (expired, f"{prefix}.{other_claims}.{signature}", f"{prefix}.{claims}.{'0' * 64}", foreign):
                response = await client.get(
                    "/reef/scenarios/mine/rounds/v1/round", headers={"Authorization": f"Bearer {token}"}
                )
                assert response.status == 401, token
            # The service token still opens a round route, with no round credential.
            response = await client.get(
                "/reef/scenarios/mine/rounds/v1/round", headers={"Authorization": "Bearer secret"}
            )
            assert (response.status, await response.text()) == (200, "none")

    asyncio.run(run())


def test_a_service_without_tokens_makes_no_round_token() -> None:
    assert round_token_for(None, RoundCredential("mine", "run-1", 0, 1, "tests", int(time.time()) + 600)) is None


@pytest.mark.parametrize(
    ("principal", "admin"),
    [
        ("", False),
        ("   ", False),
        (123, False),
        ("alice", 1),
        ("alice", "yes"),
    ],
)
def test_caller_validates_principal_and_admin(principal: object, admin: object) -> None:
    with pytest.raises(ValueError):
        Caller(principal=principal, admin=admin)  # type: ignore[arg-type]


def test_bearer_token_authorizer_sets_callers_and_translates_refusals() -> None:
    digest = hashlib.sha256(b"secret").digest()
    expires_at = int(time.time()) + 600
    page_key = page_key_for_digest(digest, "mine")
    signature = download_signature(digest, "/reef/namespaces/team/data/item/archive", {}, expires_at)

    def build_app(authorizer: RequestAuthorizer | None, tokens=None) -> web.Application:
        app = web.Application(middlewares=[create_authentication_middleware(tokens, authorizer=authorizer)])

        async def inspect_caller(request: web.Request) -> web.Response:
            caller = authorized_caller(request)
            assert caller is not None
            return web.json_response(
                {
                    "principal": caller.principal,
                    "admin": caller.admin,
                    "holds_service_token": holds_service_token(request),
                }
            )

        app.router.add_get("/healthz", inspect_caller)
        app.router.add_get("/protected", inspect_caller)
        app.router.add_get("/reef/harness/requests/req1/page", inspect_caller)
        add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", inspect_caller)
        app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", inspect_caller)
        app.router.add_get("/reef/scenarios/{scenario}/rounds/v1/{route:.+}", inspect_caller)
        app.setdefault(MODEL_ROUTES, set()).add(app.router.add_post("/v1/chat/completions", inspect_caller))
        return app

    async def run() -> None:
        authorizer = BearerTokenAuthorizer("secret", evaluation_tokens="eval")
        async with TestClient(TestServer(build_app(authorizer))) as client:
            cases = [
                ("GET", "/protected", {"headers": {"Authorization": "Bearer secret"}}, "service", True),
                (
                    "POST",
                    "/reef/scenarios/mine/evaluation/v1/chat/completions",
                    {"headers": {"Authorization": "Bearer eval"}},
                    "evaluation",
                    False,
                ),
                (
                    "GET",
                    "/reef/scenarios/mine/rounds/v1/round",
                    {"headers": {"Authorization": f"Bearer {round_token('mine', expires_at=expires_at)}"}},
                    "round:mine:run-1",
                    False,
                ),
                (
                    "GET",
                    "/reef/harness/requests/req1/page",
                    {"params": {"scenario": "mine", "key": page_key}},
                    "page",
                    False,
                ),
                (
                    "GET",
                    "/reef/namespaces/team/data/item/archive",
                    {"params": {"expires": str(expires_at), "signature": signature}},
                    "download",
                    False,
                ),
                # Explicit authorizer keeps /healthz anonymous non-admin.
                ("GET", "/healthz", {}, "anonymous", False),
            ]
            for method, path, options, principal, admin in cases:
                response = await client.request(method, path, **options)
                assert response.status == 200, (method, path)
                assert await response.json() == {
                    "principal": principal,
                    "admin": admin,
                    "holds_service_token": admin,
                }

            denied = await client.get("/protected")
            assert denied.status == 401
            assert (await denied.json())["error"] == {
                "code": "unauthenticated",
                "message": "invalid service token",
                "retryable": False,
                "details": {},
            }
            model_denied = await client.post("/v1/chat/completions")
            assert model_denied.status == 401
            assert await model_denied.text() == "unauthenticated: invalid service token"

        async with TestClient(TestServer(build_app(BearerTokenAuthorizer(None)))) as client:
            assert await (await client.get("/protected")).json() == {
                "principal": "service",
                "admin": True,
                "holds_service_token": True,
            }
            assert await (await client.get("/healthz")).json() == {
                "principal": "anonymous",
                "admin": False,
                "holds_service_token": False,
            }

        async with TestClient(TestServer(build_app(None, tokens=None))) as client:
            assert await (await client.get("/healthz")).json() == {
                "principal": "anonymous",
                "admin": True,
                "holds_service_token": True,
            }

        async with TestClient(TestServer(build_app(None, tokens="secret"))) as client:
            assert await (await client.get("/healthz")).json() == {
                "principal": "anonymous",
                "admin": False,
                "holds_service_token": False,
            }

    asyncio.run(run())


def test_custom_authorizer_receives_route_target_and_enforces_caller_and_errors() -> None:
    seen: list[tuple[str, PublicRoute | None, RouteTarget]] = []

    class PolicyAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            seen.append((request.method, route, target))
            mode = request.headers.get("x-mode", "reader")
            if mode == "admin":
                return Caller(principal="ops", admin=True)
            if mode == "deny-401":
                raise RequestStatusError("login required", code="unauthenticated", status=401)
            if mode == "deny-403":
                raise RequestStatusError("not allowed", code="forbidden", status=403)
            if mode == "deny-503":
                raise RequestStatusError("auth down", code="auth_unavailable", status=503)
            return Caller(principal="reader", admin=False)

    app = service_application(authorizer=PolicyAuthorizer())

    async def inspect_caller(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response(
            {
                "principal": caller.principal,
                "admin": caller.admin,
                "holds_service_token": holds_service_token(request),
            }
        )

    async def admin_only(request: web.Request) -> web.Response:
        if not holds_service_token(request):
            raise RequestStatusError("admin required", code="forbidden", status=403)
        return web.json_response({"ok": True})

    add_public_route(app, "scenarios.post_update_scenario", inspect_caller)
    add_public_route(app, "scenarios.get_scenarios", inspect_caller, head=True)
    add_public_route(app, "data.get_query", inspect_caller)
    add_public_route(app, "records.post_train", inspect_caller)
    add_public_route(app, "system.get_status", inspect_caller)
    app.router.add_get("/custom", inspect_caller)
    app.router.add_post("/admin-only", admin_only)
    app.setdefault(MODEL_ROUTES, set()).add(add_public_route(app, "inference.post_chat_completions", inspect_caller))

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/healthz", headers={"x-mode": "deny-403"})).status == 200
            assert seen == []

            assert (await client.post("/reef/scenarios/math/update")).status == 200
            assert (await client.head("/reef/scenarios")).status == 200
            assert (await client.get("/reef/namespaces/team/data")).status == 200
            assert (await client.post("/reef/train", headers={"x-reef-scenario": "code"})).status == 200
            assert (await client.get("/reef/status")).status == 200
            assert (await client.get("/custom")).status == 200
            assert seen == [
                ("POST", ROUTES["scenarios.post_update_scenario"], RouteTarget("math", None)),
                ("HEAD", ROUTES["scenarios.get_scenarios"], RouteTarget(None, None)),
                ("GET", ROUTES["data.get_query"], RouteTarget(None, "team")),
                ("POST", ROUTES["records.post_train"], RouteTarget("code", None)),
                ("GET", ROUTES["system.get_status"], RouteTarget(None, None)),
                ("GET", None, RouteTarget(None, None)),
            ]

            non_admin = await client.get("/custom", headers={"x-mode": "reader"})
            assert await non_admin.json() == {"principal": "reader", "admin": False, "holds_service_token": False}
            assert (await client.post("/admin-only", headers={"x-mode": "reader"})).status == 403
            assert (await client.post("/admin-only", headers={"x-mode": "admin"})).status == 200

            for mode, status, code, message, retryable in (
                ("deny-401", 401, "unauthenticated", "login required", False),
                ("deny-403", 403, "forbidden", "not allowed", False),
                ("deny-503", 503, "auth_unavailable", "auth down", True),
            ):
                refused = await client.get("/custom", headers={"x-mode": mode})
                assert refused.status == status
                assert (await refused.json())["error"] == {
                    "code": code,
                    "message": message,
                    "retryable": retryable,
                    "details": {},
                }

            model_refused = await client.post("/v1/chat/completions", headers={"x-mode": "deny-403"})
            assert model_refused.status == 403
            assert await model_refused.text() == "forbidden: not allowed"

    asyncio.run(run())


def test_add_signed_download_controls_head_route() -> None:
    app = web.Application()

    async def download(request: web.Request) -> web.Response:
        del request
        return web.Response(text="bytes")

    add_signed_download(app, "/default", download)
    add_signed_download(app, "/no-head", download, head=False)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/default")).status == 200
            assert (await client.head("/default")).status == 200
            assert (await client.get("/no-head")).status == 200
            assert (await client.head("/no-head")).status == 405

    asyncio.run(run())


def test_custom_authorizer_with_service_tokens_verifies_and_signs_scoped_credentials() -> None:
    calls: list[str] = []

    class ExternalAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            del route, target
            calls.append(request.rel_url.path)
            if request.headers.get("x-user") == "root":
                return Caller(principal="root", admin=True)
            raise RequestStatusError("login required", code="unauthenticated", status=401)

    app = service_application(tokens="svc", authorizer=ExternalAuthorizer())

    async def round_handler(request: web.Request) -> web.Response:
        cred = round_credential(request)
        caller = authorized_caller(request)
        assert cred is not None and caller is not None
        return web.json_response({"principal": caller.principal, "admin": caller.admin, "phase": cred.phase})

    async def page_handler(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response(
            {"principal": caller.principal, "admin": caller.admin, "query": page_query(request, "mine")}
        )

    async def download_handler(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, 60)
            return web.json_response(
                {"principal": caller.principal, "admin": caller.admin, "url": url, "expires_at": expires_at}
            )
        return web.json_response({"principal": caller.principal, "admin": caller.admin})

    app.router.add_get("/reef/scenarios/{scenario}/rounds/v1/{route:.+}", round_handler)
    app.router.add_get("/reef/harness/requests/{record_id}/page", page_handler)
    add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", download_handler)

    expires_at = int(time.time()) + 600
    valid_token = round_token_for("svc", RoundCredential("mine", "run-1", 2, 1, "src", expires_at))
    expired_token = round_token_for("svc", RoundCredential("mine", "run-1", 2, 1, "src", int(time.time()) - 1))
    foreign_token = round_token_for("other", RoundCredential("mine", "run-1", 2, 1, "src", expires_at))
    assert valid_token is not None and expired_token is not None and foreign_token is not None

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            # Valid reef-round token is admitted directly by Reef without calling ExternalAuthorizer.
            ok_round = await client.get(
                "/reef/scenarios/mine/rounds/v1/round", headers={"Authorization": f"Bearer {valid_token}"}
            )
            assert ok_round.status == 200
            assert await ok_round.json() == {"principal": "round:mine:run-1", "admin": False, "phase": "src"}
            assert calls == []

            # Invalid or expired reef-round tokens fail 401 without calling ExternalAuthorizer.
            for bad_token in (expired_token, foreign_token, "reef-round.invalid.sig"):
                refused = await client.get(
                    "/reef/scenarios/mine/rounds/v1/round", headers={"Authorization": f"Bearer {bad_token}"}
                )
                assert refused.status == 401
            assert calls == []

            # An admin custom caller receives a signed download URL; follow-up GET bypasses ExternalAuthorizer.
            download_meta = await client.get(
                "/reef/namespaces/team/data/item/archive?signed=1", headers={"x-user": "root"}
            )
            assert download_meta.status == 200
            signed_url = (await download_meta.json())["url"]
            assert "expires=" in signed_url and "signature=" in signed_url
            follow_download = await client.get(signed_url)
            assert follow_download.status == 200
            assert (await follow_download.json())["principal"] == "download"
            assert calls == ["/reef/namespaces/team/data/item/archive"]

            # An admin custom caller receives a keyed page query; follow-up GET bypasses ExternalAuthorizer.
            page_meta = await client.get("/reef/harness/requests/req1/page", headers={"x-user": "root"})
            assert page_meta.status == 200
            query = (await page_meta.json())["query"]
            assert "key=" in query
            follow_page = await client.get(f"/reef/harness/requests/req1/page?{query}")
            assert follow_page.status == 200
            assert (await follow_page.json())["principal"] == "page"
            assert calls == [
                "/reef/namespaces/team/data/item/archive",
                "/reef/harness/requests/req1/page",
            ]

    asyncio.run(run())


def test_custom_authorizer_without_service_tokens_blocks_round_tokens_and_unsigned_downloads() -> None:
    calls: list[str] = []

    class ExternalAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            del route, target
            calls.append(request.rel_url.path)
            return Caller(principal="root", admin=True)

    app = service_application(tokens=None, authorizer=ExternalAuthorizer())

    async def download_handler(request: web.Request) -> web.Response:
        url, _ = signed_download_url(request, 60)
        return web.json_response({"url": url})

    async def round_handler(request: web.Request) -> web.Response:
        del request
        return web.Response(text="ok")

    app.router.add_get("/reef/scenarios/{scenario}/rounds/v1/{route:.+}", round_handler)
    add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", download_handler)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            round_token_value = round_token_for(
                "svc", RoundCredential("mine", "run-1", 1, 1, "src", int(time.time()) + 600)
            )
            assert round_token_value is not None
            refused = await client.get(
                "/reef/scenarios/mine/rounds/v1/round", headers={"Authorization": f"Bearer {round_token_value}"}
            )
            assert refused.status == 401
            assert calls == []

            unsigned = await client.get("/reef/namespaces/team/data/item/archive")
            assert unsigned.status == 501
            assert (await unsigned.json())["error"]["code"] == "not_implemented"
            assert calls == ["/reef/namespaces/team/data/item/archive"]

    asyncio.run(run())


def test_one_shot_token_iterators_still_enforce_authentication() -> None:
    async def run() -> None:
        async with _make_client(iter(["secret"]), evaluation_tokens=iter(["eval-secret"])) as client:
            assert (await client.get("/protected")).status == 401
            assert (await client.get("/protected", headers={"Authorization": "Bearer secret"})).status == 200
            eval_path = "/reef/scenarios/agent/evaluation/v1/chat/completions"
            assert (await client.post(eval_path, headers={"Authorization": "Bearer eval-secret"})).status == 200
            assert (await client.get("/protected", headers={"Authorization": "Bearer eval-secret"})).status == 401

    asyncio.run(run())


def test_signed_download_caller_cannot_resign_or_mint_page_keys() -> None:
    calls: list[str] = []

    class ExternalAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            del route, target
            calls.append(request.rel_url.path)
            if request.headers.get("x-user") == "root":
                return Caller(principal="root", admin=True)
            raise RequestStatusError("login required", code="unauthenticated", status=401)

    async def download_handler(request: web.Request) -> web.Response:
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, int(request.query.get("expires_in", "60")))
            return web.json_response({"url": url, "expires_at": expires_at})
        return web.json_response({"query": page_query(request, "mine")})

    async def run() -> None:
        for authorizer in (ExternalAuthorizer(), None):
            calls.clear()
            app = service_application(tokens="svc", authorizer=authorizer)
            add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", download_handler)
            auth_headers = {"x-user": "root"} if authorizer is not None else {"Authorization": "Bearer svc"}
            async with TestClient(TestServer(app)) as client:
                issued = await client.get(
                    "/reef/namespaces/team/data/item/archive?signed=1&expires_in=60", headers=auth_headers
                )
                assert issued.status == 200
                signed_url = (await issued.json())["url"]
                assert "expires=" in signed_url and "signature=" in signed_url

                # Appending signed=1&expires_in=86400 to a signed download URL must fail with 403.
                extended = await client.get(f"{signed_url}&signed=1&expires_in=86400")
                assert extended.status == 403
                assert (await extended.json())["error"]["code"] == "forbidden"

                # A signed download request must not receive a page key either.
                page_response = await client.get(signed_url)
                assert page_response.status == 200
                assert await page_response.json() == {"query": "scenario=mine"}

                if authorizer is not None:
                    assert calls == ["/reef/namespaces/team/data/item/archive"]

    asyncio.run(run())


def test_evaluation_token_with_round_token_prefix_is_accepted_on_evaluation_post() -> None:
    calls: list[str] = []
    prefixed_eval = f"{ROUND_TOKEN_PREFIX}custom-eval"

    class ExternalAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            del request, route, target
            calls.append("called")
            raise RequestStatusError("login required", code="unauthenticated", status=401)

    app = service_application(tokens="svc", evaluation_tokens=prefixed_eval, authorizer=ExternalAuthorizer())

    async def inspect_caller(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response({"principal": caller.principal, "admin": caller.admin})

    app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", inspect_caller)
    app.router.add_get("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", inspect_caller)
    app.router.add_get("/protected", inspect_caller)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            headers = {"Authorization": f"Bearer {prefixed_eval}"}
            ok = await client.post("/reef/scenarios/agent/evaluation/v1/chat/completions", headers=headers)
            assert ok.status == 200
            assert await ok.json() == {"principal": "evaluation", "admin": False}
            assert (
                await client.get("/reef/scenarios/agent/evaluation/v1/chat/completions", headers=headers)
            ).status == 401
            assert (await client.get("/protected", headers=headers)).status == 401
            assert calls == []

    asyncio.run(run())


def test_bearer_authorizer_subclass_uses_its_own_digests_for_scoped_credentials() -> None:
    class DerivedBearer(BearerTokenAuthorizer):
        pass

    app = service_application(tokens=None, authorizer=DerivedBearer("secret"))

    async def round_handler(request: web.Request) -> web.Response:
        cred = round_credential(request)
        caller = authorized_caller(request)
        assert cred is not None and caller is not None
        return web.json_response({"principal": caller.principal, "admin": caller.admin, "phase": cred.phase})

    app.router.add_get("/reef/scenarios/{scenario}/rounds/v1/{route:.+}", round_handler)

    expires_at = int(time.time()) + 600
    valid_token = round_token_for("secret", RoundCredential("mine", "run-1", 4, 1, "src", expires_at))
    foreign_token = round_token_for("other", RoundCredential("mine", "run-1", 4, 1, "src", expires_at))
    assert valid_token is not None and foreign_token is not None

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            ok = await client.get(
                "/reef/scenarios/mine/rounds/v1/round", headers={"Authorization": f"Bearer {valid_token}"}
            )
            assert ok.status == 200
            assert await ok.json() == {"principal": "round:mine:run-1", "admin": False, "phase": "src"}

            refused = await client.get(
                "/reef/scenarios/mine/rounds/v1/round", headers={"Authorization": f"Bearer {foreign_token}"}
            )
            assert refused.status == 401

    asyncio.run(run())


def test_a_non_admin_custom_caller_cannot_have_reef_sign_links() -> None:
    """A page key opens the pages of a whole scenario and does not expire, and a signed URL skips the authorizer.
    So Reef signs them for an admin caller alone, as it signed them for a service token alone before custom
    authorizers. A non-admin caller gets an unkeyed page link, and a 403 for a signed download URL."""

    class ExternalAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            user = request.headers.get("x-user", "")
            if user in ("alice", "root"):
                return Caller(principal=user, admin=user == "root")
            raise RequestStatusError("login required", code="unauthenticated", status=401)

    app = service_application(tokens="svc", authorizer=ExternalAuthorizer())

    async def download_handler(request: web.Request) -> web.Response:
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, 60)
            return web.json_response({"url": url, "expires_at": expires_at})
        return web.json_response({"query": page_query(request, "mine")})

    add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", download_handler)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            path = "/reef/namespaces/team/data/item/archive"
            page = await client.get(path, headers={"x-user": "alice"})
            assert await page.json() == {"query": "scenario=mine"}
            refused = await client.get(f"{path}?signed=1", headers={"x-user": "alice"})
            assert refused.status == 403
            assert (await refused.json())["error"]["code"] == "forbidden"

            admin_page = await client.get(path, headers={"x-user": "root"})
            assert "key=" in (await admin_page.json())["query"]
            signed = await client.get(f"{path}?signed=1", headers={"x-user": "root"})
            assert "signature=" in (await signed.json())["url"]

    asyncio.run(run())


def test_a_bearer_authorizer_subclass_signs_links_that_it_opens() -> None:
    """When deployment tokens are configured alongside a subclass, those tokens are the sole signing root, so links
    issued for an admin caller are signed with ``app-token`` and redeemed through ``scoped_credential_caller``."""

    class DerivedBearer(BearerTokenAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            if request.headers.get("x-user") == "root":
                return Caller(principal="root", admin=True)
            return await super().authorize(request, route, target)

    app = service_application(tokens="app-token", authorizer=DerivedBearer("secret"))

    async def page_handler(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response({"principal": caller.principal, "query": page_query(request, "mine")})

    async def download_handler(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, 60)
            return web.json_response({"url": url, "expires_at": expires_at})
        return web.json_response({"principal": caller.principal})

    app.router.add_get("/reef/harness/requests/{record_id}/page", page_handler)
    add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", download_handler)

    expected_key = page_key_for_digest(hashlib.sha256(b"app-token").digest(), "mine")
    subclass_key = page_key_for_digest(hashlib.sha256(b"secret").digest(), "mine")
    expires_at = int(time.time()) + 600
    subclass_sig = download_signature(
        hashlib.sha256(b"secret").digest(), "/reef/namespaces/team/data/item/archive", {}, expires_at
    )

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            issued = await client.get("/reef/harness/requests/req1/page", headers={"x-user": "root"})
            query = (await issued.json())["query"]
            assert query == f"scenario=mine&key={expected_key}"
            opened = await client.get(f"/reef/harness/requests/req1/page?{query}")
            assert opened.status == 200
            assert (await opened.json())["principal"] == "page"

            download_meta = await client.get(
                "/reef/namespaces/team/data/item/archive?signed=1", headers={"x-user": "root"}
            )
            assert download_meta.status == 200
            signed_url = (await download_meta.json())["url"]
            assert "expires=" in signed_url and "signature=" in signed_url
            follow_download = await client.get(signed_url)
            assert follow_download.status == 200
            assert (await follow_download.json())["principal"] == "download"

            assert (
                await client.get("/reef/harness/requests/req1/page", params={"scenario": "mine", "key": subclass_key})
            ).status == 401
            assert (
                await client.get(
                    "/reef/namespaces/team/data/item/archive",
                    params={"expires": str(expires_at), "signature": subclass_sig},
                )
            ).status == 401

    asyncio.run(run())


def test_a_non_admin_caller_of_a_bearer_authorizer_subclass_signs_nothing() -> None:
    """A subclass that accepts a service token through the base class and returns a non-admin caller gets no
    page key and no signed download URL from that token."""

    class ReducedBearer(BearerTokenAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            caller = await super().authorize(request, route, target)
            return Caller(principal=caller.principal, admin=False)

    app = service_application(tokens="svc", authorizer=ReducedBearer("svc"))

    async def download_handler(request: web.Request) -> web.Response:
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, 60)
            return web.json_response({"url": url, "expires_at": expires_at})
        return web.json_response({"query": page_query(request, "mine")})

    add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", download_handler)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            path = "/reef/namespaces/team/data/item/archive"
            headers = {"Authorization": "Bearer svc"}
            page = await client.get(path, headers=headers)
            assert await page.json() == {"query": "scenario=mine"}
            refused = await client.get(f"{path}?signed=1", headers=headers)
            assert refused.status == 403
            assert (await refused.json())["error"]["code"] == "forbidden"

    asyncio.run(run())


def test_bearer_authorizer_subclass_keeps_deployment_scoped_credentials() -> None:
    """When deployment tokens are configured alongside a subclass, those tokens are the sole signing root for scoped
    credentials: worker round tokens, client tokens, evaluation tokens, and admin-signed links succeed, while tokens
    only in the subclass cannot mint valid page keys, download signatures, round tokens, or client tokens."""

    class DerivedBearer(BearerTokenAuthorizer):
        pass

    eval_token = evaluation_token_for("worker-token")
    assert eval_token is not None
    app = service_application(
        tokens="worker-token",
        evaluation_tokens=eval_token,
        authorizer=DerivedBearer("custom-token"),
    )

    async def inspect_caller(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response({"principal": caller.principal, "admin": caller.admin})

    async def page_handler(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response({"principal": caller.principal, "query": page_query(request, "mine")})

    async def download_handler(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, 60)
            return web.json_response({"principal": caller.principal, "url": url, "expires_at": expires_at})
        return web.json_response({"principal": caller.principal})

    app.router.add_get("/reef/scenarios/{scenario}/rounds/v1/{route:.+}", inspect_caller)
    app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", inspect_caller)
    add_public_route(app, "scenarios.get_record_list", inspect_caller)
    app.router.add_get("/reef/harness/requests/{record_id}/page", page_handler)
    add_signed_download(app, "/reef/namespaces/{owner}/data/{item_id}/archive", download_handler)
    app.router.add_get("/protected", inspect_caller)

    expires_at = int(time.time()) + 600
    worker_round_token = round_token_for("worker-token", RoundCredential("mine", "run-1", 5, 1, "src", expires_at))
    worker_client_token = client_token_for("worker-token", ClientCredential("mine", expires_at))
    custom_round_token = round_token_for("custom-token", RoundCredential("mine", "run-1", 5, 1, "src", expires_at))
    custom_client_token = client_token_for("custom-token", ClientCredential("mine", expires_at))
    assert worker_round_token is not None and custom_round_token is not None
    expected_key = page_key_for_digest(hashlib.sha256(b"worker-token").digest(), "mine")
    custom_key = page_key_for_digest(hashlib.sha256(b"custom-token").digest(), "mine")
    custom_signature = download_signature(
        hashlib.sha256(b"custom-token").digest(), "/reef/namespaces/team/data/item/archive", {}, expires_at
    )

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            round_ok = await client.get(
                "/reef/scenarios/mine/rounds/v1/round",
                headers={"Authorization": f"Bearer {worker_round_token}"},
            )
            assert round_ok.status == 200
            assert await round_ok.json() == {"principal": "round:mine:run-1", "admin": False}

            client_ok = await client.get(
                "/reef/scenarios/mine/records",
                headers={"Authorization": f"Bearer {worker_client_token}"},
            )
            assert client_ok.status == 200
            assert await client_ok.json() == {"principal": "client:mine", "admin": False}

            eval_ok = await client.post(
                "/reef/scenarios/mine/evaluation/v1/chat/completions",
                headers={"Authorization": f"Bearer {eval_token}"},
            )
            assert eval_ok.status == 200
            assert await eval_ok.json() == {"principal": "evaluation", "admin": False}

            worker_raw = await client.get("/protected", headers={"Authorization": "Bearer worker-token"})
            assert worker_raw.status == 401
            assert (await worker_raw.json())["error"]["code"] == "unauthenticated"

            custom_headers = {"Authorization": "Bearer custom-token"}
            custom_ok = await client.get("/protected", headers=custom_headers)
            assert custom_ok.status == 200
            assert await custom_ok.json() == {"principal": "service", "admin": True}

            issued_page = await client.get("/reef/harness/requests/req1/page", headers=custom_headers)
            assert issued_page.status == 200
            query = (await issued_page.json())["query"]
            assert query == f"scenario=mine&key={expected_key}"
            opened_page = await client.get(f"/reef/harness/requests/req1/page?{query}")
            assert opened_page.status == 200
            assert (await opened_page.json())["principal"] == "page"

            issued_download = await client.get(
                "/reef/namespaces/team/data/item/archive?signed=1", headers=custom_headers
            )
            assert issued_download.status == 200
            signed_url = (await issued_download.json())["url"]
            assert "expires=" in signed_url and "signature=" in signed_url
            opened_download = await client.get(signed_url)
            assert opened_download.status == 200
            assert (await opened_download.json())["principal"] == "download"

            # Subclass tokens outside deployment tokens are never scoped signing roots.
            for method, path, kwargs in (
                ("GET", "/reef/harness/requests/req1/page", {"params": {"scenario": "mine", "key": custom_key}}),
                (
                    "GET",
                    "/reef/namespaces/team/data/item/archive",
                    {"params": {"expires": str(expires_at), "signature": custom_signature}},
                ),
                (
                    "GET",
                    "/reef/scenarios/mine/rounds/v1/round",
                    {"headers": {"Authorization": f"Bearer {custom_round_token}"}},
                ),
                (
                    "GET",
                    "/reef/scenarios/mine/records",
                    {"headers": {"Authorization": f"Bearer {custom_client_token}"}},
                ),
            ):
                refused = await client.request(method, path, **kwargs)
                assert refused.status == 401, (method, path, kwargs)

    asyncio.run(run())


def test_explicit_bearer_authorizer_keeps_startup_evaluation_tokens() -> None:
    """An explicit ``BearerTokenAuthorizer`` without constructor ``evaluation_tokens`` still admits the
    startup-supplied evaluation token without granting admin access."""

    eval_token = evaluation_token_for("svc")
    assert eval_token is not None
    app = service_application(
        tokens="svc",
        evaluation_tokens=eval_token,
        authorizer=BearerTokenAuthorizer("svc"),
    )

    async def inspect_caller(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response({"principal": caller.principal, "admin": caller.admin})

    app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", inspect_caller)
    app.router.add_get("/protected", inspect_caller)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            eval_ok = await client.post(
                "/reef/scenarios/mine/evaluation/v1/chat/completions",
                headers={"Authorization": f"Bearer {eval_token}"},
            )
            assert eval_ok.status == 200
            assert await eval_ok.json() == {"principal": "evaluation", "admin": False}

            svc_ok = await client.get("/protected", headers={"Authorization": "Bearer svc"})
            assert svc_ok.status == 200
            assert await svc_ok.json() == {"principal": "service", "admin": True}

    asyncio.run(run())


def test_a_custom_authorizer_runs_behind_the_client_token_check() -> None:
    """With service tokens, Reef checks a client token itself: a valid one opens the routes of its scenario without
    the custom authorizer, and an expired or foreign one is refused before the authorizer runs."""
    calls: list[str] = []

    class ExternalAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            calls.append(request.rel_url.path)
            return Caller(principal="root", admin=True)

    app = service_application(tokens="svc", authorizer=ExternalAuthorizer())

    async def records(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        credential = client_credential(request)
        assert caller is not None and credential is not None
        return web.json_response({"principal": caller.principal, "admin": caller.admin})

    app.router.add_get("/reef/scenarios/{scenario}/records", records)
    expires_at = int(time.time()) + 600

    def headers(credential: ClientCredential) -> dict[str, str]:
        return {"Authorization": f"Bearer {client_token_for('svc', credential)}"}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            opened = await client.get(
                "/reef/scenarios/mine/records", headers=headers(ClientCredential("mine", expires_at))
            )
            assert await opened.json() == {"principal": "client:mine", "admin": False}
            foreign = await client.get(
                "/reef/scenarios/other/records", headers=headers(ClientCredential("mine", expires_at))
            )
            assert foreign.status == 403
            expired = await client.get(
                "/reef/scenarios/mine/records", headers=headers(ClientCredential("mine", int(time.time()) - 1))
            )
            assert expired.status == 401
            assert calls == []

    asyncio.run(run())


def test_explicit_bearer_authorizer_admits_a_deployment_token_with_a_scoped_prefix() -> None:
    """A configured deployment token that starts with a scoped-credential prefix is a service token, on the explicit
    path as on the default one."""

    prefixed = f"{ROUND_TOKEN_PREFIX}deployment"

    async def inspect_caller(request: web.Request) -> web.Response:
        caller = authorized_caller(request)
        assert caller is not None
        return web.json_response({"principal": caller.principal, "admin": caller.admin})

    async def run() -> None:
        for authorizer in (None, BearerTokenAuthorizer(prefixed)):
            app = service_application(tokens=prefixed, authorizer=authorizer)
            app.router.add_get("/protected", inspect_caller)
            async with TestClient(TestServer(app)) as client:
                ok = await client.get("/protected", headers={"Authorization": f"Bearer {prefixed}"})
                assert ok.status == 200
                assert await ok.json() == {"principal": "service", "admin": True}
                forged = await client.get("/protected", headers={"Authorization": f"Bearer {prefixed}x"})
                assert forged.status == 401

    asyncio.run(run())


def test_a_bearer_authorizer_without_tokens_admits_nothing_when_the_deployment_has_tokens() -> None:
    """An injected ``BearerTokenAuthorizer()`` does not turn authentication off for a deployment with tokens."""

    app = service_application(tokens="svc", authorizer=BearerTokenAuthorizer())

    async def ok(request: web.Request) -> web.Response:
        del request
        return web.Response(text="ok")

    app.router.add_get("/protected", ok)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/protected")).status == 401
            assert (await client.get("/protected", headers={"Authorization": "Bearer other"})).status == 401

    asyncio.run(run())


def test_a_service_token_that_is_also_an_evaluation_token_reaches_the_custom_authorizer() -> None:
    """A configured service token is judged by the authorizer, also on an evaluation route that its evaluation-token
    copy would open."""

    calls: list[str] = []

    class RefusingAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            del request, route, target
            calls.append("called")
            raise RequestStatusError("login required", code="unauthenticated", status=401)

    app = service_application(tokens="svc", evaluation_tokens="svc", authorizer=RefusingAuthorizer())

    async def ok(request: web.Request) -> web.Response:
        del request
        return web.Response(text="ok")

    app.router.add_post("/reef/scenarios/{scenario}/evaluation/v1/{route:.+}", ok)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post(
                "/reef/scenarios/mine/evaluation/v1/chat/completions", headers={"Authorization": "Bearer svc"}
            )
            assert refused.status == 401
            assert calls == ["called"]

    asyncio.run(run())
