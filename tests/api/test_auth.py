"""Bearer authentication middleware tests (issue #145)."""

from __future__ import annotations

import asyncio
import hashlib
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.core.http.auth import (
    RoundCredential,
    holds_service_token,
    page_key_for_digest,
    page_query,
    round_credential,
    round_token_for,
)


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


def test_scheme_is_case_insensitive() -> None:
    async def run() -> None:
        client = _make_client("secret")
        async with client:
            for scheme in ("Bearer", "bearer", "BEARER", "BeArEr"):
                resp = await client.get("/protected", headers={"Authorization": f"{scheme} secret"})
                assert resp.status == 200, scheme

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


def test_credential_stays_case_sensitive() -> None:
    async def run() -> None:
        client = _make_client("secret")
        async with client:
            resp = await client.get("/protected", headers={"Authorization": "Bearer SECRET"})
            assert resp.status == 401

    asyncio.run(run())


def test_malformed_or_wrong_scheme_is_rejected() -> None:
    async def run() -> None:
        client = _make_client("secret")
        async with client:
            for header in ("", "Bearer", "Bearer ", "Basic secret", "BearerSecret secret"):
                resp = await client.get("/protected", headers={"Authorization": header})
                assert resp.status == 401, header
            resp = await client.get("/protected")
            assert resp.status == 401

    asyncio.run(run())


def test_wrong_token_is_rejected() -> None:
    async def run() -> None:
        client = _make_client("secret")
        async with client:
            resp = await client.get("/protected", headers={"Authorization": "Bearer nope"})
            assert resp.status == 401

    asyncio.run(run())


def test_multiple_accepted_tokens_all_match_any_case() -> None:
    async def run() -> None:
        client = _make_client(["one", "two"])
        async with client:
            first = await client.get("/protected", headers={"Authorization": "bearer one"})
            second = await client.get("/protected", headers={"Authorization": "BEARER two"})
            assert first.status == 200
            assert second.status == 200

    asyncio.run(run())


def test_healthz_reachable_without_credentials() -> None:
    async def run() -> None:
        client = _make_client("secret")
        async with client:
            resp = await client.get("/healthz")
            assert resp.status == 200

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
