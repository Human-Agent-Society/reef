"""A client token opens the client routes of one scenario until it expires, and nothing else (RFC #2797)."""

from __future__ import annotations

import asyncio
import re
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.core.http.auth import ClientCredential, client_credential, client_token_for, holds_service_token
from reef.core.http.public import ROUTES
from reef.core.http.web import add_public_route, service_application
from reef.data.app import create_data_app
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.null import NullInferenceHandler
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

#: The operations that a client token opens. A new operation stays closed until the route table opens it.
CLIENT_OPERATIONS = frozenset(
    {
        "inference.get_startup_status",
        "inference.post_artifact",
        "inference.post_chat_completions",
        "inference.post_count_tokens",
        "inference.post_messages",
        "inference.post_responses",
        "inference.post_scenario_inference",
        "records.post_report",
        "scenarios.get_artifacts",
        "scenarios.get_commit_list",
        "scenarios.get_operation_list",
        "scenarios.get_record_detail",
        "scenarios.get_record_list",
        "scenarios.get_scenario_contract",
    }
)


def client_headers(
    scenario: str = "mine", *, expires_in: int = 600, service_token: str = "secret", header: str | None = None
) -> dict[str, str]:
    """The headers of a client whose token names ``scenario``, with the scenario header ``header`` when it is given."""
    token = client_token_for(service_token, ClientCredential(scenario, int(time.time()) + expires_in))
    return {"Authorization": f"Bearer {token}"} | ({} if header is None else {"x-reef-scenario": header})


def every_route_app() -> web.Application:
    """An app with each public route; each answers what the request's credential is."""

    async def credential(request: web.Request) -> web.Response:
        client = client_credential(request)
        name = None if client is None else client.scenario
        return web.json_response({"client": name, "service": holds_service_token(request)})

    app = service_application("secret")
    # In the order of the table: the route of a bound call comes before the wider route of an artifact.
    for operation in ROUTES:
        if operation != "service.get_health":
            add_public_route(app, operation, credential)
    # A route outside the table, as a plugin could add one.
    app.router.add_post("/v1/other", credential)
    return app


def sample_path(operation: str) -> str:
    """A path of ``operation`` in the scenario ``mine``."""
    path = ROUTES[operation].paths()[0].replace("{scenario}", "mine").replace("{step}", "1")
    return re.sub(r"\{route\}", "chat/completions", re.sub(r"\{(?!route)\w+\}", "x1", path))


def test_each_public_route_is_open_or_closed_to_a_client_token() -> None:
    assert {name for name, route in ROUTES.items() if "client_token" in route.credentials} == CLIENT_OPERATIONS
    closed = {name for name, route in ROUTES.items() if route.access != "public"} - CLIENT_OPERATIONS

    async def run() -> None:
        async with TestClient(TestServer(every_route_app())) as client:
            for operation in sorted(CLIENT_OPERATIONS | closed):
                method, path = ROUTES[operation].method, sample_path(operation)
                response = await client.request(method, path, headers=client_headers(header="mine"))
                if operation in CLIENT_OPERATIONS:
                    assert response.status == 200, operation
                    assert await response.json() == {"client": "mine", "service": False}
                else:
                    assert response.status == 403, operation
                    assert f"a client token does not open {method} " in await response.text()
            # An Anthropic client sends the token in x-api-key.
            token = client_headers()["Authorization"].removeprefix("Bearer ")
            response = await client.post(
                "/v1/chat/completions", headers={"x-api-key": token, "x-reef-scenario": "mine"}
            )
            assert response.status == 200
            for path in ("/v1/other", "/no/such/route"):
                response = await client.post(path, headers=client_headers(header="mine"))
                assert response.status == 403, path

    asyncio.run(run())


def test_a_client_token_opens_its_own_scenario_alone() -> None:
    async def run() -> None:
        async with TestClient(TestServer(every_route_app())) as client:
            only = "the client token is for the scenario 'mine' only"
            for path, headers, reason in (
                ("/reef/scenarios/other/records", client_headers(), only),
                # The path and the header name different scenarios, in both orders.
                ("/reef/scenarios/mine/records", client_headers(header="other"), only),
                ("/reef/scenarios/other/records", client_headers(header="mine"), only),
            ):
                response = await client.get(path, headers=headers)
                assert (response.status, (await response.json())["error"]["message"]) == (403, reason), path
            for path in ("/v1/chat/completions", "/reef/report"):
                for headers, reason in (
                    (client_headers(), "a client token needs the x-reef-scenario header on this route"),
                    (client_headers(header=""), only),
                    (client_headers(header="other"), only),
                ):
                    response = await client.post(path, headers=headers)
                    assert response.status == 403 and reason in await response.text(), (path, reason)
                twice = [*client_headers(header="mine").items(), ("x-reef-scenario", "mine")]
                response = await client.post(path, headers=twice)
                assert response.status == 403 and "one x-reef-scenario header" in await response.text()
                response = await client.post(path, headers=client_headers(header=" mine "))
                assert response.status == 200
            # A name with an escaped character is one path segment.
            response = await client.get("/reef/scenarios/a%2Fb/records", headers=client_headers("a/b"))
            assert response.status == 200
            response = await client.get("/reef/scenarios/a%FFb/records", headers=client_headers("a\ufffdb"))
            assert response.status == 403

    asyncio.run(run())


@pytest.mark.parametrize("header", ["x-reef-rollout", "x-reef-client-records-cut"])
def test_a_client_token_makes_no_call_without_a_record(header: str) -> None:
    async def run() -> None:
        async with TestClient(TestServer(every_route_app())) as client:
            for path in ("/v1/chat/completions", "/reef/scenarios/mine/v1/chat/completions"):
                for value, status in (("1", 403), ("True", 403), ("0", 200)):
                    response = await client.post(path, headers=client_headers(header="mine") | {header: value})
                    assert response.status == status, (path, value)

    asyncio.run(run())


def test_an_expired_altered_or_foreign_client_token_gets_401() -> None:
    prefix, claims, signature = client_headers()["Authorization"].split(".")
    other_claims = client_headers("other")["Authorization"].split(".")[1]
    invalid = "invalid service token"
    refused = (
        (client_headers(expires_in=-1)["Authorization"], "the client token expired"),
        (client_headers(service_token="another")["Authorization"], invalid),
        (f"{prefix}.{other_claims}.{signature}", invalid),
        (f"{prefix}.{claims}.{'0' * 64}", invalid),
        (f"{prefix}.{claims}", invalid),
        (f"{prefix}.é.{signature}", invalid),
        # The signature of one kind of token opens nothing as another kind.
        (f"Bearer reef-round.{claims}.{signature}", invalid),
    )

    async def run() -> None:
        async with TestClient(TestServer(every_route_app())) as client:
            for authorization, message in refused:
                response = await client.get("/reef/scenarios/mine/records", headers={"Authorization": authorization})
                assert response.status == 401, authorization
                assert (await response.json())["error"]["message"] == message

    asyncio.run(run())


def test_each_accepted_service_token_can_sign_a_client_token() -> None:
    async def run() -> None:
        app = service_application(["first", "second"])

        async def records(request: web.Request) -> web.Response:
            return web.Response(text="ok")

        add_public_route(app, "scenarios.get_record_list", records)
        async with TestClient(TestServer(app)) as client:
            for service_token, status in (("first", 200), ("second", 200), ("removed", 401)):
                headers = client_headers(service_token=service_token)
                assert (await client.get("/reef/scenarios/mine/records", headers=headers)).status == status

    asyncio.run(run())


@pytest.mark.parametrize("scenario", ["", " mine", "mine\n"])
def test_a_client_credential_names_a_scenario(scenario: str) -> None:
    with pytest.raises(ValueError, match="names a scenario"):
        ClientCredential(scenario, 1)
    with pytest.raises(ValueError, match="expires_at"):
        ClientCredential("mine", 0)
    with pytest.raises(ValueError, match="service token"):
        client_token_for("", ClientCredential("mine", 1))


def test_a_client_token_reports_to_its_scenario_and_creates_none(dispatcher_stack) -> None:
    """The deployment creates a scenario for a report with the service token, and none for one with a client token."""
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens="secret"))) as client:
            body = {"score": 1.0}
            response = await client.post("/reef/report", json=body, headers=client_headers(header="mine"))
            assert response.status == 404, await response.text()
            assert dispatcher.scenarios.list() == ()

            service = {"Authorization": "Bearer secret", "x-reef-scenario": "mine"}
            assert (await client.post("/reef/report", json=body, headers=service)).status == 200
            response = await client.post("/reef/report", json=body, headers=client_headers(header="mine"))
            assert response.status == 200
            response = await client.get("/reef/scenarios/mine/records", headers=client_headers())
            assert response.status == 200 and len((await response.json())["records"]) == 2
            assert (await client.delete("/reef/scenarios/mine", headers=client_headers())).status == 403

    asyncio.run(run())


def test_the_services_of_a_split_deployment_check_the_same_client_token(dispatcher_stack) -> None:
    def dispatcher(service: str):
        return dispatcher_stack.enter_context(
            assemble_dispatcher(
                InMemoryRepositoryBackend.factory(),
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
                components=frozenset({service}),
            ).start()
        )

    control = dispatcher("control")
    inference = build_inference_app(
        control.coordination, control.storage, FixedEngineClients(NullInferenceHandler()), tokens="secret"
    )

    async def run() -> None:
        async with TestClient(TestServer(inference)) as client:
            for path, headers, status in (
                # The token opens the route, and the scenario does not exist.
                ("/v1/chat/completions", client_headers(header="mine"), 404),
                ("/reef/scenarios/mine/v1/chat/completions", client_headers(), 404),
                ("/reef/scenarios/other/v1/chat/completions", client_headers(), 403),
                ("/reef/scenarios/mine/evaluation/v1/chat/completions", client_headers(), 403),
            ):
                body = {"model": "active", "messages": [{"role": "user", "content": "hi"}]}
                response = await client.post(path, json=body, headers=headers)
                assert response.status == status, (path, await response.text())
        async with TestClient(TestServer(create_data_app(dispatcher("data"), tokens="secret"))) as client:
            response = await client.get("/reef/namespaces/mine/data", headers=client_headers(header="mine"))
            assert response.status == 403

    asyncio.run(run())
