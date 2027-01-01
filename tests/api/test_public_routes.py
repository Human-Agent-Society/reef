"""The table of public routes (``reef.core.http.public.ROUTES``): each route that a service registers is in it, and
its access, credentials and target are what authentication reads."""

from __future__ import annotations

import re
from collections.abc import Iterable

import pytest
from aiohttp import web
from hypothesis import example, given
from hypothesis import strategies as st
from reef_client.provider_protocol import MODEL_CALL_ROUTES

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.harness import register_harness_routes
from reef.control.assembly import assemble_dispatcher
from reef.control.operations.harness_imports import QueuedImports
from reef.core.http.auth import (
    EVALUATION_ROUTES,
    PAGE_ROUTES,
    REGISTERED_ROUTES,
    ROUND_MODEL_ROUTES,
    ROUND_ROUTES,
    SIGNED_DOWNLOADS,
    Caller,
    RequestAuthorizer,
)
from reef.core.http.public import ROUTES
from reef.core.http.routes import PARAMETER, PublicRoute, RouteTarget
from reef.core.http.web import add_public_route
from reef.core.http.wire import scenario_header
from reef.data.app import create_data_app
from reef.inference.api.service import INFERENCE_PATHS
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.null import NullInferenceHandler
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app

#: Each public route by its method and its template as the aiohttp router writes it: each parameter is ``{name}``.
BY_TEMPLATE = {(route.method, PARAMETER.sub(r"{\1}", route.path)): name for name, route in ROUTES.items()}


def registered_operations(routes: Iterable[web.AbstractRoute]) -> set[str]:
    """The operation of each registered route; a HEAD route is the operation of its GET. Fail for a route that is
    not in the table."""
    operations = set()
    for route in routes:
        assert route.resource is not None
        method = "GET" if route.method == "HEAD" else route.method
        key = (method, route.resource.canonical)
        assert key in BY_TEMPLATE, f"{key} is registered but is not a public route"
        operations.add(BY_TEMPLATE[key])
    return operations


@pytest.mark.integration
def test_each_service_registers_the_documented_operations_and_model_and_download_routes(dispatcher_stack) -> None:
    def dispatcher(*services: str):
        # Without services, the dispatcher runs every service in one process.
        selection = {"components": frozenset(services)} if services else {}
        return dispatcher_stack.enter_context(
            assemble_dispatcher(
                InMemoryRepositoryBackend.factory(),
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
                **selection,
            ).start()
        )

    every, control, data = dispatcher(), dispatcher("control"), dispatcher("data")
    harness = web.Application()
    register_harness_routes(
        harness, request_handling=RequestHandling(data), imports=QueuedImports(data.coordination.work_queue)
    )
    apps = (
        create_app(every),
        create_app(control),
        create_data_app(data),
        build_inference_app(
            control.coordination, control.storage, FixedEngineClients(NullInferenceHandler()), tokens=None
        ),
        harness,
    )
    served = set().union(*(registered_operations(app.router.routes()) for app in apps))
    # External routing adds /readyz to the inference app (reef.inference.api.routed.add_replica_routing).
    assert set(ROUTES) - served == {"inference.get_readiness"}

    assert (*MODEL_CALL_ROUTES, "/v1/messages/count_tokens") == INFERENCE_PATHS
    assert all(ROUTES[name].scenario_header for name, route in ROUTES.items() if route.path in INFERENCE_PATHS)
    signed = apps[2][SIGNED_DOWNLOADS]
    expected = {
        PARAMETER.sub(r"{\1}", route.path) for route in ROUTES.values() if "signed_download" in route.credentials
    }
    assert (
        signed
        == expected
        == {
            "/reef/namespaces/{owner}/data/{item_id}/archive",
            "/reef/scenarios/{scenario}/artifacts/{artifact_id}/files",
        }
    )
    assert len(BY_TEMPLATE) == len(ROUTES)
    inference = registered_operations(apps[3].router.routes())
    assert {ROUTES[op].path for op in inference} >= set(INFERENCE_PATHS)
    downloads = {
        route.resource.canonical
        for route in apps[2].router.routes()
        if route.method == "GET" and route.resource is not None
    }
    assert signed <= downloads


def opened(pattern: re.Pattern[str], value: str) -> set[str]:
    """Resolve a concrete example of each route template."""
    return {
        name
        for name, route in ROUTES.items()
        if any(pattern.match(re.sub(r"\{\w+\}", value, path)) for path in route.paths())
    }


@pytest.mark.property
@given(st.integers(1, 999999999).map(str))
@example("1")
def test_concrete_numeric_parameters_preserve_every_scoped_route_group(value) -> None:
    assert opened(PAGE_ROUTES, value) == {"system.get_artifact_page", "system.get_request_page"}
    assert opened(EVALUATION_ROUTES, value) == {
        "inference.post_evaluation",
        "inference.post_component_evaluation",
        "inference.post_artifact_evaluation",
        "inference.post_artifact_evaluation_attempt",
    }
    assert opened(ROUND_MODEL_ROUTES, value) == {"inference.post_evaluation", "inference.post_named_model"}
    assert opened(ROUND_ROUTES, value) == {name for name in ROUTES if name.startswith("recipe_rounds.")}
    # The patterns read raw paths: an escaped "/" stays in its segment, and a step is one to nine digits.
    assert EVALUATION_ROUTES.match("/reef/scenarios/team%2Fagent/evaluation/v1/messages")
    assert not EVALUATION_ROUTES.match("/reef/scenarios/team/agent/evaluation/v1/messages")
    assert PAGE_ROUTES.match("/reef/harness/artifacts/12/page")
    assert not PAGE_ROUTES.match("/reef/harness/artifacts/1234567890/page")


@pytest.mark.property
@given(st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12), st.text("xyzab", min_size=1, max_size=8))
@example("math", "team")
def test_path_header_and_query_targets_remain_independent_across_public_operations(scenario, owner) -> None:
    hold = ROUTES["data.put_hold"]
    path = {"owner": owner, "scenario": scenario, "sets": "benchmarks", "name": "b"}
    assert hold.target(path, {"x-reef-scenario": "other"}, {}) == RouteTarget(scenario, owner)
    # The {owner} of a round's state names no namespace.
    state = ROUTES["recipe_rounds.get_state"]
    assert state.target({"scenario": scenario, "owner": "src", "key": "k"}, {}, {}) == RouteTarget(scenario, None)
    train = ROUTES["records.post_train"]
    assert train.target({}, {"X-Reef-Scenario": f" {scenario} "}, {}) == RouteTarget(scenario, None)
    two_headers = {"x-reef-scenario": "a", "X-Reef-Scenario": "b"}
    assert (
        train.target({}, two_headers, {}) == RouteTarget(scenario_header(two_headers), None) == RouteTarget("b", None)
    )
    assert train.target({}, {}, {"scenario": scenario}) == RouteTarget(None, None)
    # A page reads the query's scenario when the header is absent, as the page itself does.
    from reef.control.api.routes.system import page_headers

    page = ROUTES["system.get_request_page"]
    assert page.target({"record_id": "r"}, {}, {"scenario": scenario}) == RouteTarget(scenario, None)
    assert page.target({"record_id": "r"}, {"x-reef-scenario": "a"}, {"scenario": "b"}) == RouteTarget("a", None)
    mixed_headers = [("x-reef-scenario", "a"), ("X-Reef-Scenario", "b"), ("x-reef-scenario", "c")]
    from multidict import MultiDict

    multi = MultiDict(mixed_headers)
    assert (
        page.target({"record_id": "r"}, multi, {"scenario": "q"})
        == RouteTarget(scenario_header(page_headers(multi, {"scenario": "q"})), None)
        == RouteTarget("c", None)
    )
    assert ROUTES["system.get_status"].target({}, {"x-reef-scenario": scenario}, {}) == RouteTarget(None, None)
    with pytest.raises(KeyError):
        hold.target({"owner": owner}, {}, {})


@pytest.mark.property
@pytest.mark.parametrize(
    ("method", "path", "fields", "message"),
    [
        ("GET", "/healthz", {"access": "admin"}, "access"),
        ("GET", "/s/{scenario}", {"access": "read", "credentials": frozenset({"token"})}, "credentials"),
        ("GET", "/s/{scenario}", {"access": "read", "credentials": {"round_token"}}, "credentials"),
        ("GET", "/healthz", {"access": "public", "credentials": frozenset({"page_key"})}, "public"),
        ("POST", "/p", {"access": "read", "credentials": frozenset({"page_key"}), "scenario_header": True}, "GET"),
        ("GET", "/s/{scenario}", {"access": "use", "credentials": frozenset({"evaluation_token"})}, "POST"),
        ("POST", "/s/{name}", {"access": "use", "credentials": frozenset({"round_token"})}, "scenario"),
        ("GET", "/p", {"access": "read", "credentials": frozenset({"page_key"})}, "header"),
        ("GET", "/p", {"access": "read", "credentials": frozenset({"client_token"})}, "scenario"),
        ("POST", "/s/{scenario}", {"access": "use", "scenario_header": True}, "path"),
        ("GET", "/reef/namespaces/{owner}/data", {"access": "read", "scenario_header": True}, "path"),
    ],
)
def test_a_public_route_refuses_access_values_that_do_not_hold_together(
    method: str, path: str, fields: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        PublicRoute(method, path, **fields)
    # The same bad combination must fail when a route also carries a path matcher.
    patterned = path.replace("{scenario}", "{scenario:[a-z]+}") + "/{id:[0-9]+}"
    with pytest.raises(ValueError, match=message):
        PublicRoute(method, patterned, **fields)


@pytest.mark.property
def test_a_route_target_names_a_scenario_and_an_owner_or_none() -> None:
    from itertools import product

    valid = (None, "a", "team")
    values = (*valid, "", False, 1)
    for scenario, owner in product(values, repeat=2):
        if scenario in valid and owner in valid:
            target = RouteTarget(scenario, owner)
            assert (target.scenario, target.owner) == (scenario, owner)
        else:
            with pytest.raises(ValueError):
                RouteTarget(scenario, owner)


@pytest.mark.integration
def test_add_public_route_registers_head_only_when_enabled() -> None:
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer

    app = web.Application()

    async def ok(request: web.Request) -> web.Response:
        del request
        return web.Response(text="ok")

    with_head = add_public_route(app, "data.get_archive", ok, head=True)
    without_head = add_public_route(app, "scenario_files.get_files", ok, head=False)
    assert with_head.resource is not None and without_head.resource is not None
    assert app[REGISTERED_ROUTES][with_head.resource] == {
        "GET": ROUTES["data.get_archive"],
        "HEAD": ROUTES["data.get_archive"],
    }
    assert app[REGISTERED_ROUTES][without_head.resource] == {
        "GET": ROUTES["scenario_files.get_files"],
    }

    async def request() -> None:
        async with TestClient(TestServer(app)) as client:
            for path, head_status in (
                ("/reef/namespaces/team/data/abc/archive", 200),
                ("/reef/scenarios/math/artifacts/abc/files", 405),
            ):
                response = await client.get(path)
                assert response.status == 200 and await response.text() == "ok"
                head = await client.head(path)
                assert head.status == head_status and await head.read() == b""

    asyncio.run(request())


@pytest.mark.integration
def test_control_and_data_authorizers_receive_only_the_target_of_the_current_request(dispatcher_stack) -> None:
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer

    from reef.core.errors import RequestStatusError

    calls: list[tuple[PublicRoute | None, RouteTarget]] = []

    class DenyingAuthorizer(RequestAuthorizer):
        async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
            calls.append((route, target))
            raise RequestStatusError("denied by policy", code="forbidden", status=403)

    control = dispatcher_stack.enter_context(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            components=frozenset({"control"}),
        ).start()
    )
    data = dispatcher_stack.enter_context(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            components=frozenset({"data"}),
        ).start()
    )
    authorizer = DenyingAuthorizer()

    async def run() -> None:
        async with TestClient(TestServer(create_app(control, authorizer=authorizer))) as client:
            assert (await client.get("/healthz")).status == 200
            response = await client.get("/reef/scenarios")
            assert response.status == 403
            assert (await response.json())["error"]["code"] == "forbidden"
        async with TestClient(TestServer(create_data_app(data, authorizer=authorizer))) as client:
            assert (await client.get("/healthz")).status == 200
            for owner in ("team", "second", "team"):
                response = await client.get(f"/reef/namespaces/{owner}/data")
                assert response.status == 403
                assert (await response.json())["error"]["code"] == "forbidden"
                assert (await client.get("/healthz")).status == 200

    asyncio.run(run())
    assert calls == [
        (ROUTES["scenarios.get_scenarios"], RouteTarget(None, None)),
        *((ROUTES["data.get_query"], RouteTarget(None, owner)) for owner in ("team", "second", "team")),
    ]
