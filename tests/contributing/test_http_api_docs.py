"""The docs/reference/http-api*.rst pages match the routes of the code.

Each public route has one section that opens with an endpoint block, ``.. container:: endpoint`` holding
````METHOD /path````, under a readable title; every section has the same fields, and each endpoint block names a
route. Its ``**Served by:**`` names the services whose app answers the route in a split deployment. The grid tables on these pages stay aligned: the docs site drops a short row's cell and reports nothing.
"""

from __future__ import annotations

import re
from contextlib import closing
from pathlib import Path

import pytest
from aiohttp import web

from tests.support.inference_app import build_inference_app
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes.harness import register_harness_routes
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness_imports import QueuedImports
from reef.core.http.public import ROUTES
from reef.core.http.routes import Route, check_routes
from reef.data.app import create_data_app
from reef.inference.api.service import INFERENCE_PATHS
from reef.inference.contracts import FixedEngineClients
from reef.inference.null import NullInferenceHandler
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

REPOSITORY = Path(__file__).parents[2]
HTTP_API_PAGES = sorted((REPOSITORY / "docs" / "reference").glob("http-api*.rst"))

#: The endpoint block that opens a section under its title, and the route that it names, such as ``POST /reef/train``.
ENDPOINT_HEADING = re.compile(r"^\.\. container:: endpoint\n\n   ``(GET|POST|PUT|DELETE) (/[^`\s]*)``$", re.MULTILINE)

#: The fields of every endpoint section, in this order.
ENDPOINT_FIELDS = ("**Served by:**", "**Request:**", "**Response:**")

#: A path parameter whose pattern is a list of literal choices, such as ``{transfer:imports|exports}``.
LITERAL_CHOICES = re.compile(r"\(\?P<(\w+)>([\w/-]+(?:\|[\w/-]+)*)\)")


def documented_routes(app_routes) -> set[tuple[str, str]]:
    """Each (method, path) of ``app_routes`` as the docs write it: a parameter of literal choices becomes one path
    per choice, and any other parameter is ``{name}``."""
    documented: set[tuple[str, str]] = set()
    for route in app_routes:
        if route.method == "HEAD" or route.resource is None:
            continue
        paths = [route.resource.canonical]
        pattern = route.resource.get_info().get("pattern")
        if pattern is not None:
            for name, choices in LITERAL_CHOICES.findall(pattern.pattern):
                paths = [path.replace(f"{{{name}}}", choice) for path in paths for choice in choices.split("|")]
        documented.update((route.method, path) for path in paths)
    return documented


def page_endpoints() -> dict[tuple[str, str], list[str]]:
    """The pages that head a section with each endpoint."""
    endpoints: dict[tuple[str, str], list[str]] = {}
    for page in HTTP_API_PAGES:
        for match in ENDPOINT_HEADING.finditer(page.read_text(encoding="utf-8")):
            endpoints.setdefault((match[1], match[2]), []).append(page.name)
    return endpoints


def test_every_route_has_one_section_and_every_section_names_a_route() -> None:
    with closing(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ) as dispatcher:
        # One process with every service: control's routes and the data service's routes.
        routes = documented_routes(create_app(dispatcher).router.routes())
    # External routing adds /readyz to the inference app (reef.inference.api.routed.add_replica_routing).
    assert ROUTES["inference.get_readiness"].path == "/readyz"
    routes.add(("GET", "/readyz"))
    declared = {(route.method, path) for route in ROUTES.values() for path in route.paths()}
    assert routes == declared | {("POST", path) for path in INFERENCE_PATHS}
    endpoints = page_endpoints()
    assert sorted(routes - endpoints.keys()) == [], "routes without a section on a docs/reference/http-api page"
    assert sorted(endpoints.keys() - routes) == [], "sections that name no route"
    assert {endpoint: pages for endpoint, pages in endpoints.items() if len(pages) > 1} == {}


#: A section's ``**Served by:**`` paragraph, in its endpoint block, and the services that it links to.
SERVED_BY = re.compile(r"^ *\*\*Served by:\*\*(.*?)(?:\n\n|\Z)", re.MULTILINE | re.DOTALL)
SERVICE_LINK = re.compile(r"services\.rst#(\w+)")


def test_each_section_names_the_split_services_that_answer_its_route(dispatcher_stack) -> None:
    def dispatcher(service: str) -> Dispatcher:
        # Each dispatcher closes its own stores.
        return dispatcher_stack.enter_context(
            assemble_dispatcher(
                InMemoryRepositoryBackend.factory(),
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
                components=frozenset({service}),
            ).start()
        )

    with closing(dispatcher("control")) as control, closing(dispatcher("data")) as data:
        # The harness app (``create_harness_app``) needs a harness recipe; it registers these routes alone.
        harness = web.Application()
        register_harness_routes(
            harness, request_handling=RequestHandling(data), imports=QueuedImports(data.coordination.work_queue)
        )
        apps = {
            "control": create_app(control),
            "data": create_data_app(data),
            "inference": build_inference_app(
                control.coordination,
                control.record_storage,
                FixedEngineClients(NullInferenceHandler()),
                tokens=None,
            ),
            "harness": harness,
        }
        answered = {service: documented_routes(app.router.routes()) for service, app in apps.items()}
    for page in HTTP_API_PAGES:
        source = page.read_text(encoding="utf-8")
        headings = list(ENDPOINT_HEADING.finditer(source))
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(source)
            served_by = SERVED_BY.search(source, heading.end(), end)
            route = (heading[1], heading[2])
            # Every service answers /healthz; only external routing adds /readyz.
            if served_by is None or route in {("GET", "/healthz"), ("GET", "/readyz")}:
                continue
            named = set(SERVICE_LINK.findall(served_by[1]))
            expected = {service for service, routes in answered.items() if route in routes}
            assert named == expected, f"docs/reference/{page.name}: {route} is answered by {sorted(expected)}"


def test_every_endpoint_section_has_the_same_fields() -> None:
    for page in HTTP_API_PAGES:
        source = page.read_text(encoding="utf-8")
        headings = list(ENDPOINT_HEADING.finditer(source))
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(source)
            section = source[heading.end() : end]
            positions = [section.find(field) for field in ENDPOINT_FIELDS]
            where = f"docs/reference/{page.name}: {heading[1]} {heading[2]}"
            assert -1 not in positions, f"{where} lacks one of {ENDPOINT_FIELDS}"
            assert positions == sorted(positions), f"{where} does not give {ENDPOINT_FIELDS} in this order"


def grid_tables(lines: list[str]) -> list[tuple[int, list[str]]]:
    """Each run of consecutive grid table lines (the ones starting with + or |) with its first line number."""
    tables: list[tuple[int, list[str]]] = []
    block: list[str] = []
    start = 0
    for number, line in enumerate(lines, 1):
        if line.startswith(("+", "|")):
            if not block:
                start = number
            block.append(line)
        elif block:
            tables.append((start, block))
            block = []
    if block:
        tables.append((start, block))
    return tables


def test_every_grid_table_line_has_its_bars_in_the_same_columns() -> None:
    for page in HTTP_API_PAGES:
        for start, block in grid_tables(page.read_text(encoding="utf-8").splitlines()):
            columns = [index for index, char in enumerate(block[0]) if char == "+"]
            assert len(columns) >= 2, f"docs/reference/{page.name}:{start} does not open a grid table"
            for offset, line in enumerate(block):
                where = f"docs/reference/{page.name}:{start + offset}"
                assert len(line) == len(
                    block[0]
                ), f"{where} is {len(line)} characters wide; the table is {len(block[0])}"
                assert all(line[column] in "+|" for column in columns), f"{where} has a bar off the table's columns"


def test_literal_alternatives_cannot_hide_duplicate_operations() -> None:
    transfer = Route("POST", "/transfers/{kind:imports|exports}")
    assert transfer.paths() == ("/transfers/imports", "/transfers/exports")
    with pytest.raises(ValueError, match="duplicate route"):
        check_routes((transfer, Route("POST", "/transfers/imports")))
    with pytest.raises(ValueError, match="invalid path parameter"):
        Route("GET", "/items/{id}suffix")
