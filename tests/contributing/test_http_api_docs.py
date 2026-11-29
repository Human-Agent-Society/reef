"""The docs/reference/http-api*.rst pages match the routes of the code.

Each public route has one section headed ````METHOD /path```` with the same fields, and each such heading names a
route. The grid tables on these pages stay aligned: the docs site drops a short row's cell and reports nothing.
"""

from __future__ import annotations

import re
from contextlib import closing
from pathlib import Path

from reef.api.app import create_app
from reef.control.dispatcher import build_default_dispatcher
from reef.storage.sql.coordination import memory_coordination
from reef.storage.sql.sqlite import SQLiteScenarioStorage

REPOSITORY = Path(__file__).parents[2]
HTTP_API_PAGES = sorted((REPOSITORY / "docs" / "reference").glob("http-api*.rst"))

#: A section heading that names one endpoint, such as ``POST /reef/train``, and the underline below it.
ENDPOINT_HEADING = re.compile(r"^``(GET|POST|PUT|DELETE) (/[^`\s]*)``\n([-~^])\3+$", re.MULTILINE)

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
        build_default_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination())
    ) as dispatcher:
        # One process with every service: control's routes and the data service's routes.
        routes = documented_routes(create_app(dispatcher).router.routes())
    # External routing adds /readyz to the inference app (reef.api.routed_replica.add_replica_routing).
    assert 'app.router.add_get("/readyz", readiness)' in (REPOSITORY / "reef/api/routed_replica.py").read_text()
    routes.add(("GET", "/readyz"))
    endpoints = page_endpoints()
    assert sorted(routes - endpoints.keys()) == [], "routes without a section on a docs/reference/http-api page"
    assert sorted(endpoints.keys() - routes) == [], "sections that name no route"
    assert {endpoint: pages for endpoint, pages in endpoints.items() if len(pages) > 1} == {}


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
