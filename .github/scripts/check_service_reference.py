#!/usr/bin/env python3
"""Keep ``docs/reference/services.rst`` equal to the service and queue contracts that the code declares.

The page says, for each service, what it does, its HTTP routes, its stores, the queues it takes work from and adds
work to, what a recipe adds to it, and how it scales. For each work queue it lists the kinds of items and the fields
of their payload, result and progress messages. It uses ``reef.deploy.server.service_contracts.SERVICES``, ``reef.core.work.catalog.QUEUES``
and the docstrings of the message types.

Run ``python .github/scripts/check_service_reference.py --write`` after you change a service or a queue contract.
The docs site reads http-routes.json to check public endpoints. Without ``--write`` the script checks both files.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

from reef.core.http.public import ROUTES
from reef.core.messages import EmptyMessage, Message, message_field_specs
from reef.core.work.catalog import QUEUES
from reef.core.work.queue import AnyWorkKind, QueueContract
from reef.deploy.server.service_contracts import SERVICES, ServiceContract
from reef.execution.workers import SERVICE_NAMES

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "reference" / "services.rst"
HTTP_ROUTES = PAGE.with_name("http-routes.json")
COMMAND = "python .github/scripts/check_service_reference.py --write"

#: A key line of the ``JSON keys:`` block of a message docstring: ``- ``key`` (type): text``.
KEY_LINE = re.compile(r"^- ``(?P<key>[^`]+)`` \((?P<type>.+?)\): (?P<text>.+)$")


def json_keys(message: type[Message]) -> list[tuple[str, str, str]]:
    """The (key, type, text) of each declared ``message_field`` or ``JSON keys:`` docstring item.

    When every declared field carries ``doc_type`` and ``description``, those declarations drive the reference.
    Otherwise the ``JSON keys:`` docstring block is parsed, continuing lines indented more than ``-``.
    """
    specs = message_field_specs(message)
    if specs and all(spec.doc_type and spec.description for spec in specs):
        return [(spec.json_key, spec.doc_type, spec.description) for spec in specs]
    lines = inspect.cleandoc(message.__doc__ or "").splitlines()
    if "JSON keys:" not in lines:
        return []
    keys: list[tuple[str, str, str]] = []
    for line in lines[lines.index("JSON keys:") + 1 :]:
        match = KEY_LINE.match(line)
        if match:
            keys.append((match["key"], match["type"], match["text"].strip()))
        elif line.startswith("  ") and keys:
            key, kind, text = keys[-1]
            keys[-1] = (key, kind, f"{text} {line.strip()}")
        elif line.strip() and keys:
            break
    return keys


def message_rows(message: type[Message]) -> list[str]:
    """The rows of a message's JSON keys, for a ``config`` container."""
    return [f"   ``{key}`` : {kind}\n       {text}" for key, kind, text in json_keys(message)]


def kind_section(kind: AnyWorkKind) -> list[str]:
    """The subsection of one kind of item: its summary and the keys of its messages."""
    title = f"``{kind.kind}`` items"
    lines = [title, "^" * len(title), "", kind.summary, ""]
    for label, message in (("Payload", kind.payload), ("Result", kind.result), ("Progress entry", kind.progress)):
        if label == "Progress entry" and message is EmptyMessage:
            continue
        if message is EmptyMessage:
            lines += [f"**{label}**: an empty object, ``{{}}``.", ""]
            continue
        lines += [f"**{label}**", "", ".. container:: config", ""]
        lines.extend(message_rows(message))
        lines.append("")
    return lines


def service_links(names: tuple[str, ...]) -> str:
    """Links to the sections of the services among ``names``, the names of a queue contract."""
    return ", ".join(f"`{name}`_" for name in names if name in SERVICE_NAMES)


def queue_section(queue: QueueContract) -> list[str]:
    """The section of one queue."""
    lines = [f"``{queue.name}``", "~" * (len(queue.name) + 4), "", queue.summary, ""]
    lines.append(f"- **Added by:** {service_links(queue.producers)}")
    lines.append(f"- **Run by:** {service_links(queue.consumers)}")
    lines.append("")
    for kind in queue.kinds:
        lines.extend(kind_section(kind))
    if queue.metadata:
        lines.append("Metadata keys:")
        lines.append("")
        lines.extend(f"- ``{key}``: {text}" for key, text in queue.metadata.items())
        lines.append("")
    return lines


def queue_links(queues: tuple[QueueContract, ...]) -> str:
    """Links to the sections of ``queues``, or ``none``."""
    return ", ".join(f"`{queue.name}`_" for queue in queues) or "none"


def service_section(service: ServiceContract) -> list[str]:
    """The section of one service, in the same form for every service."""
    title = service.name
    lines = [title, "~" * len(title), "", service.summary, ""]
    lines.append(f"- **HTTP:** {service.http}")
    lines.append(f"- **Takes work from:** {queue_links(service.takes(QUEUES))}")
    lines.append(f"- **Adds work to:** {queue_links(service.adds(QUEUES))}")
    lines.append("- **Stores:**")
    lines.append("")
    lines.extend(f"  - {store}" for store in service.stores)
    lines.append("")
    lines.append(f"- **What a recipe adds:** {service.recipe or 'Nothing.'}")
    lines.append(f"- **Control lease:** {service.lease}")
    lines.append(f"- **Scaling:** {service.scaling}")
    lines.append("")
    return lines


def render() -> str:
    """The services reference page."""
    lines = [
        "Services",
        "========",
        "",
        (
            "A Reef deployment runs six services. ``reef serve`` runs all of them in one process, and "
            "``reef serve --service NAME`` runs one (`Split the services "
            "<../user-guide/production.rst#split-the-services>`__). A service asks another for work by adding an item "
            "to a queue. The other service runs the item and stores a result. Services use SQL directly by default. "
            "Split deployments can try the `internal domain APIs "
            "<data-service-rest/overview.rst#running-the-domain-apis>`__ on the data service."
        ),
        "",
        ".. figure:: ../assets/services-light.svg",
        (
            "   :alt: The six services around the shared store and the queues between them. Clients call inference, "
            "which forwards each call to the engine and appends its record. Control runs the recipe rounds, commits "
            "versions and adds the work of the other services to their queues. Training and evaluation take work from "
            "their queues. Data and harness answer their routes and ask control to commit."
        ),
        "",
        (
            "``reef serve`` also starts processes that are not services: a local inference engine and the processes "
            "of a training backend. They have no contract here."
        ),
        "",
        "This page is generated from ``reef/deploy/server/service_contracts.py`` and ``reef/core/work/catalog.py`` (``"
        + COMMAND
        + "``). Each queue's messages are "
        "typed in the code (``reef.core.messages``), so a producer and a reader of a queue use the same fields.",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 14 46 20 20",
        "",
        "   * - Service",
        "     - What it does",
        "     - Takes work from",
        "     - Adds work to",
    ]
    for service in SERVICES:
        lines.append(f"   * - `{service.name}`_")
        lines.append(f"     - {service.summary}")
        lines.append(f"     - {queue_links(service.takes(QUEUES))}")
        lines.append(f"     - {queue_links(service.adds(QUEUES))}")
    lines += ["", "The services", "------------", ""]
    for service in SERVICES:
        lines.extend(service_section(service))
    lines += ["Work queues", "-----------", ""]
    lines.append(
        "Each queue has kinds of items. A kind written as ``name:{placeholder}`` is a family of kinds, one for each "
        "value. An item's payload is what its producer asks for, and its result is what the worker stores when it "
        "finishes."
    )
    lines.append("")
    for queue in QUEUES:
        lines.extend(queue_section(queue))
    return "\n".join(lines).rstrip() + "\n"


def undocumented() -> list[str]:
    """The message types of ``QUEUES`` whose docstring has no ``JSON keys:`` block with at least one key."""
    messages = {
        message
        for queue in QUEUES
        for kind in queue.kinds
        for message in (kind.payload, kind.result, kind.progress)
        if message is not EmptyMessage
    }
    return sorted(f"{message.__module__}.{message.__name__}" for message in messages if not json_keys(message))


def http_routes() -> str:
    """List every Reef-owned operation in the notation used by the HTTP documentation, with who may call it and the
    credentials other than a service token that open it."""
    endpoints = [
        {
            "operation": name,
            "method": route.method,
            "path": path,
            "access": route.access,
            "credentials": sorted(route.credentials),
        }
        for name, route in ROUTES.items()
        for path in route.paths()
    ]
    return json.dumps(endpoints, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the page from the contracts")
    write = parser.parse_args().write
    for path, content in ((PAGE, render()), (HTTP_ROUTES, http_routes())):
        if write:
            path.write_text(content, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != content:
            print(f"{path.relative_to(ROOT)} is stale; run: {COMMAND}", file=sys.stderr)
            return 1
    missing = undocumented()
    for name in missing:
        print(f"{name} has no 'JSON keys:' block in its docstring", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
