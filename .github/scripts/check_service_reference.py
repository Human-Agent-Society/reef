#!/usr/bin/env python3
"""Keep ``docs/reference/services.rst`` equal to the service and queue contracts that the code declares.

The page says, for each service, what it does, its HTTP routes, its stores, the queues it takes work from and adds
work to, what a recipe adds to it, and how it scales. For each work queue it lists the kinds of items and the fields
of their payload, result and progress messages. It is written from ``reef.api.contracts`` (``SERVICES`` and
``QUEUES``) and from the docstrings of the message types, so the page cannot differ from the code.

Run ``python .github/scripts/check_service_reference.py --write`` after you change a service or a queue contract.
Without ``--write``, the script fails when the page is stale.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
import types
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from reef.api.contracts import QUEUES, SERVICES, ServiceContract
from reef.core.messages import EmptyMessage, Message
from reef.storage.coordination.contracts import AnyWorkKind, QueueContract

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "reference" / "services.rst"
COMMAND = "python .github/scripts/check_service_reference.py --write"

#: A field line of a message docstring: ``- ``name``: text`` or ``name``: text.
FIELD_LINE = re.compile(r"^\s*(?:[-*]\s+)?``(?P<name>\w+)``\s*(?:\([^)]*\))?\s*[:—-]\s*(?P<text>.+)$")

TYPE_NAMES = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "NoneType": "null",
    "dict": "object",
    "Mapping": "object",
    "list": "list",
    "tuple": "list",
}


def type_name(annotation: Any) -> str:
    """A short JSON-minded name of a field's type, such as ``string or null`` or ``list of string``."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return " or ".join(type_name(argument) for argument in get_args(annotation))
    if origin in (list, tuple) or getattr(origin, "__name__", "") in ("Sequence",):
        arguments = [argument for argument in get_args(annotation) if argument is not Ellipsis]
        return f"list of {type_name(arguments[0])}" if arguments else "list"
    if origin is not None:
        return TYPE_NAMES.get(getattr(origin, "__name__", ""), "object")
    name = getattr(annotation, "__name__", str(annotation))
    if isinstance(annotation, type) and issubclass(annotation, Message):
        return "object"
    return TYPE_NAMES.get(name, "object" if isinstance(annotation, type) else name)


def field_texts(message: type[Message]) -> dict[str, str]:
    """The text of each field that the message's docstring describes, by field name."""
    texts = {}
    for line in (message.__doc__ or "").splitlines():
        match = FIELD_LINE.match(line)
        if match:
            texts.setdefault(match["name"], match["text"].strip())
    return texts


def message_rows(message: type[Message]) -> list[str]:
    """The rows of a message's fields, or one line that says the object is empty."""
    if message is EmptyMessage or not dataclasses.is_dataclass(message):
        return ["   An empty object, ``{}``."]
    hints = get_type_hints(message)
    texts = field_texts(message)
    rows = []
    for item in dataclasses.fields(message):
        text = texts.get(item.name, "")
        rows.append(f"   ``{item.name}`` : {type_name(hints[item.name])}\n       {text}".rstrip())
    return rows or ["   An empty object, ``{}``."]


def first_paragraph(message: type[Message]) -> str:
    """The first paragraph of a message's docstring, on one line."""
    return " ".join((message.__doc__ or "").strip().split("\n\n")[0].split())


def kind_section(kind: AnyWorkKind) -> list[str]:
    """The text of one kind of item: its summary and its messages."""
    lines = [f"``{kind.kind}``", "   " + kind.summary, ""]
    for label, message in (("Payload", kind.payload), ("Result", kind.result), ("Progress entry", kind.progress)):
        if label == "Progress entry" and message is EmptyMessage:
            continue
        lines.append(f"   **{label}** (``{message.__name__}``)")
        lines.append("")
        lines.append(".. container:: config")
        lines.append("")
        lines.extend(message_rows(message))
        lines.append("")
    return lines


def queue_section(queue: QueueContract) -> list[str]:
    """The section of one queue."""
    lines = [f"``{queue.name}``", "~" * (len(queue.name) + 4), "", queue.summary, ""]
    lines.append(f"- **Added by:** {', '.join(f'`{name}`_' for name in queue.producers)}")
    lines.append(f"- **Run by:** {', '.join(f'`{name}`_' for name in queue.consumers)}")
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
        "A Reef deployment runs seven services. ``reef serve`` runs all of them in one process, and "
        "``reef serve --service NAME`` runs one (`Run the services in separate processes "
        "<../user-guide/split-services.rst>`__). The services never call each other. They share one store, and a "
        "service asks another for work by adding an item to a work queue in that store. The other service runs the "
        "item and stores a result.",
        "",
        "This page is generated from ``reef/api/contracts.py`` (``" + COMMAND + "``). Each queue's messages are "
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


def missing_texts() -> list[str]:
    """The message fields that no docstring line describes, as ``Message.field``."""
    missing = []
    for queue in QUEUES:
        for kind in queue.kinds:
            for message in (kind.payload, kind.result, kind.progress):
                if message is EmptyMessage or not dataclasses.is_dataclass(message):
                    continue
                texts = field_texts(message)
                missing.extend(f"{message.__name__}.{item.name}" for item in dataclasses.fields(message) if item.name not in texts)
    return sorted(set(missing))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the page from the contracts")
    page = render()
    if parser.parse_args().write:
        PAGE.write_text(page, encoding="utf-8")
    elif not PAGE.exists() or PAGE.read_text(encoding="utf-8") != page:
        print(f"{PAGE.relative_to(ROOT)} is stale; run: {COMMAND}", file=sys.stderr)
        return 1
    missing = missing_texts()
    for name in missing:
        print(f"no docstring line describes the field {name}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
