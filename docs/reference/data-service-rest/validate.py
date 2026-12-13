"""Validate the proposed REST descriptions and their examples without starting a service.

Run from the repository root after installing Reef and validation-requirements.txt.
This checks the document format and example messages, not HTTP implementation behavior.
"""

from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import yaml
from jsonschema import Draft202012Validator, FormatChecker
from openapi_spec_validator import OpenAPIV31SpecValidator
from referencing import Registry
from referencing.jsonschema import DRAFT202012

from reef.api.contracts import QUEUES

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None

DIRECTORY = Path(__file__).resolve().parent


def nodes(value: JsonValue, pointer: str = "") -> Iterator[tuple[str, dict[str, JsonValue]]]:
    """Yield each object and its JSON Pointer, including objects in arrays."""
    if isinstance(value, dict):
        yield pointer, value
        for key, child in value.items():
            escaped = key.replace("~", "~0").replace("/", "~1")
            yield from nodes(child, f"{pointer}/{escaped}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from nodes(child, f"{pointer}/{index}")


def validate_documents(documents: dict[Path, dict[str, JsonValue]], registry: Registry) -> int:
    """Check every reference and example against its document's declared schema."""
    example_count = 0
    operation_ids: set[str] = set()
    operations: set[tuple[str, str]] = set()
    failures: list[str] = []
    for path, document in documents.items():
        uri = path.as_uri()
        resolver = registry.resolver(uri)
        if "openapi" in document:
            OpenAPIV31SpecValidator(document, base_uri=uri).validate()
            for route, item in cast(dict[str, dict[str, JsonValue]], document["paths"]).items():
                for method, operation in item.items():
                    if method not in {"get", "post", "put", "patch", "delete", "head", "options", "trace"}:
                        continue
                    operation_id = cast(dict[str, str], operation)["operationId"]
                    if operation_id in operation_ids or (method, route) in operations:
                        raise ValueError(f"Duplicate operation across descriptions: {method} {route} ({operation_id})")
                    operation_ids.add(operation_id)
                    operations.add((method, route))
        else:
            Draft202012Validator.check_schema(document)

        for pointer, node in nodes(document):
            reference = node.get("$ref")
            if isinstance(reference, str):
                resolver.lookup(reference)

            # Schema examples use an array. OpenAPI media types and parameters
            # use named Example Objects beside a schema instead.
            examples = node.get("examples")
            if isinstance(examples, list):
                schema_pointer = pointer
                values = examples
            elif isinstance(node.get("schema"), dict):
                schema_pointer = f"{pointer}/schema"
                values = [node["example"]] if "example" in node else []
                if isinstance(examples, dict):
                    for example in examples.values():
                        if not isinstance(example, dict):
                            raise ValueError(f"{path.name}{pointer}: expected an OpenAPI Example Object")
                        if "$ref" in example:
                            example = resolver.lookup(cast(str, example["$ref"])).contents
                        if "externalValue" in example:
                            raise ValueError(f"{path.name}{pointer}: examples must be available offline")
                        values.append(example["value"])
            else:
                continue

            validator = Draft202012Validator(
                {"$ref": f"{uri}#{schema_pointer}"}, registry=registry, format_checker=FormatChecker()
            )
            for index, value in enumerate(values):
                errors = list(validator.iter_errors(value))
                if errors:
                    detail = "; ".join(error.message for error in errors)
                    failures.append(f"{path.name}{pointer} example {index}: {detail}")
                example_count += 1
    if failures:
        raise ValueError("Invalid examples:\n" + "\n".join(failures))
    return example_count


def validate_messages(document: dict[str, JsonValue], registry: Registry) -> int:
    """Check the catalog and examples with the existing queue contracts and parsers."""
    expected = [
        {
            "queue": queue.name,
            "producers": list(queue.producers),
            "consumers": list(queue.consumers),
            "kinds": [
                {
                    "kind": kind.kind,
                    "payload": kind.payload.__name__,
                    "result": kind.result.__name__,
                    "progress": kind.progress.__name__,
                }
                for kind in queue.kinds
            ],
        }
        for queue in QUEUES
    ]
    if document.get("x-queue-contracts") != expected:
        raise ValueError("x-queue-contracts differs from reef.api.contracts.QUEUES")

    definitions = cast(dict[str, dict[str, JsonValue]], document["$defs"])
    kinds = [kind for queue in QUEUES for kind in queue.kinds]
    parsed_count = 0
    for schema_name, field in (
        ("TaskMessage", "payload"),
        ("ResultMessage", "result"),
        ("ProgressMessage", "progress"),
    ):
        schema_uri = f"{(DIRECTORY / 'messages.schema.json').as_uri()}#/$defs/{schema_name}"
        validator = Draft202012Validator({"$ref": schema_uri}, registry=registry)
        if validator.is_valid({"kind": "unknown_kind", field: {}}):
            raise ValueError(f"{schema_name} accepts an unknown kind")
        examples = cast(list[dict[str, JsonValue]], definitions[schema_name]["examples"])
        for example in examples:
            name = cast(str, example["kind"])
            matching = [kind for kind in kinds if kind.matches(name)]
            if len(matching) != 1:
                raise ValueError(f"{schema_name} example kind {name!r} has no unique registered contract")
            kind = matching[0]
            message = {"payload": kind.payload, "result": kind.result, "progress": kind.progress}[field]
            parsed = message.from_json(cast(dict, example[field])).to_json()
            if parsed != example[field]:
                raise ValueError(f"{schema_name} example for {name!r} is not a canonical serialized message")
            if validator.is_valid({"kind": name, field: "not an object"}):
                raise ValueError(f"{schema_name} accepts a non-object {field} for {name!r}")
            parsed_count += 1
        if schema_name == "TaskMessage":
            covered = {kind.kind for kind in kinds if any(kind.matches(cast(str, item["kind"])) for item in examples)}
            if covered != {kind.kind for kind in kinds}:
                raise ValueError("TaskMessage examples do not cover every registered kind family")

    documented_examples = re.findall(
        r"^\.\. code-block:: json\n\n((?:[ \t]+[^\n]*\n|\n)+)",
        (DIRECTORY / "messages.rst").read_text(),
        flags=re.MULTILINE,
    )
    examples = [
        example
        for name in ("TaskMessage", "ResultMessage", "ProgressMessage")
        for example in cast(list[JsonValue], definitions[name]["examples"])
    ]
    for block in documented_examples:
        if json.loads(textwrap.dedent(block)) not in examples:
            raise ValueError("messages.rst contains a JSON block absent from the validated message examples")
    if not documented_examples:
        raise ValueError("messages.rst contains no JSON examples")
    print(f"Matched {len(documented_examples)} documented message examples to the validated catalog.")
    return parsed_count


def main() -> None:
    """Load only the local specification files and fail on their first invalid contract."""
    documents = {}
    for name in ("openapi.yaml", "domain-openapi.yaml", "messages.schema.json"):
        path = DIRECTORY / name
        text = path.read_text()
        documents[path] = cast(
            dict[str, JsonValue], json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        )
    registry = Registry().with_resources(
        (path.as_uri(), DRAFT202012.create_resource(document)) for path, document in documents.items()
    )
    examples = validate_documents(documents, registry)
    parsed = validate_messages(documents[DIRECTORY / "messages.schema.json"], registry)
    walkthrough = re.findall(
        r"^\.\. code-block:: json\n\n((?:[ \t]+[^\n]*\n|\n)+)",
        (DIRECTORY / "walkthrough.rst").read_text(),
        flags=re.MULTILINE,
    )
    transport_examples: list[JsonValue] = []
    for _, node in nodes(documents[DIRECTORY / "openapi.yaml"]):
        values = node.get("examples")
        if isinstance(values, list):
            transport_examples.extend(values)
    if not walkthrough:
        raise ValueError("walkthrough.rst contains no JSON examples")
    for block in walkthrough:
        if json.loads(textwrap.dedent(block)) not in transport_examples:
            raise ValueError("walkthrough.rst contains a JSON block absent from the validated transport examples")
    print(f"Matched {len(walkthrough)} documented HTTP bodies to the validated transport examples.")
    print(f"Validated 2 OpenAPI documents, all references, {examples} examples, and {parsed} existing message parses.")
    print(f"Matched {len(QUEUES)} queues and {sum(len(queue.kinds) for queue in QUEUES)} kind families to source.")


if __name__ == "__main__":
    main()
