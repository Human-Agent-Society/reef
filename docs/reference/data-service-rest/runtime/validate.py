"""Check the business REST contracts, local references, examples and source mappings.

Run this file directly, or run the parent validate.py to include the earlier design.
The source checks use isolated in-memory SQLite admission, not a running HTTP server.
Network behavior, authorization and transaction races remain integration-test concerns.
"""

from __future__ import annotations

import importlib.util
import json
import re
import textwrap
from contextlib import closing
from pathlib import Path
from typing import cast

import yaml
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry
from referencing.jsonschema import DRAFT202012

from reef.core.values import JsonValue
from reef.data.tasks import read_tasks, submit_task
from reef.protocol.catalog import CONTRACTS, DATA_ROUTES
from reef.protocol.http.data import response_schemas, work_item
from reef.protocol.http.records import record_from_json
from reef.protocol.http.resources import RESOURCES
from reef.protocol.inference import SERVING_QUEUE
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

DIRECTORY = Path(__file__).resolve().parent


def schema_validator(path: Path, name: str, registry: Registry) -> Draft202012Validator:
    """Resolve one named schema through the same offline registry as the OpenAPI checks."""
    return Draft202012Validator(
        {"$ref": f"{path.as_uri()}#/components/schemas/{name}"},
        registry=registry,
        format_checker=FormatChecker(),
    )


def validate_runtime(documents: dict[Path, dict[str, JsonValue]], registry: Registry) -> tuple[int, int]:
    """Check collection coverage, actual admission, response decoding and important limits."""
    schemas = cast(dict, documents[DIRECTORY / "common.yaml"]["components"])["schemas"]
    for name, expected in response_schemas().items():
        actual = {key: value for key, value in schemas[name].items() if key != "description"}
        if actual != expected:
            raise ValueError(f"Common OpenAPI schema differs from Data: {name}")
    documented = {
        (method.upper(), path)
        for source, document in documents.items()
        if source.parent == DIRECTORY
        for path, item in cast(dict, document.get("paths", {})).items()
        for method in item
        if method in {"get", "post", "put", "delete", "patch", "options", "head", "trace"}
    }
    registered = {(route.method, route.path) for route, _, _ in DATA_ROUTES}
    if documented != registered:
        raise ValueError(f"Runtime routes differ from Data operations: {sorted(documented ^ registered)}")
    resources = {resource.path: (name, resource) for name, resource in RESOURCES.items()}
    covered: set[str] = set()
    example_count = 0
    probe_count = 0
    for path, document in documents.items():
        if path.parent != DIRECTORY or "x-reef-resource" not in document:
            continue
        collection = cast(str, document["x-reef-resource"])
        if collection not in resources or collection in covered:
            raise ValueError(f"{path.name}: unknown or duplicate business collection {collection}")
        covered.add(collection)
        name, resource = resources[collection]
        schemas = cast(dict, document["components"])["schemas"]
        paths = cast(dict, document["paths"])
        root = "/internal/v1" + collection
        for route in (root, root + "/claim", root + "/{" + resource.id_field + "}"):
            if route not in paths:
                raise ValueError(f"{path.name}: missing registered resource route {route}")
        submit = schema_validator(path, "Submit", registry)
        response = schema_validator(path, "Resource", registry)
        batch_response = schema_validator(path, "BatchResponse", registry)
        for example in schemas["Submit"]["examples"]:
            submit.validate(example)
            role = CONTRACTS[name].producers[0]
            if name == SERVING_QUEUE:
                role = "evaluation" if example["operation"] == "candidate" else "inference"
            with closing(SQLiteCoordinationDatabase(None)) as database:
                queue = SQLWorkQueue(database)
                _, accepted = submit_task(queue, name, role, example)
                response.validate(accepted)
                parsed = work_item(accepted)
                if parsed.queue != name or accepted[resource.id_field] != parsed.id:
                    raise ValueError(f"{path.name}: admission returned another business resource")
                batch_response.validate(read_tasks(queue, name, "read-batch", {"ids": [parsed.id], "payload": False}))
            example_count += 2
            for field in ("message", "kind", "payload", "task", "reef", "queue"):
                if submit.is_valid({**example, field: {}}):
                    raise ValueError(f"{path.name}: submission accepts legacy envelope field {field}")
                probe_count += 1
        for example in schemas["Resource"]["examples"]:
            parsed = work_item(example)
            contract = CONTRACTS[name].work_kind(parsed.kind)
            if contract.payload_of(parsed).to_json() != parsed.payload:
                raise ValueError(f"{path.name}: resource has a noncanonical typed input")
            example_count += 1
            for field in ("message", "kind", "payload", "task", "reef", "queue"):
                if response.is_valid({**example, field: {}}):
                    raise ValueError(f"{path.name}: response accepts legacy envelope field {field}")
                probe_count += 1
        valid_claim = schemas["ClaimRequest"]["examples"][0]
        claims = schema_validator(path, "ClaimRequest", registry)
        for limit, expected in ((0, False), (16, True), (17, False)):
            if claims.is_valid({**valid_claim, "limit": limit}) != expected:
                raise ValueError(f"{path.name}: incorrect claim limit {limit}")
            probe_count += 1
        batch = schema_validator(path, "BatchRequest", registry)
        for count, expected in ((200, True), (201, False)):
            if batch.is_valid({"ids": ["example-id"] * count}) != expected:
                raise ValueError(f"{path.name}: incorrect batch limit {count}")
            probe_count += 1
    if covered != resources.keys():
        raise ValueError(f"Missing business resource descriptions: {sorted(resources.keys() - covered)}")

    records_path = DIRECTORY / "records.yaml"
    records = cast(dict, documents[records_path]["components"])["schemas"]
    for example in records["Record"]["examples"]:
        if record_from_json(example).to_json() != example:
            raise ValueError("Records example does not round-trip through the actual record parser")
        example_count += 1
    batches = schema_validator(records_path, "Batch", registry)
    for count, expected in ((0, False), (1, True), (1000, True), (1001, False)):
        if batches.is_valid({"records": [records["Record"]["examples"][0]] * count}) != expected:
            raise ValueError(f"Records batch has incorrect boundary {count}")
        probe_count += 1
    return example_count, probe_count


def validate_training_walkthrough(documents: dict[Path, dict[str, JsonValue]], registry: Registry) -> int:
    """Check the real HTTP training walkthrough against its independent runtime schemas."""
    walkthrough = DIRECTORY.parent / "runtime-training.rst"
    if not walkthrough.exists():
        return 0
    blocks = re.findall(
        r"^\.\. code-block:: json\n\n((?:[ \t]+[^\n]*\n|\n)+)", walkthrough.read_text(), flags=re.MULTILINE
    )
    expected = (
        "Submit",
        "Resource",
        "ClaimRequest",
        "Assignments",
        "WorkerRequest",
        "Resource",
        "ProgressRequest",
        "Resource",
        "CompleteRequest",
        "Resource",
        "Resource",
    )
    if len(blocks) != len(expected):
        raise ValueError(f"runtime-training.rst must contain {len(expected)} complete JSON exchange bodies")
    for index, (block, schema) in enumerate(zip(blocks, expected, strict=True), start=1):
        path = DIRECTORY / ("common.yaml" if schema == "WorkerRequest" else "training-jobs.yaml")
        try:
            schema_validator(path, schema, registry).validate(json.loads(textwrap.dedent(block)))
        except ValueError as error:
            raise ValueError(f"runtime-training.rst body {index}: {error}") from error
    return len(blocks)


def main() -> None:
    """Reuse the existing OpenAPI validator with only the independent runtime documents."""
    source = importlib.util.spec_from_file_location("reef_contract_validation", DIRECTORY.parent / "validate.py")
    if source is None or source.loader is None:
        raise RuntimeError("cannot load shared OpenAPI validation")
    shared = importlib.util.module_from_spec(source)
    source.loader.exec_module(shared)
    documents = {}
    for path in [*sorted(DIRECTORY.glob("*.yaml")), DIRECTORY.parent / "messages.schema.json"]:
        documents[path] = json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())
    registry = Registry().with_resources(
        (path.as_uri(), DRAFT202012.create_resource(document)) for path, document in documents.items()
    )
    examples = shared.validate_documents(documents, registry)
    source_examples, probes = validate_runtime(documents, registry)
    walkthrough = validate_training_walkthrough(documents, registry)
    print(
        f"Validated {len(documents) - 1} independent OpenAPI files, {examples} examples, "
        f"{source_examples} source examples, {probes} boundary probes and {walkthrough} training HTTP bodies."
    )


if __name__ == "__main__":
    main()
