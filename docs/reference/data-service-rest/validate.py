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

from reef.core.trajectory.rendering import trained_turns
from reef.core.work.catalog import QUEUES
from reef.protocol.samples import TrajectorySample
from reef.protocol.samples.queues import MadeSamples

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
        raise ValueError("x-queue-contracts differs from reef.core.work.catalog.QUEUES")

    definitions = cast(dict[str, dict[str, JsonValue]], document["$defs"])
    kinds = [kind for queue in QUEUES for kind in queue.kinds]
    parsed_count = 0
    trajectory_count = 0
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
            parsed = message.from_json(cast(dict, example[field]))
            if parsed.to_json() != example[field]:
                raise ValueError(f"{schema_name} example for {name!r} is not a canonical serialized message")
            if isinstance(parsed, MadeSamples):
                for made_set in parsed.sets:
                    for sample in made_set.samples:
                        if isinstance(sample, TrajectorySample):
                            trained_turns(sample.trajectory)
                            trajectory_count += 1
            if validator.is_valid({"kind": name, field: "not an object"}):
                raise ValueError(f"{schema_name} accepts a non-object {field} for {name!r}")
            for extra_field, extra_value in {
                "unexpected": True,
                "queue": "samples",
                "lease": {"token": "example-opaque-lease-token"},
                "payload_ref": {"uri": "s3://example-bucket/payload"},
            }.items():
                if validator.is_valid({**example, extra_field: extra_value}):
                    raise ValueError(f"{schema_name} accepts wrapper field {extra_field!r} for {name!r}")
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
    if not trajectory_count:
        raise ValueError("make_samples result examples contain no trajectory to check for render preconditions")
    print(f"Checked render preconditions for {trajectory_count} documented made-sample trajectories.")
    print(f"Matched {len(documented_examples)} documented message examples to the validated catalog.")
    return parsed_count


def validate_boundaries(documents: dict[Path, dict[str, JsonValue]], registry: Registry) -> int:
    """Check schema and HTTP parameter boundaries, using documented valid bodies.

    These checks do not establish server-side generation equality, fencing, transactions,
    or encoded response byte limits. Those need implementation conformance tests.
    """
    components = cast(dict[str, JsonValue], documents[DIRECTORY / "openapi.yaml"]["components"])
    schemas = cast(dict[str, dict[str, JsonValue]], components["schemas"])
    responses = cast(list[dict[str, dict[str, JsonValue]]], schemas["TaskResponse"]["examples"])
    tasks = [response["task"] for response in responses]
    fresh = next(task for task in tasks if task["attempt"] == 0)
    held = next(task for task in tasks if task["state"] in {"assigned", "running"})
    finished = next(task for task in tasks if task["state"] == "finished")
    task_schema = "openapi.yaml#/components/schemas/Task"
    probes: list[tuple[str, str, JsonValue, bool]] = [
        (task_schema, "unclaimed task with a start time", {**fresh, "started_at": fresh["created_at"]}, False),
        (task_schema, "claimed task without a start time", {**held, "started_at": None}, False),
        (task_schema, "finished task without an end time", {**finished, "ended_at": None}, False),
        (task_schema, "held task with an end time", {**held, "ended_at": held["created_at"]}, False),
        (task_schema, "identifier at the character limit", {**fresh, "task_id": "数" * 1024}, True),
        (task_schema, "identifier over the character limit", {**fresh, "task_id": "数" * 1025}, False),
        (
            task_schema,
            "coalesced task without a serial key",
            {**fresh, "submission_mode": "coalesce", "serial_key": None},
            False,
        ),
        (
            task_schema,
            "task without its submission mode",
            {key: value for key, value in fresh.items() if key != "submission_mode"},
            False,
        ),
        (
            "messages.schema.json#/$defs/ResultMessage",
            "empty prepared images without a task digest",
            {"kind": "evaluation_task_template", "result": {"prepared_images": []}},
            False,
        ),
    ]
    domain_components = cast(dict[str, JsonValue], documents[DIRECTORY / "domain-openapi.yaml"]["components"])
    domain = cast(dict[str, dict[str, JsonValue]], domain_components["schemas"])
    domain_parameters = cast(dict[str, dict[str, JsonValue]], domain_components["parameters"])
    if domain_parameters["ScenarioIncarnation"]["required"] is not True:
        raise ValueError("ScenarioIncarnation must remain required outside the discovery operation")
    domain_paths = cast(dict, documents[DIRECTORY / "domain-openapi.yaml"]["paths"])
    scenario_path = domain_paths["/scenarios/{scenario}"]
    incarnation_parameter = None
    resolver = registry.resolver((DIRECTORY / "domain-openapi.yaml").as_uri())
    for parameter in [*scenario_path.get("parameters", []), *scenario_path["get"].get("parameters", [])]:
        if "$ref" in parameter:
            parameter = resolver.lookup(parameter["$ref"]).contents
        if parameter["name"] == "X-Reef-Scenario-Incarnation" and parameter["in"] == "header":
            incarnation_parameter = parameter
    if incarnation_parameter is None or incarnation_parameter.get("required", False):
        raise ValueError("Scenario discovery must declare an optional incarnation header")
    executions = cast(list[dict[str, JsonValue]], domain["ExecutionView"]["examples"])
    active_execution = next(execution for execution in executions if execution["state"] == "running")
    completed_execution = next(execution for execution in executions if execution["state"] == "completed")
    terminal = cast(dict[str, JsonValue], completed_execution["terminal"])
    completion_examples = cast(list[dict[str, JsonValue]], domain["ExecutionCompletion"]["examples"])
    failed_completion = next(completion for completion in completion_examples if completion["outcome"] == "failed")
    execution_schema = "domain-openapi.yaml#/components/schemas/ExecutionView"
    terminal_schema = "domain-openapi.yaml#/components/schemas/ExecutionTerminal"
    probes.extend(
        [
            (
                execution_schema,
                "active execution with a terminal outcome",
                {**active_execution, "terminal": terminal},
                False,
            ),
            (
                execution_schema,
                "completed execution without its outcome",
                {**completed_execution, "terminal": None},
                False,
            ),
            (
                execution_schema,
                "stopped execution with a successful outcome",
                {**completed_execution, "state": "stopped", "stop_generation": 1},
                False,
            ),
            (terminal_schema, "successful outcome without its result", {**terminal, "result": None}, False),
            (
                terminal_schema,
                "successful outcome with an error",
                {**terminal, "error": failed_completion["error"]},
                False,
            ),
            (
                terminal_schema,
                "failed outcome without its error",
                {**terminal, "outcome": "failed", "result": None},
                False,
            ),
            (terminal_schema, "terminal outcome without its recorded time", {**terminal, "recorded_at": None}, False),
            (
                "domain-openapi.yaml#/components/schemas/ExecutionCompletion",
                "failed completion without its error",
                {**failed_completion, "error": None},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/BackendClosure",
                "backend closure that allows delayed starts",
                {**cast(dict[str, JsonValue], terminal["closure"]), "closed_to_starts": False},
                False,
            ),
        ]
    )

    # Check both sides of each explicit count limit. Empty selection has special
    # server semantics for evaluations; downloads must select at least one path.
    evaluation = cast(list[dict[str, JsonValue]], domain["EvaluationRequest"]["examples"])[0]
    download = cast(list[dict[str, JsonValue]], domain["DownloadRequest"]["examples"])[0]
    manifest = cast(list[dict[str, JsonValue]], domain["ResourceManifestPage"]["examples"])[0]
    manifest_entry = cast(list[dict[str, JsonValue]], manifest["files"])[0]
    for count, expected_valid in ((1000, True), (1001, False)):
        probes.extend(
            [
                (
                    "domain-openapi.yaml#/components/schemas/EvaluationRequest",
                    f"evaluation with {count} tasks",
                    {**evaluation, "task_names": [f"task-{i}" for i in range(count)], "task_digests": []},
                    expected_valid,
                ),
                (
                    "domain-openapi.yaml#/components/schemas/EvaluationRequest",
                    f"evaluation with {count} rollouts per task",
                    {**evaluation, "rollouts_per_task": count},
                    expected_valid,
                ),
                (
                    "domain-openapi.yaml#/components/schemas/DownloadRequest",
                    f"download with {count} paths",
                    {**download, "paths": [f"weights/part-{i}.bin" for i in range(count)]},
                    expected_valid,
                ),
                (
                    "domain-openapi.yaml#/components/schemas/ResourceManifestPage",
                    f"manifest page with {count} entries",
                    {**manifest, "files": [{**manifest_entry, "path": f"weights/part-{i}.bin"} for i in range(count)]},
                    expected_valid,
                ),
            ]
        )
    probes.append(
        (
            "domain-openapi.yaml#/components/schemas/DownloadRequest",
            "download without paths",
            {**download, "paths": []},
            False,
        )
    )
    record_page = cast(list[dict[str, JsonValue]], domain["RecordPage"]["examples"])[0]
    upload_session = cast(list[dict[str, JsonValue]], domain["UploadSession"]["examples"])[0]
    store_pages = cast(list[dict[str, JsonValue]], domain["TaskStorePage"]["examples"])
    store_page = next(page for page in store_pages if page["entries"])
    generation_entry = next(
        entry for entry in cast(list[dict[str, JsonValue]], store_page["entries"]) if entry["kind"] == "generation"
    )
    generation = cast(dict[str, JsonValue], generation_entry["generation"])
    candidate: dict[str, JsonValue] = {"name": "candidate-a", "files_digest": "a" * 64, "split": None, "error": ""}
    empty_manifest = next(
        page
        for page in cast(list[dict[str, JsonValue]], domain["ResourceManifestPage"]["examples"])
        if not page["files"]
    )
    probes.extend(
        [
            (
                "domain-openapi.yaml#/components/schemas/RecordPage",
                "caught-up records without a durable resume cursor",
                {key: value for key, value in record_page.items() if key != "resume_cursor"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/RecordPage",
                "caught-up records with an empty resume cursor",
                {**record_page, "resume_cursor": ""},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/UploadSession",
                "upload session without the server manifest digest",
                {key: value for key, value in upload_session.items() if key != "manifest_sha256"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/UploadSession",
                "upload session with a malformed manifest digest",
                {**upload_session, "manifest_sha256": "not-a-sha256"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/TaskStorePage",
                "task-store snapshot without its write revision",
                {key: value for key, value in store_page.items() if key != "revision"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/TaskStorePage",
                "unwritten task store with persisted entries",
                {**store_page, "revision": 0},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/TaskStorePage",
                "empty task-store page with a continuation cursor",
                {**store_page, "entries": [], "next_cursor": "opaque-next-page"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/ResourceManifestPage",
                "empty manifest with a continuation cursor",
                {**empty_manifest, "next_cursor": "opaque-next-page"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/TaskStoreCandidate",
                "published candidate with a rejection error",
                {**candidate, "split": "train", "error": "validation failed"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/TaskStoreGeneration",
                "completed generation whose candidates were never saved",
                {**generation, "is_complete": True, "candidates": None},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/TaskStoreGeneration",
                "completed generation with a pending candidate",
                {**generation, "is_complete": True, "candidates": [candidate]},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/TaskStoreGeneration",
                "completed generation that produced no candidates",
                {**generation, "is_complete": True, "candidates": []},
                True,
            ),
        ]
    )
    for count, expected_valid in ((1000, True), (1001, False)):
        probes.append(
            (
                "domain-openapi.yaml#/components/schemas/TaskStorePage",
                f"task-store page with {count} entries",
                {
                    **store_page,
                    "entries": [
                        {"kind": "state-document", "key": f"state-{index}", "document": ""} for index in range(count)
                    ],
                },
                expected_valid,
            )
        )
    for page in cast(list[dict[str, JsonValue]], domain["ResourceManifestPage"]["examples"]):
        resource = cast(dict[str, JsonValue], page["resource"])
        if resource["sha256"] != page["manifest_sha256"]:
            raise ValueError("A manifest example disagrees with its ResourceRef digest")

    result_resource = cast(list[dict[str, JsonValue]], domain["JobResultReference"]["examples"])[0]
    stored_result: dict[str, JsonValue] = {"kind": "training_job:tinker", "result_resource": result_resource}
    completion_receipt = cast(list[dict[str, JsonValue]], domain["ExecutionCompletionResult"]["examples"])[0]
    cleanup_intent = cast(list[dict[str, JsonValue]], domain["ExecutionCleanupIntent"]["examples"])[0]
    recovery_scope: dict[str, JsonValue] = {
        "scenario": fresh["scenario"],
        "scenario_incarnation": fresh["incarnation"],
        "expected_revision": 1,
        "names": ["current"],
    }
    empty_upload = cast(list[dict[str, JsonValue]], domain["UploadCreate"]["examples"])[0]
    recovery: dict[str, JsonValue] = {
        "owner_claim": {
            **cast(dict[str, JsonValue], empty_upload["control_claim"]),
            "holder_id": "inference-worker-1",
        },
        "scope": [recovery_scope],
        "verified_routes": [],
        "completed_stops": [],
    }
    probes.extend(
        [
            ("openapi.yaml#/components/schemas/StoredResult", "training result reference", stored_result, True),
            (
                "openapi.yaml#/components/schemas/StoredResult",
                "result without inline data or a reference",
                {"kind": "training_job:tinker"},
                False,
            ),
            (
                "openapi.yaml#/components/schemas/StoredResult",
                "result with both inline data and a reference",
                {**stored_result, "result": terminal["result"]},
                False,
            ),
            (
                "openapi.yaml#/components/schemas/StoredResult",
                "non-training result with a job result reference",
                {**stored_result, "kind": "make_samples"},
                False,
            ),
            (
                terminal_schema,
                "successful outcome with a resource instead of inline data",
                {**terminal, "result": None, "result_resource": result_resource},
                True,
            ),
            (
                terminal_schema,
                "successful outcome with duplicated inline and referenced data",
                {**terminal, "result_resource": result_resource},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/JobResultReference",
                "artifact content substituted for a job result resource",
                {**result_resource, "kind": "artifact-content"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/ExecutionCompletionResult",
                "completion receipt that copies the whole task",
                {**completion_receipt, "task": finished},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/ExecutionCompletionResult",
                "successful completion receipt with a queued task",
                {**completion_receipt, "task_state": "queued"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/ServingRecovery",
                "recovery of an explicit route subset",
                recovery,
                True,
            ),
            (
                "domain-openapi.yaml#/components/schemas/ServingRecovery",
                "recovery without an explicit scope",
                {key: value for key, value in recovery.items() if key != "scope"},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/ServingRecovery",
                "recovery without routes or completed stops",
                {**recovery, "scope": []},
                False,
            ),
            (
                "domain-openapi.yaml#/components/schemas/ServingRecoveryScope",
                "route subset without a revision precondition",
                {key: value for key, value in recovery_scope.items() if key != "expected_revision"},
                False,
            ),
        ]
    )
    for count, expected_valid in ((0, True), (1000, True), (1001, False)):
        probes.append(
            (
                "domain-openapi.yaml#/components/schemas/ServingRecoveryScope",
                f"recovery subset with {count} route names",
                {**recovery_scope, "names": [f"route-{index}" for index in range(count)]},
                expected_valid,
            )
        )
    for schema_name in ("JobResultReference", "JobMetricsReference"):
        for size_bytes, expected_valid in ((67108864, True), (67108865, False)):
            probes.append(
                (
                    f"domain-openapi.yaml#/components/schemas/{schema_name}",
                    f"resource with {size_bytes} bytes",
                    {**result_resource, "size_bytes": size_bytes},
                    expected_valid,
                )
            )
    probes.extend(
        (
            "domain-openapi.yaml#/components/schemas/ExecutionCleanupIntent",
            f"cleanup intent without {field}",
            {key: value for key, value in cleanup_intent.items() if key != field},
            False,
        )
        for field in ("task_incarnation", "execution_revision", "binding_attempt")
    )
    for reference, label, value, expected_valid in probes:
        validator = Draft202012Validator(
            {"$ref": f"{DIRECTORY.as_uri()}/{reference}"}, registry=registry, format_checker=FormatChecker()
        )
        if validator.is_valid(value) != expected_valid:
            expectation = "accept" if expected_valid else "reject"
            raise ValueError(f"{reference} must {expectation} {label}")
    return len(probes) + 2


def main() -> None:
    """Load only the local specification files and fail on their first invalid contract."""
    documents = {}
    for path in [
        *(DIRECTORY / name for name in ("openapi.yaml", "domain-openapi.yaml", "messages.schema.json")),
        *sorted((DIRECTORY / "runtime").glob("*.yaml")),
    ]:
        text = path.read_text()
        documents[path] = cast(
            dict[str, JsonValue], json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        )
    registry = Registry().with_resources(
        (path.as_uri(), DRAFT202012.create_resource(document)) for path, document in documents.items()
    )
    examples = validate_documents(documents, registry)
    parsed = validate_messages(documents[DIRECTORY / "messages.schema.json"], registry)
    boundary_probes = validate_boundaries(documents, registry)
    from runtime.validate import validate_runtime, validate_training_walkthrough

    runtime_examples, runtime_probes = validate_runtime(documents, registry)
    runtime_walkthrough = validate_training_walkthrough(documents, registry)
    walkthrough = re.findall(
        r"^\.\. code-block:: json\n\n((?:[ \t]+[^\n]*\n|\n)+)",
        (DIRECTORY / "walkthrough.rst").read_text(),
        flags=re.MULTILINE,
    )
    transport_examples: list[JsonValue] = []
    for name in ("openapi.yaml", "domain-openapi.yaml"):
        for _, node in nodes(documents[DIRECTORY / name]):
            values = node.get("examples")
            if isinstance(values, list):
                transport_examples.extend(values)
    if not walkthrough:
        raise ValueError("walkthrough.rst contains no JSON examples")
    for index, block in enumerate(walkthrough, start=1):
        if json.loads(textwrap.dedent(block)) not in transport_examples:
            raise ValueError(f"walkthrough.rst JSON block {index} is absent from the validated transport examples")
    print(f"Matched {len(walkthrough)} documented HTTP bodies to the validated transport examples.")
    print(f"Checked {boundary_probes} protocol boundary probes and rejected unexpected message wrapper fields.")
    document_count = sum("openapi" in document for document in documents.values())
    print(
        f"Validated {document_count} OpenAPI documents, all references, {examples} examples, and {parsed} existing message parses."
    )
    print(
        f"Checked {runtime_examples} runtime source examples, {runtime_probes} boundaries, and {runtime_walkthrough} HTTP bodies."
    )
    print(f"Matched {len(QUEUES)} queues and {sum(len(queue.kinds) for queue in QUEUES)} kind families to source.")


if __name__ == "__main__":
    main()
