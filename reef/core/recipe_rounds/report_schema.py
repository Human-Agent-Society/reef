"""The JSON Schema of client reports that a recipe directory names in ``report`` of its ``recipe.yml``.

``read_report_schema`` reads and checks the file when a run starts. ``check_report_body`` checks the body of a
``POST /reef/report`` against it. The check is ``reef_client``'s, which ``ReefClient.report(check=True)`` runs on the
same schema (``report_schema`` of ``GET /reef/scenarios/{scenario}/contract``), so a client and Reef refuse the same
bodies with the same text.

That check knows a part of JSON Schema and ignores every other keyword. So ``check_report_schema`` refuses a schema
with another keyword: a rule never goes unchecked in silence. Without ``$ref``, Reef fetches nothing. A value meets
each subschema at most once, and only ``anyOf`` makes one value meet several, so ``MAX_ANY_OF_OPTIONS`` bounds the
time of a check to that many passes over the body, plus one.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

from reef_client.client import SCHEMA_TYPE_WORDS, ReportCheckError, check_schema_value

from reef.core.recipe_rounds.manifest import RecipeManifest, RecipeManifestError
from reef.protocol.base import JsonValue, object_copy
from reef.protocol.reports import ReportValidationError

#: The keywords that ``check_schema_value`` checks.
CHECKED_KEYWORDS = ("type", "properties", "required", "additionalProperties", "items", "anyOf")
#: The keywords that describe a schema and check nothing.
ANNOTATIONS = frozenset({"$schema", "$comment", "title", "description", "default", "examples"})
MAX_SCHEMA_BYTES = 64 * 1024
#: The most levels of subschemas, the whole schema included.
MAX_SCHEMA_DEPTH = 32
#: The most options of all the ``anyOf`` lists of one schema together.
MAX_ANY_OF_OPTIONS = 16


def read_report_schema(directory: Path, manifest: RecipeManifest) -> dict[str, JsonValue] | None:
    """The checked report schema of the recipe in ``directory``, whose manifest is ``manifest``; None when it names
    none. ``RecipeManifestError`` for a file that is too large, holds no JSON object, or holds a schema that
    ``check_report_schema`` refuses."""
    if manifest.report_schema is None:
        return None
    label = f"report names {manifest.report_schema}"
    path = directory / manifest.report_schema
    try:
        if path.stat().st_size > MAX_SCHEMA_BYTES:
            raise RecipeManifestError(f"{label}, which holds more than {MAX_SCHEMA_BYTES} bytes")
        schema = json.loads(path.read_text(encoding="utf-8"))
    except RecursionError as exc:
        raise RecipeManifestError(f"{label}, which is nested too deeply") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecipeManifestError(f"{label}, which is not a JSON file") from exc
    try:
        options = check_report_schema(schema, "the schema", MAX_SCHEMA_DEPTH)
    except RecipeManifestError as exc:
        raise RecipeManifestError(f"{label}: {exc}") from exc
    if options > MAX_ANY_OF_OPTIONS:
        raise RecipeManifestError(f"{label}: its anyOf lists hold {options} options, more than {MAX_ANY_OF_OPTIONS}")
    try:
        # Python reads NaN and 1e999, which JSON does not have, and the store of the run refuses them.
        return object_copy(schema)
    except ValueError as exc:
        raise RecipeManifestError(f"{label}: {exc}") from exc


def check_report_schema(schema: object, path: str, depth: int) -> int:
    """Check that ``schema``, which stands at ``path``, uses only the keywords that Reef checks, each with a value of
    its form, in at most ``depth`` levels. Return the number of ``anyOf`` options in it. ``RecipeManifestError`` names
    the place and the rule that the schema breaks."""
    if not isinstance(schema, dict):
        raise RecipeManifestError(f"{path} is an object")
    if depth < 1:
        raise RecipeManifestError(f"{path} is nested too deeply: a schema has at most {MAX_SCHEMA_DEPTH} levels")
    unknown = sorted(schema.keys() - ANNOTATIONS - set(CHECKED_KEYWORDS))
    if unknown:
        raise RecipeManifestError(
            f"{path} has {unknown}, which Reef does not check: use {', '.join(CHECKED_KEYWORDS)}"
        )
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not types or not all(isinstance(name, str) and name in SCHEMA_TYPE_WORDS for name in types):
            raise RecipeManifestError(f"{path}.type is one or more of {', '.join(SCHEMA_TYPE_WORDS)}")
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        raise RecipeManifestError(f"{path}.required is a list of strings")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise RecipeManifestError(f"{path}.properties is an object")
    any_of = schema.get("anyOf", [])
    if not isinstance(any_of, list) or ("anyOf" in schema and not any_of):
        raise RecipeManifestError(f"{path}.anyOf is a list of one or more schemas")
    children = [(f"{path}.properties.{name}", child) for name, child in properties.items()]
    children += [(f"{path}.anyOf[{index}]", child) for index, child in enumerate(any_of)]
    if "items" in schema:
        children.append((f"{path}.items", schema["items"]))
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        children.append((f"{path}.additionalProperties", schema["additionalProperties"]))
    return len(any_of) + sum(check_report_schema(child, place, depth - 1) for place, child in children)


def check_report_body(body: Mapping[str, object], schema: Mapping[str, JsonValue]) -> None:
    """Raise ``ReportValidationError``, which names the field, unless ``body`` matches ``schema``, a schema that
    ``read_report_schema`` gave."""
    try:
        check_schema_value(body, schema, "")
    except ReportCheckError as exc:
        raise ReportValidationError(str(exc)) from exc
    except OverflowError as exc:
        # The check reads an integer as a float, and a larger one has none.
        field = too_large_integer(body, "") or "an integer of the report"
        raise ReportValidationError(f"{field} is too large") from exc


def too_large_integer(value: object, path: str) -> str | None:
    """The path of the first integer in ``value``, which stands at ``path``, that no float can hold; None without
    one."""
    if isinstance(value, Mapping):
        children = [(f"{path}.{name}" if path else str(name), child) for name, child in value.items()]
    elif isinstance(value, list):
        children = [(f"{path}[{index}]", child) for index, child in enumerate(value)]
    else:
        return path if isinstance(value, int) and abs(value) > sys.float_info.max else None
    return next((found for place, child in children if (found := too_large_integer(child, place))), None)


def request_body_schema(schema: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """The JSON Schema of the ``POST /reef/report`` bodies whose report ``schema`` takes. ``schema`` describes the
    report without its ``agent_record_id``, which Reef removes before the check. So the result names that key wherever
    ``schema`` limits the other keys of the body: beside ``additionalProperties``, in the options of ``anyOf`` too."""
    body = dict(schema)
    if isinstance(options := schema.get("anyOf"), list):
        body["anyOf"] = [request_body_schema(option) for option in options if isinstance(option, dict)]
    if schema.get("additionalProperties", True) is not True:
        properties = schema.get("properties")
        known = properties if isinstance(properties, dict) else {}
        body["properties"] = {**known, "agent_record_id": {"type": "string"}}
    return body


__all__ = ["check_report_body", "read_report_schema", "request_body_schema"]
