"""The manifest of a recipe directory: ``recipe.yml`` in the format ``reef.recipe/1`` (RFC #2370).

A recipe directory holds ``recipe.yml``, ``environment/Dockerfile``, the ``src/`` script that each round runs and,
optionally, the ``tests/`` script that checks each round's candidates. ``read_recipe_manifest`` reads and checks
the manifest and the files it names. Control reads the manifest when a recipe run starts, and the round
writer (``reef.core.recipe_rounds.round_task``) reads it for each round.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from harbor.models.task.config import NetworkMode, PhaseNetworkPolicyConfig
from pydantic import ValidationError

from reef.core.recipe_rounds.round_values import finite_number
from reef.protocol.base import JsonValue, ReefError, object_copy

#: The value of ``schema`` that this module reads.
RECIPE_SCHEMA = "reef.recipe/1"
MANIFEST_FILE = "recipe.yml"
DOCKERFILE = PurePosixPath("environment/Dockerfile")
#: The actions that ``permissions.actions`` can allow. The recipe API refuses an action outside the list.
RECIPE_ACTIONS = frozenset(
    (
        "make_samples",
        "register_set",
        "register_tasks",
        "import_artifact",
        "generate_tasks",
        "process",
        "train",
        "evaluate",
        "agent",
        "call_model",
        "sandbox",
    )
)
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}(/[a-z0-9][a-z0-9._-]{0,99})?$")
#: The ``target`` of a recipe that changes no component: its scripts only read, and end the run with what they found.
NO_TARGET = "none"
TARGET_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
SECRET_NAME_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,127}$")
RESERVED_VARIABLE_PREFIX = "REEF_"
TOP_KEYS = frozenset(
    {"schema", "name", "version", "target", "environment", "src", "tests", "carry", "config", "permissions"}
    | {"budget", "report"}
)


class RecipeManifestError(ReefError, ValueError):
    """A recipe directory whose ``recipe.yml``, or a file that it names, breaks the format ``reef.recipe/1``.

    The text names the key or the file, so that the author can correct it.
    """


@dataclass(frozen=True)
class EnvironmentLimits:
    """The resources of the container that each phase of a round runs in: Harbor's ``[environment]``.

    Values: ``cpus`` is a finite number above 0, ``memory_mb`` and ``storage_mb`` are integers from 1; each is None
    when the manifest leaves it to the environment's default. The image is always built from
    ``environment/Dockerfile`` of the recipe. Purpose: the round writer copies them into the round's ``task.toml``.
    """

    cpus: float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None

    def __post_init__(self) -> None:
        if self.cpus is not None and not (finite_number(self.cpus) and self.cpus > 0):
            raise RecipeManifestError("environment.cpus is a number above 0")
        for key, value in (("memory_mb", self.memory_mb), ("storage_mb", self.storage_mb)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise RecipeManifestError(f"environment.{key} is an integer from 1")


@dataclass(frozen=True)
class ScriptLimits:
    """One script of a round, ``tests``, and the hard limit of its run.

    Values: ``entry`` is a relative POSIX path inside the recipe directory, below the script's own directory
    (``tests/``), with no ``..`` part. ``timeout_seconds`` is a finite number above 0: Harbor stops the script after
    it. Purpose: ``RecipeManifest`` holds it; the round writer makes the script's Harbor phase from it.
    """

    entry: PurePosixPath
    timeout_seconds: float

    def __post_init__(self) -> None:
        if not (finite_number(self.timeout_seconds) and self.timeout_seconds > 0):
            raise RecipeManifestError("timeout_sec of a script is a number above 0")


@dataclass(frozen=True)
class SrcLimits(ScriptLimits):
    """The ``src`` script of a round: a ``ScriptLimits`` below ``src/`` that may also reach more hosts and secrets.

    Values: ``egress`` holds distinct hostnames, IP addresses or CIDR ranges that Harbor's allowlist accepts, beyond
    the recipe API and the scenario's served model. ``secrets`` holds distinct names of workspace secrets, each in
    upper case letters, digits and ``_``, none starting with ``REEF_``; the round gives each as an environment variable
    of the same name.
    """

    egress: tuple[str, ...] = ()
    secrets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(set(self.egress)) != len(self.egress):
            raise RecipeManifestError("src.egress holds distinct hosts")
        try:
            PhaseNetworkPolicyConfig(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=list(self.egress))
        except ValidationError as exc:
            raise RecipeManifestError(f"src.egress: {exc.errors()[0]['msg']}") from exc
        if len(set(self.secrets)) != len(self.secrets) or not all(
            isinstance(name, str) and SECRET_NAME_PATTERN.fullmatch(name) for name in self.secrets
        ):
            raise RecipeManifestError("src.secrets holds distinct names of upper case letters, digits and _")
        # Reef's own variables of a round, such as its tokens, start with REEF_: a secret must not replace one.
        reserved = sorted(name for name in self.secrets if name.startswith(RESERVED_VARIABLE_PREFIX))
        if reserved:
            raise RecipeManifestError(f"src.secrets names {reserved}: names that start with REEF_ are Reef's")


@dataclass(frozen=True)
class RecipePermissions:
    """What the tokens of a round may do through the recipe API: the actions of ``src``, and ``evaluate`` of the tests.

    Values: ``actions`` is a subset of ``RECIPE_ACTIONS``. ``objectives`` and ``models`` hold distinct non-empty
    names: the training objectives that ``train`` may name, and the models that ``agent`` and ``call_model`` may
    call. Purpose: control refuses each action, objective or model outside them.
    """

    actions: frozenset[str] = frozenset()
    objectives: tuple[str, ...] = ()
    models: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = sorted(self.actions - RECIPE_ACTIONS)
        if unknown:
            raise RecipeManifestError(f"permissions.actions names unknown actions {unknown}")
        for key, names in (("objectives", self.objectives), ("models", self.models)):
            if len(set(names)) != len(names) or not all(isinstance(name, str) and name.strip() for name in names):
                raise RecipeManifestError(f"permissions.{key} holds distinct non-empty names")


@dataclass(frozen=True)
class RecipeBudget:
    """The limits after which control ends the recipe.

    Values: ``gpu_hours`` and ``credits`` are finite numbers above 0, and ``deadline`` is a datetime with a time
    zone; each is None for no such limit. Purpose: control checks each action against it, and each round's context
    gives it to the scripts.
    """

    gpu_hours: float | None = None
    credits: float | None = None
    deadline: datetime | None = None

    def __post_init__(self) -> None:
        for key, value in (("gpu_hours", self.gpu_hours), ("credits", self.credits)):
            if value is not None and not (finite_number(value) and value > 0):
                raise RecipeManifestError(f"budget.{key} is a number above 0")
        if self.deadline is not None and self.deadline.utcoffset() is None:
            raise RecipeManifestError("budget.deadline is a timestamp with a time zone")

    def document(self) -> dict[str, JsonValue]:
        """The budget as JSON: each limit by its key, ``deadline`` in ISO 8601, a missing limit as null."""
        deadline = None if self.deadline is None else self.deadline.isoformat()
        return {"gpu_hours": self.gpu_hours, "credits": self.credits, "deadline": deadline}


@dataclass(frozen=True)
class RecipeManifest:
    """One ``recipe.yml`` in the format ``reef.recipe/1``, checked against the directory that holds it.

    Values: ``name`` matches ``NAME_PATTERN`` (``name`` or ``owner/name``), and ``version`` is a non-empty string.
    ``target`` matches ``TARGET_PATTERN``: ``weights``, ``harness`` or another component of the deployment, or
    is ``NO_TARGET`` for a recipe that only reads, whose ``permissions`` name no action and no objective.
    ``src`` is below ``src/``; ``tests`` is below ``tests/``, or None for a recipe whose candidates serve without
    a check. ``carry`` holds distinct absolute container paths other than ``/``, with no ``..`` part. ``config`` is
    a JSON object that both scripts read. ``report_schema`` is the relative path of a JSON Schema file of client
    reports, or None for reports that only need the base fields.
    Purpose: ``read_recipe_manifest`` makes it; control's start of a run and the round writer read it.
    """

    name: str
    version: str
    target: str
    environment: EnvironmentLimits
    src: SrcLimits
    tests: ScriptLimits | None
    carry: tuple[PurePosixPath, ...]
    config: dict[str, JsonValue]
    permissions: RecipePermissions
    budget: RecipeBudget
    report_schema: PurePosixPath | None

    def __post_init__(self) -> None:
        if not NAME_PATTERN.fullmatch(self.name):
            raise RecipeManifestError("name is a lower case name, or owner/name")
        if not self.version.strip():
            raise RecipeManifestError("version is a non-empty string")
        if not TARGET_PATTERN.fullmatch(self.target):
            raise RecipeManifestError("target is a lower case component name, such as weights or harness")
        if self.target == NO_TARGET and (self.permissions.actions or self.permissions.objectives):
            raise RecipeManifestError("a recipe with target none only reads: permissions names no action or objective")
        check_entry(self.src.entry, "src")
        if self.tests is not None:
            check_entry(self.tests.entry, "tests")
        if len(set(self.carry)) != len(self.carry):
            raise RecipeManifestError("carry holds distinct paths")
        for path in self.carry:
            if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
                raise RecipeManifestError(f"carry path {str(path)!r} is an absolute container path below /")
        if self.report_schema is not None:
            check_relative(self.report_schema, "report")

    @classmethod
    def parse(cls, document: object) -> RecipeManifest:
        """The manifest of the parsed YAML ``document``; ``RecipeManifestError`` for a key or value out of format."""
        top = mapping(document, "recipe.yml", TOP_KEYS)
        if top.get("schema") != RECIPE_SCHEMA:
            raise RecipeManifestError(f"schema is {RECIPE_SCHEMA!r}")
        environment = mapping(top.get("environment", {}), "environment", {"cpus", "memory_mb", "storage_mb"})
        src = mapping(top.get("src"), "src", {"entry", "timeout_sec", "egress", "secrets"})
        tests = None if top.get("tests") is None else mapping(top["tests"], "tests", {"entry", "timeout_sec"})
        permissions = mapping(top.get("permissions", {}), "permissions", {"actions", "objectives", "models"})
        budget = mapping(top.get("budget", {}), "budget", {"gpu_hours", "credits", "deadline"})
        config_value = top.get("config", {})
        if not isinstance(config_value, Mapping):
            raise RecipeManifestError("config is a JSON object")
        try:
            config = object_copy(config_value)
        except ValueError as exc:
            raise RecipeManifestError("config is a JSON object") from exc
        return cls(
            name=text(top.get("name"), "name"),
            # A bare 1 or 1.0 in YAML is a number: the manifest refuses it, so that "1.10" never reads as 1.1.
            version=text(top.get("version"), "version (quote a number)"),
            target=text(top.get("target", "weights"), "target"),
            environment=EnvironmentLimits(
                optional_number(environment.get("cpus"), "environment.cpus"),
                optional_integer(environment.get("memory_mb"), "environment.memory_mb"),
                optional_integer(environment.get("storage_mb"), "environment.storage_mb"),
            ),
            src=SrcLimits(
                path(src.get("entry", "src/run.sh"), "src.entry"),
                number(src.get("timeout_sec"), "src.timeout_sec"),
                texts(src.get("egress", []), "src.egress"),
                texts(src.get("secrets", []), "src.secrets"),
            ),
            tests=(
                None
                if tests is None
                else ScriptLimits(
                    path(tests.get("entry", "tests/test.sh"), "tests.entry"),
                    number(tests.get("timeout_sec"), "tests.timeout_sec"),
                )
            ),
            carry=tuple(PurePosixPath(item) for item in texts(top.get("carry", []), "carry")),
            config=config,
            permissions=RecipePermissions(
                frozenset(texts(permissions.get("actions", []), "permissions.actions")),
                texts(permissions.get("objectives", []), "permissions.objectives"),
                texts(permissions.get("models", []), "permissions.models"),
            ),
            budget=RecipeBudget(
                optional_number(budget.get("gpu_hours"), "budget.gpu_hours"),
                optional_number(budget.get("credits"), "budget.credits"),
                timestamp(budget.get("deadline")),
            ),
            report_schema=None if top.get("report") is None else path(top["report"], "report"),
        )


_SCALAR_ERROR_REASONS = {
    "tag:yaml.org,2002:int": "invalid integer value",
    "tag:yaml.org,2002:float": "invalid float value",
}


def _safe_constructor_reason(node: yaml.Node, exc: Exception) -> str:
    """Return a constructor error reason without echoing raw scalar text."""
    if node.tag in _SCALAR_ERROR_REASONS:
        return _SCALAR_ERROR_REASONS[node.tag]
    reason = str(exc)
    if isinstance(node, yaml.ScalarNode):
        raw = node.value.strip()
        if raw and raw in reason:
            return "invalid scalar value"
    return reason


class _MarkedSafeLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that turns scalar construction ``ValueError``s (such as impossible dates)
    into ``ConstructorError`` with the node's line and column.
    """

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, OverflowError) as exc:
            reason = _safe_constructor_reason(node, exc)
            raise yaml.constructor.ConstructorError(None, None, reason, node.start_mark) from exc


def _load_manifest_yaml(text: str) -> object:
    loader = _MarkedSafeLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def read_recipe_manifest(directory: Path) -> RecipeManifest:
    """Read and check ``recipe.yml`` of ``directory`` and the files it names.

    The directory must hold ``environment/Dockerfile`` and each script's entry file. It holds ``tests/`` exactly
    when the manifest has ``tests``. A ``report`` file must hold one JSON object; the start of a run checks the schema
    in it (``reef.core.recipe_rounds.report_schema``), and a run that started keeps it. ``RecipeManifestError`` names
    the first rule that the directory breaks.
    """
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise RecipeManifestError(f"the recipe directory {directory} has no {MANIFEST_FILE}")
    try:
        document = _load_manifest_yaml(manifest_path.read_text(encoding="utf-8"))
    except yaml.MarkedYAMLError as exc:
        # The position and the problem only: PyYAML's own text quotes the source line, which can hold a secret.
        mark = exc.problem_mark
        where = "" if mark is None else f" at line {mark.line + 1}, column {mark.column + 1}"
        raise RecipeManifestError(f"{MANIFEST_FILE} is not valid YAML{where}: {exc.problem}") from exc
    except (yaml.YAMLError, RecursionError) as exc:
        raise RecipeManifestError(f"{MANIFEST_FILE} is not valid YAML, or is nested too deeply") from exc
    except UnicodeDecodeError as exc:
        raise RecipeManifestError(f"{MANIFEST_FILE} is not a text file in UTF-8") from exc
    manifest = RecipeManifest.parse(document)
    for relative, label in ((DOCKERFILE, "the image"), (manifest.src.entry, "src.entry")):
        if not (directory / relative).is_file():
            raise RecipeManifestError(f"{label} names {relative}, which the recipe directory does not hold")
    if manifest.tests is None:
        if (directory / "tests").exists():
            raise RecipeManifestError("the directory holds tests/, but recipe.yml has no tests section")
    elif not (directory / manifest.tests.entry).is_file():
        raise RecipeManifestError(
            f"tests.entry names {manifest.tests.entry}, which the recipe directory does not hold"
        )
    if manifest.report_schema is not None:
        schema_path = directory / manifest.report_schema
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as exc:
            raise RecipeManifestError(f"report names {manifest.report_schema}, which is not a JSON file") from exc
        if not isinstance(schema, dict):
            raise RecipeManifestError(f"report names {manifest.report_schema}, which is not a JSON object")
    return manifest


def number(value: object, label: str) -> float:
    """``value`` when it is a finite int or float, not a bool; else ``RecipeManifestError`` naming ``label``."""
    if not finite_number(value):
        raise RecipeManifestError(f"{label} is a number")
    return value


def optional_number(value: object, label: str) -> float | None:
    """None for None, else ``number(value, label)``."""
    return None if value is None else number(value, label)


def optional_integer(value: object, label: str) -> int | None:
    """None for None, else ``value`` when it is an int and not a bool; else ``RecipeManifestError``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecipeManifestError(f"{label} is an integer")
    return value


def mapping(value: object, label: str, keys: set[str] | frozenset[str]) -> Mapping[str, object]:
    """``value`` when it is a mapping with string keys, all in ``keys``; else ``RecipeManifestError``."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise RecipeManifestError(f"{label} is a mapping")
    unknown = sorted(set(value) - set(keys))
    if unknown:
        raise RecipeManifestError(f"{label} has unknown keys {unknown}: expected {sorted(keys)}")
    return value


def text(value: object, label: str) -> str:
    """``value`` when it is a non-empty string; else ``RecipeManifestError`` naming ``label``."""
    if not isinstance(value, str) or not value.strip():
        raise RecipeManifestError(f"{label} is a non-empty string")
    return value


def texts(value: object, label: str) -> tuple[str, ...]:
    """``value`` as a tuple when it is a list of non-empty strings; else ``RecipeManifestError``."""
    if not isinstance(value, list):
        raise RecipeManifestError(f"{label} is a list of strings")
    return tuple(text(item, label) for item in value)


def path(value: object, label: str) -> PurePosixPath:
    """``value`` as a relative POSIX path inside the recipe directory; else ``RecipeManifestError``."""
    relative = PurePosixPath(text(value, label))
    check_relative(relative, label)
    return relative


def check_relative(relative: PurePosixPath, label: str) -> None:
    """Raise ``RecipeManifestError`` unless ``relative`` is relative, has no ``..`` part and no backslash."""
    if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative) or str(relative) == ".":
        raise RecipeManifestError(f"{label} is a relative path inside the recipe directory")


def check_entry(entry: PurePosixPath, directory: str) -> None:
    """Raise ``RecipeManifestError`` unless ``entry`` is a relative file path below ``directory/``."""
    check_relative(entry, f"{directory}.entry")
    if len(entry.parts) < 2 or entry.parts[0] != directory:
        raise RecipeManifestError(f"{directory}.entry is a file below {directory}/")


def timestamp(value: object) -> datetime | None:
    """``value`` as a datetime: YAML gives a datetime, JSON an ISO 8601 string; None stays None."""
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError as exc:
            raise RecipeManifestError("budget.deadline is an ISO 8601 timestamp") from exc
    raise RecipeManifestError("budget.deadline is an ISO 8601 timestamp")
