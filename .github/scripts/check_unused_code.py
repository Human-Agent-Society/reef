#!/usr/bin/env python3
"""Refuse a function, method or class in ``reef/`` that only tests use, or that nothing uses.

A definition counts as used when its name occurs outside ``tests/``: as a name, an attribute, an import, a keyword
argument, a string that is only a name or a ``module:Class`` reference, or a word of a configuration file. The check
compares names, not objects, so a use of another object of the same name also counts. It reports no false use of
that kind, but it can miss dead code; it never reports code that production uses by name.

These definitions do not need a use:

- the names that ``reef.plugins``, ``reef.assembly``, ``reef.protocol`` and ``reef.testing`` list, and the methods
  of their classes and subclasses, which other repositories call or implement;
- methods of a class whose base classes include a class from outside Reef, which that framework calls;
- definitions with a decorator that registers them, and special methods such as ``__init__``;
- the entries of ``ALLOWED``, each with the reason that no Reef code calls it.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: The directories whose Python code counts as a use. Their tests do not.
USER_DIRECTORIES = ("reef", "recipes", "docs", ".github", "docker")
#: The modules that list Reef's names for other repositories.
PUBLIC_PREFIXES = ("reef/plugins/", "reef/assembly/", "reef/protocol/", "reef/testing/")
#: The configuration files whose words count as uses, such as ``module:Class`` references.
CONFIGURATION_SUFFIXES = (".yaml", ".yml", ".toml", ".json", ".sh")
#: Decorators that only change how a definition is called; any other decorator registers the definition.
PLAIN_DECORATORS = frozenset(
    {
        "abstractmethod",
        "asynccontextmanager",
        "cache",
        "cached_property",
        "classmethod",
        "contextmanager",
        "dataclass",
        "final",
        "lru_cache",
        "override",
        "property",
        "setter",
        "staticmethod",
        "total_ordering",
        "unique",
        "wraps",
    }
)
#: Base classes that do not make a class part of an outside framework.
NEUTRAL_BASES = frozenset({"", "ABC", "Exception", "Generic", "object"})
#: Definitions that no Reef code calls, by ``path:qualified name``, with the reason that each stays.
ALLOWED = {
    "reef/harness/runners/native/graph_loop.py:LoopContext.run_tools": (
        "the code of a native_loop in a harness tree calls ctx.run_tools(); that code is data, not a module"
    ),
    "reef/storage/coordination/served_models.py:ServedModelsWriter.schedule_stop": (
        "tests make a pending stop with it; production writes stops inside write_routes"
    ),
    "reef/storage/sql/coordination/served_models.py:SQLServedModels.schedule_stop": (
        "the SQL implementation of ServedModelsWriter.schedule_stop"
    ),
    "reef/execution/sandbox/e2b/trial.py:reap_trial_sandboxes": (
        "issue #2165: a service start stops the trial sandboxes that its previous process left"
    ),
    "reef/control/artifacts.py:ArtifactOperations.serving_artifacts": (
        "a service that embeds the control application reads it (#2617); no route of Reef does"
    ),
    "reef/control/evaluation_reads_calls.py:EvaluationCallReads.rollout_calls_kept": (
        "a service that embeds the control application reads it (#2617); no route of Reef does"
    ),
    "reef/control/serving.py:ScenarioServing.published_routes": (
        "a service that embeds the control application reads it (#2617); no route of Reef does"
    ),
}

WORD = re.compile(r"[A-Za-z_]\w*")
REFERENCE = re.compile(r"^[A-Za-z_][\w.]*(:[A-Za-z_][\w.]*)?$")


@dataclass(frozen=True, order=True)
class Definition:
    """A function, method or class of ``reef/``: its file, line and qualified name, such as ``Class.method``."""

    path: str
    line: int
    qualified_name: str

    @property
    def name(self) -> str:
        return self.qualified_name.rsplit(".", 1)[-1]

    def diagnostic(self) -> str:
        return f"{self.path}:{self.line}: {self.qualified_name} has no use outside tests"


@dataclass
class Index:
    """What the user directories define and use: definitions of ``reef/``, used names, and the class graph."""

    definitions: list[Definition] = field(default_factory=list)
    used: set[str] = field(default_factory=set)
    public: set[str] = field(default_factory=set)
    bases: dict[str, set[str]] = field(default_factory=dict)


def python_files() -> Iterator[Path]:
    for directory in USER_DIRECTORIES:
        for path in sorted((ROOT / directory).rglob("*.py")):
            if "node_modules" not in path.parts:
                yield path


def base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return base_name(node.value)
    return ""


def decorator_name(node: ast.expr) -> str:
    return base_name(node.func if isinstance(node, ast.Call) else node)


def registers(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> bool:
    return any(decorator_name(decorator) not in PLAIN_DECORATORS for decorator in node.decorator_list)


def ignored_strings(tree: ast.Module) -> set[int]:
    """The IDs of the strings of ``__all__`` and of docstrings, which name a definition without using it."""
    ignored: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            ignored.update(id(child) for child in ast.walk(node.value))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            ignored.add(id(node.value))
    return ignored


def nodes_inside_functions(tree: ast.Module) -> set[int]:
    """The IDs of the nodes inside a function: a definition among them is local, so no other module can import it."""
    return {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.walk(node)
        if child is not node
    }


def read_uses(tree: ast.Module, index: Index, public_module: bool) -> None:
    ignored = ignored_strings(tree)
    local = nodes_inside_functions(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            index.used.add(node.id)
        elif isinstance(node, ast.Attribute):
            index.used.add(node.attr)
        elif isinstance(node, ast.alias):
            imported = node.name.rsplit(".", 1)[-1]
            index.used.add(imported)
            if public_module:
                # Both names are public: callers use the alias, and the class graph uses the imported name.
                index.public.update({imported, node.asname or imported})
        elif isinstance(node, ast.keyword) and node.arg:
            index.used.add(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in ignored:
            if REFERENCE.match(node.value):
                index.used.update(WORD.findall(node.value))
        elif isinstance(node, ast.ClassDef):
            index.bases.setdefault(node.name, set()).update(base_name(base) for base in node.bases)
            if public_module and id(node) not in local:
                index.public.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and public_module and id(node) not in local:
            index.public.add(node.name)


def read_definitions(tree: ast.Module, path: str, index: Index) -> None:
    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualified_name = f"{prefix}{node.name}"
                special = node.name.startswith("__") and node.name.endswith("__")
                if not special and not registers(node):
                    index.definitions.append(Definition(path, node.lineno, qualified_name))
                visit(node.body, f"{qualified_name}.")
            # A statement block does not change the scope of the definitions in it.
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                visit(node.body + node.orelse, prefix)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                visit(node.body, prefix)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                visit(node.body + node.orelse + node.finalbody, prefix)
                for handler in node.handlers:
                    visit(handler.body, prefix)
            elif isinstance(node, ast.Match):
                for case in node.cases:
                    visit(case.body, prefix)

    visit(tree.body, "")


def build_index() -> Index:
    index = Index()
    for path in python_files():
        relative_path = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative_path)
        read_uses(tree, index, relative_path.startswith(PUBLIC_PREFIXES))
        if relative_path.startswith("reef/"):
            read_definitions(tree, relative_path, index)
    for directory in USER_DIRECTORIES:
        for path in (ROOT / directory).rglob("*"):
            if path.suffix in CONFIGURATION_SUFFIXES and path.is_file() and "node_modules" not in path.parts:
                index.used.update(WORD.findall(path.read_text(encoding="utf-8", errors="ignore")))
    index.used.update(WORD.findall((ROOT / "pyproject.toml").read_text(encoding="utf-8")))
    return index


def class_family(index: Index, name: str) -> set[str]:
    """``name`` and the names of its base classes, at any depth, as far as Reef defines them."""
    family: set[str] = set()
    pending = [name]
    while pending:
        current = pending.pop()
        if current in family:
            continue
        family.add(current)
        pending.extend(index.bases.get(current, ()))
    return family


def exempt_class(index: Index, name: str) -> bool:
    """Whether the methods of the class ``name`` need no use: it is public, or it extends an outside class."""
    family = class_family(index, name)
    return bool(family & index.public) or any(base not in index.bases and base not in NEUTRAL_BASES for base in family)


def unused_definitions(index: Index) -> list[Definition]:
    unused: list[Definition] = []
    for definition in index.definitions:
        if f"{definition.path}:{definition.qualified_name}" in ALLOWED:
            continue
        if definition.name in index.used or definition.name in index.public:
            continue
        owner = definition.qualified_name.rpartition(".")[0].rsplit(".", 1)[-1]
        # Only a class owner can exempt a definition; a function that contains a nested function cannot.
        if owner in index.bases and exempt_class(index, owner):
            continue
        unused.append(definition)
    return sorted(unused)


def main() -> int:
    unused = unused_definitions(build_index())
    if unused:
        for definition in unused:
            print(definition.diagnostic())
        print(
            "Unused code policy failed: delete each definition, or move it to tests/support when only tests use it. "
            "A name that other repositories use belongs in a module of reef/plugins."
        )
        return 1
    print("Unused code policy passed (every definition in reef/ has a use outside tests).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
