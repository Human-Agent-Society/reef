#!/usr/bin/env python3
"""Keep ``docs/reference/plugins.rst`` equal to the plugin kinds that ``reef/plugins`` lists.

The page is the catalog of what a deployment can write to extend Reef. For each kind it shows the text of
the module's docstring, the base classes with their abstract methods, the classes that their signatures name, the
errors, and the built-in classes.

Run ``python .github/scripts/check_plugin_reference.py --write`` after you change a module of ``reef/plugins`` or
the docstring of a class that it lists. Without ``--write`` the script checks the page.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib
import inspect
import pkgutil
import re
import sys
from pathlib import Path
from types import ModuleType

import reef.plugins

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "reference" / "plugins.rst"
COMMAND = "python .github/scripts/check_plugin_reference.py --write"
#: The last paragraph of the docstring of a kind names its base classes in this form.
BASES_LINE = "The base classes of this kind: "
#: The kinds that only recipe classes use. The page leaves them out, and they go with the recipe classes (RFC #2370).
UNDOCUMENTED_KINDS = frozenset({"samples", "task_generator", "training_manager"})
#: The modules whose names only recipe classes use. The page leaves out the names that a kind takes from them.
UNDOCUMENTED_SOURCES = {
    "control_policies": frozenset({"reef.control.operations.trajectory_processor"}),
    "recipe_host": frozenset(
        {
            "reef.control.recipe.channel",
            "reef.control.recipe.composite",
            "reef.control.recipe.harness",
            "reef.control.recipe.host",
            "reef.control.recipe.interface",
            "reef.control.recipe.stages",
            "reef.core.config",
            "reef.core.trajectory",
            "reef.observability",
            "reef.samples",
            "reef.storage",
            "reef.train",
        }
    ),
}


def kinds() -> list[ModuleType]:
    """The modules of ``reef.plugins`` that the page documents, one for each kind, by name."""
    names = sorted({module.name for module in pkgutil.iter_modules(reef.plugins.__path__)} - UNDOCUMENTED_KINDS)
    return [importlib.import_module(f"reef.plugins.{name}") for name in names]


def summary(value: object) -> str:
    """The first paragraph of the docstring of ``value`` as one line; empty for a value with no docstring.

    A Sphinx role such as ``:meth:`open` `` becomes the literal ``open``, because the site knows no Sphinx roles.
    """
    paragraph = (inspect.getdoc(value) or "").split("\n\n")[0]
    line = " ".join(line.strip() for line in paragraph.splitlines())
    return re.sub(r":[a-z]+:`~?([^`]+)`", r"``\1``", line)


def is_error(value: object) -> bool:
    return inspect.isclass(value) and issubclass(value, BaseException)


def base_names(module: ModuleType) -> list[str]:
    """The base classes that the docstring of the kind names, in its order. ``ValueError`` when the last paragraph
    is not the line of base classes, or names a class that the module does not list."""
    paragraph = " ".join((inspect.getdoc(module) or "").split("\n\n")[-1].split())
    if not paragraph.startswith(BASES_LINE):
        raise ValueError(f"the docstring of {module.__name__} must end with: {BASES_LINE}``A``, ``B``.")
    names = re.findall(r"``(\w+)``", paragraph)
    unknown = [name for name in names if name not in module.__all__]
    if not names or unknown:
        raise ValueError(f"{module.__name__} names base classes that it does not list: {unknown}")
    return names


def documented_names(module: ModuleType) -> list[str]:
    """The names of the kind that the page shows: all but those that the kind imports from ``UNDOCUMENTED_SOURCES``."""
    sources = UNDOCUMENTED_SOURCES.get(module.__name__.rsplit(".", 1)[1], frozenset())
    left_out = {
        alias.name
        for node in ast.parse(inspect.getsource(module)).body
        if isinstance(node, ast.ImportFrom) and any(f"{node.module}.".startswith(f"{source}.") for source in sources)
        for alias in node.names
    }
    return [name for name in module.__all__ if name not in left_out]


def roles(module: ModuleType) -> dict[str, list[str]]:
    """The documented names of the kind by role: its base classes, built-in classes, errors, and the other values."""
    values = {name: getattr(module, name) for name in documented_names(module)}
    bases = [name for name in base_names(module) if name in values]
    errors = [name for name, value in values.items() if is_error(value)]
    base_classes = tuple(values[name] for name in bases)
    builtins = [
        name
        for name, value in values.items()
        if name not in bases and name not in errors and inspect.isclass(value) and issubclass(value, base_classes)
    ]
    functions = [name for name, value in values.items() if inspect.isfunction(value)]
    classes = [name for name, value in values.items() if inspect.isclass(value)]
    others = [name for name in classes if name not in (*bases, *errors, *builtins)]
    constants = [name for name in values if name not in (*classes, *functions)]
    return {
        "bases": bases,
        "builtins": builtins,
        "constants": constants,
        "errors": errors,
        "functions": functions,
        "values": others,
    }


def title(text: str, mark: str) -> list[str]:
    return [text, mark * len(text), ""]


def render() -> str:
    modules = kinds()
    lines = title("Plugin kinds", "=")
    lines += [
        (
            "A plugin is a class that a deployment writes and that Reef calls. Each kind below is one module of "
            "``reef.plugins``: import everything for a plugin of that kind from its module. A setting of the deployment "
            "file names the class "
            "(`Name a class in a setting <../developer-guide/production-interfaces.rst#name-a-class-in-a-setting>`__)."
        ),
        "",
        f"This page is generated from ``reef/plugins`` (``{COMMAND}``).",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 24 56 20",
        "",
        "   * - Kind",
        "     - What it is",
        "     - Base classes",
    ]
    for module in modules:
        name = module.__name__.rsplit(".", 1)[1]
        lines += [
            f"   * - `{name}`_",
            f"     - {summary(module)}",
            f"     - {len(roles(module)['bases'])}",
        ]
    lines.append("")
    for module in modules:
        name = module.__name__.rsplit(".", 1)[1]
        by_role = roles(module)
        lines += title(name, "-")
        paragraphs = (inspect.getdoc(module) or "").split("\n\n")
        lines += [" ".join(line.strip() for line in paragraphs[1].splitlines()), ""]
        lines += [f"Import from ``{module.__name__}``.", ""]
        lines += ["**Base classes to implement**", ""]
        for base in by_role["bases"]:
            value = getattr(module, base)
            methods = sorted(value.__abstractmethods__)
            # A data member that the base annotates without a value: a subclass sets it. A dataclass takes its
            # fields in its constructor instead.
            data = (
                []
                if dataclasses.is_dataclass(value)
                else [name for name in inspect.get_annotations(value) if name not in vars(value)]
            )
            lines.append(f"- ``{base}``: {summary(value)}")
            if methods:
                lines.append(f"  Abstract: {', '.join(f'``{method}``' for method in methods)}.")
            if data:
                lines.append(f"  Data to set: {', '.join(f'``{name}``' for name in data)}.")
        lines.append("")
        for heading, role in (
            ("Built-in classes to build on or to select", "builtins"),
            ("Functions", "functions"),
            ("Other classes and values", "values"),
            ("Constants", "constants"),
            ("Errors", "errors"),
        ):
            if by_role[role]:
                lines += [f"**{heading}**", "", ", ".join(f"``{item}``" for item in by_role[role]) + ".", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the page from the modules")
    content = render()
    if parser.parse_args().write:
        PAGE.write_text(content, encoding="utf-8")
        return 0
    if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != content:
        print(f"{PAGE.relative_to(ROOT)} is stale; run: {COMMAND}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
