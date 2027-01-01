#!/usr/bin/env python3
"""Choose whether a pull request runs the installed-wheel contracts.

The package job always builds the wheel, checks its metadata and dependency boundaries, imports it and starts it. It also
checks that the wheel ships exactly the files that git tracks under ``reef/``. The installed-wheel contracts (``tests/packaging/wheel-tests.txt``) also run tests against the installed wheel. They find three faults that the source
suite cannot find:

- the wheel does not ship a file that the code reads;
- the code imports a module that the wheel does not declare as a dependency;
- the code reads a path outside the installed package.

The contracts also run with fewer packages installed than the source suite: the wheel and the test tools, without
Reef's ``dev`` extra. So a test module, a test helper or a recipe that the contracts run can fail there when it
imports a new third-party module, or reads a path relative to the working directory.

A pull request can cause one of these faults only through the changes that ``wheel_suite`` lists. For any other
change, the source suite runs the same tests on the same code. When the script cannot read the changes, it selects
the full suite.

Usage: ``select_wheel_suite.py BASE_SHA``. The script compares ``BASE_SHA`` with ``HEAD``, prints the reasons, and
writes ``suite=full`` or ``suite=skip`` to ``$GITHUB_OUTPUT`` when that variable is set.
"""

import ast
import difflib
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

#: Changes to these paths change what the wheel ships, how it installs, or how the contracts run.
PACKAGING_INPUT = re.compile(
    r"^(pyproject\.toml|setup\.py|setup\.cfg|MANIFEST\.in|uv\.lock|third_party/|tests/packaging/|tests/conftest\.py"
    r"|\.github/workflows/ci\.yml|\.github/scripts/select_wheel_suite\.py)"
)
#: Added code that names one of these can read a file location or a package resource, or import a module by its name.
FILE_ACCESS = re.compile(
    r"__file__|importlib\.resources|importlib\.metadata|importlib\.util|pkgutil|pkg_resources|entry_points"
    r"|PROJECT_ROOT|sys\.path|site-packages|Path\.cwd|os\.getcwd|chdir|import_module|__import__|__path__|__spec__"
    r"|getsourcefile|getfile"
)
#: A reference to a class by its module, such as ``reef.plugins.activation:AlwaysActivate``.
CLASS_REFERENCE = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+:[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")
#: Imports of these top-level modules come from the wheel itself or from its declared protocol client.
FIRST_PARTY = frozenset({"reef", "reef_client"})
#: The contracts run from a directory that links ``tests`` and ``recipes`` of the checkout, so their code imports
#: these top-level modules too.
CONTRACT_FIRST_PARTY = FIRST_PARTY | {"tests", "recipes"}
#: The list of the test modules that the contracts run.
CONTRACT_LIST = "tests/packaging/wheel-tests.txt"
STATUSES = frozenset("ACDMRTU")


@dataclass(frozen=True)
class ChangedPath:
    """One entry of ``git diff --name-status``.

    Members: ``status`` is the first letter of git's status, one of A, C, D, M, R, T and U. ``path`` is the path after
    the change and ``previous_path`` the path before it. ``previous_path`` equals ``path`` unless the status is C or R.
    ``wheel_suite`` reads the values; ``changed_paths`` makes them from git's output.
    """

    status: str
    path: str
    previous_path: str

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown git status {self.status!r} for {self.path!r}")
        if self.status not in "CR" and self.previous_path != self.path:
            raise ValueError(f"{self.path!r} has status {self.status} but a different previous path")


@dataclass(frozen=True)
class Selection:
    """The installed-wheel contracts that one pull request runs, and why.

    Members: ``full`` is true when the pull request runs every contract and false when it runs none. ``reasons`` has
    one line for each change that requires the full suite, or one line that says the changes could not be read.
    ``full`` is true exactly when ``reasons`` is not empty. ``main`` prints the reasons and writes ``full`` to the
    job's outputs.
    """

    full: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.full != bool(self.reasons):
            raise ValueError("a selection runs the full suite exactly when it gives a reason")


def top_level_imports(source: str, *, eager: bool = False) -> set[str]:
    """The top-level module of each absolute import in ``source``. Raises ``SyntaxError`` if it does not parse.

    An import is an import statement, a call of ``importlib.import_module`` or ``__import__``, under any name that
    ``source`` gives it, with a literal module name, or a literal class reference such as ``"package.module:Class"``,
    which Reef's plugin loader imports. With ``eager``, skip deferred function bodies but include class bodies,
    function signatures and decorators, which run when their enclosing module loads."""
    tree = ast.parse(source)
    loaders = {"__import__", "import_module", "importlib.import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            loaders.update(alias.asname for alias in node.names if alias.name == "import_module" and alias.asname)
    names = set()
    pending = [tree]
    while pending:
        node = pending.pop()
        if eager and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            pending.append(node.args)
            if not isinstance(node, ast.Lambda):
                pending.extend(node.decorator_list)
                if node.returns is not None:
                    pending.append(node.returns)
        else:
            pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Import):
            names.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.partition(".")[0])
        elif (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) in loaders
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.add(node.args[0].value.partition(".")[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and CLASS_REFERENCE.fullmatch(node.value):
            names.add(node.value.partition(".")[0])
    return names


def literal_paths(source: str) -> set[str]:
    """The path of each call of ``open`` or ``Path`` in ``source`` that has a string or bytes literal in its path.

    A path is the text of the arguments that make it, so a call that loses or gains a part has another path. A
    relative path starts at the working directory, which is the checkout in the source suite only. Raises
    ``SyntaxError`` if ``source`` does not parse."""
    paths = set()
    for call in ast.walk(ast.parse(source)):
        if not isinstance(call, ast.Call):
            continue
        called = ast.unparse(call.func)
        # Every argument of ``Path`` is a part of the path. The second argument of ``open``, and the first of
        # ``path.open``, is a mode.
        if called in {"Path", "pathlib.Path"}:
            parts = list(call.args)
        elif called in {"open", "io.open"}:
            parts = call.args[:1] + [keyword.value for keyword in call.keywords if keyword.arg == "file"]
        else:
            continue
        nodes = [node for part in parts for node in ast.walk(part)]
        if any(
            isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Constant) and isinstance(node.value, str | bytes))
            for node in nodes
        ):
            paths.add(", ".join(ast.unparse(part) for part in parts))
    return paths


def checkout_fragments(checkout_files: Iterable[str]) -> frozenset[str]:
    """The start and the end of the path of each file in ``checkout_files``, in whole parts of the path.

    For ``docs/assets/logo.svg`` these are ``docs``, ``docs/assets``, ``docs/assets/logo.svg``, ``assets/logo.svg``
    and ``logo.svg``. A path that code puts together from literals starts with the first kind and ends with the second.
    """
    fragments = set()
    for path in checkout_files:
        parts = path.split("/")
        for count in range(1, len(parts) + 1):
            fragments.add("/".join(parts[:count]))
            fragments.add("/".join(parts[-count:]))
    return frozenset(fragments)


def checkout_names(source: str, fragments: frozenset[str]) -> set[str]:
    """The string and bytes literals of ``source`` that name the start or the end of a path of the checkout
    (``checkout_fragments``), in any expression. So a read counts under any name of the function that reads and for
    any way to join the parts of the path. Raises ``SyntaxError`` if ``source`` does not parse."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Constant):
            continue
        if isinstance(node.value, bytes):
            text = node.value.decode("utf-8", "replace")
        elif isinstance(node.value, str):
            text = node.value
        else:
            continue
        # A part of a formatted path, such as ``f"{ROOT}/README.md"``, starts with its separator. The literal itself
        # is the name, so that a change from one form to the other is a new name.
        if text.removeprefix("./").strip("/") in fragments:
            names.add(text)
    return names


def python_change_reasons(
    path: str, base_source: str, head_source: str, fragments: frozenset[str], first_party: frozenset[str] = FIRST_PARTY
) -> list[str]:
    """The reasons that a changed module ``path`` needs the full suite: a new import outside the standard library and
    ``first_party``, a new literal path, a new name of a checkout path (``fragments``), an added line that names a file
    location, a package resource, the working directory or an import by name (``FILE_ACCESS``), or a version that does
    not parse. ``base_source`` is empty for a module that the change adds.
    """
    try:
        new_imports = top_level_imports(head_source) - top_level_imports(base_source)
        new_imports |= top_level_imports(head_source, eager=True) - top_level_imports(base_source, eager=True)
        new_paths = literal_paths(head_source) - literal_paths(base_source)
        new_names = checkout_names(head_source, fragments) - checkout_names(base_source, fragments)
    except SyntaxError:
        return [f"{path}: a version does not parse"]
    reasons = [
        f"{path}: imports {name}" for name in sorted(new_imports - first_party) if name not in sys.stdlib_module_names
    ]
    reasons.extend(f"{path}: reads the literal path {literal}" for literal in sorted(new_paths))
    reasons.extend(f"{path}: names the checkout path {name}" for name in sorted(new_names))
    added = [
        line[1:]
        for line in difflib.unified_diff(base_source.splitlines(), head_source.splitlines(), lineterm="", n=0)
        if line.startswith("+") and not line.startswith("+++")
    ]
    if any(FILE_ACCESS.search(line) for line in added):
        reasons.append(f"{path}: adds a line that reads a file location or a package resource, or imports by name")
    return reasons


def runs_in_contracts(path: str, contract_modules: frozenset[str]) -> bool:
    """Whether the contracts run the Python file ``path`` of the checkout: a listed test module, a test helper, a
    ``conftest.py`` of the tests, or a recipe."""
    return path.endswith(".py") and (
        path in contract_modules
        or path.startswith(("tests/support/", "recipes/"))
        or (path.startswith("tests/") and path.endswith("/conftest.py"))
    )


def needs_sources(change: ChangedPath, contract_modules: frozenset[str]) -> bool:
    """Whether ``wheel_suite`` reads the base and head source of ``change``."""
    if change.path.startswith("reef/"):
        return change.status != "D" and change.path.endswith(".py")
    return change.status != "D" and runs_in_contracts(change.path, contract_modules)


def wheel_suite(
    changes: Iterable[ChangedPath],
    sources: Mapping[str, tuple[str, str]],
    contract_modules: frozenset[str],
    checkout_files: Iterable[str],
) -> Selection:
    """Select the full suite when a change can make the wheel differ from the source tree, or can make code that the
    contracts run fail with the packages of the contracts only.

    Args:
        changes: every path that the pull request changes.
        sources: for each change for which ``needs_sources`` is true, the base and head source of its file, with an
            empty base for a file that the change adds. A change that needs its sources and that ``sources`` lacks
            selects the full suite.
        contract_modules: the test modules that ``CONTRACT_LIST`` names.
        checkout_files: the files that git tracks at ``HEAD``.
    """
    fragments = checkout_fragments(checkout_files)
    reasons = []
    for change in changes:
        paths = {change.path, change.previous_path}
        if any(PACKAGING_INPUT.match(path) for path in paths):
            reasons.append(f"{change.path}: a packaging input")
        elif not any(path.startswith("reef/") for path in paths):
            if not needs_sources(change, contract_modules):
                continue
            if change.path not in sources:
                reasons.append(f"{change.path}: its source could not be read")
            else:
                reasons.extend(
                    python_change_reasons(change.path, *sources[change.path], fragments, CONTRACT_FIRST_PARTY)
                )
        elif any(path.startswith("reef/") and not path.endswith(".py") for path in paths):
            reasons.append(f"{change.path}: a file under reef/ that is not Python")
        elif not needs_sources(change, contract_modules):
            continue
        elif change.path not in sources:
            reasons.append(f"{change.path}: its source could not be read")
        else:
            base, head = sources[change.path]
            reasons.extend(python_change_reasons(change.path, base, head, fragments))
            # A path from the module's own location, such as ``Path(__file__).parents[1]``, can leave the package when
            # the module moves, with no line changed.
            if change.path != change.previous_path and FILE_ACCESS.search(head):
                reasons.append(f"{change.path}: moves code that reads a file location or a package resource")
    return Selection(full=bool(reasons), reasons=tuple(reasons))


def changed_paths(base: str) -> list[ChangedPath]:
    """The paths that differ between ``base`` and ``HEAD``, with renames and copies detected."""
    output = subprocess.run(
        ["git", "diff", "--name-status", "-z", "--find-renames", "--find-copies", base, "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    fields = output.split("\0")
    changes = []
    index = 0
    while index < len(fields) and fields[index]:
        status = fields[index][0]
        if status in "CR":
            changes.append(ChangedPath(status, fields[index + 2], fields[index + 1]))
            index += 3
        else:
            changes.append(ChangedPath(status, fields[index + 1], fields[index + 1]))
            index += 2
    return changes


def file_at(revision: str, path: str) -> str:
    """The text of ``path`` at ``revision``."""
    return subprocess.run(["git", "show", f"{revision}:{path}"], check=True, capture_output=True, text=True).stdout


def base_source(base: str, change: ChangedPath) -> str:
    """The source of ``change`` at ``base``: the previous file for a rename or a copy, and empty for an added file.

    A file that comes into ``reef/`` from another directory counts as added: the wheel did not ship it before."""
    if change.status == "A" or (change.path.startswith("reef/") and not change.previous_path.startswith("reef/")):
        return ""
    return file_at(base, change.previous_path)


def main(arguments: list[str]) -> int:
    if len(arguments) != 1:
        print("usage: select_wheel_suite.py BASE_SHA", file=sys.stderr)
        return 2
    base = arguments[0]
    try:
        changes = changed_paths(base)
        contract_modules = frozenset(file_at("HEAD", CONTRACT_LIST).split())
        sources = {
            change.path: (base_source(base, change), file_at("HEAD", change.path))
            for change in changes
            if needs_sources(change, contract_modules)
        }
        checkout_files = subprocess.run(
            ["git", "ls-tree", "-r", "-z", "--name-only", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.split("\0")
        selection = wheel_suite(changes, sources, contract_modules, [path for path in checkout_files if path])
    except (subprocess.CalledProcessError, UnicodeDecodeError, ValueError) as error:
        selection = Selection(full=True, reasons=(f"the changes could not be read: {error}",))
    if selection.full:
        print("Run every installed-wheel contract:")
        for reason in selection.reasons:
            print(f"- {reason}")
    else:
        print("Skip the installed-wheel contracts: no change can make the wheel differ from the source tree.")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"suite={'full' if selection.full else 'skip'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
