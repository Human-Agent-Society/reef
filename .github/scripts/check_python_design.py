#!/usr/bin/env python3
"""Reject Python design shortcuts that hide dependencies and interfaces."""

from __future__ import annotations

import ast
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / ".github" / "python-design-baseline.txt"
DESIGN_ROOTS = (ROOT / "reef", ROOT / "recipes", ROOT / "tests")
REQUIRED_ROOTS = DESIGN_ROOTS
UNSUPPRESSIBLE = {"PYD001", "PYD005", "PYD006"}
ATTRIBUTE_PROBING_BOUNDARIES = (
    "reef/train/slime_backend/",
    "reef/train/tinker_backend/",
    "reef/train/spindle_backend/",
    "reef/inference/engines/",
    "reef/execution/sandbox/",
    "reef/harness/runners/",
    "reef/observability/wandb.py",
)
INIT_FUNCTIONS = frozenset({"__init__", "__post_init__", "__new__"})
ATTRIBUTE_PROBING_FUNCTIONS = frozenset({"getattr", "hasattr", "delattr"})
PROTOCOL_IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "env",
    "ENV",
    "__pycache__",
    "__pypackages__",
    ".cache",
    ".uv-cache",
    ".ci-uv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".worktrees",
    "node_modules",
    "third_party",
    "build",
    "_build",
    "dist",
    ".next",
}
# These are imported benchmark inputs, published output, or byte-exact fixtures,
# rather than first-party Python source. Keep their ownership boundaries intact.
PROTOCOL_EXCLUDED_TREES = ("tests/harness/data/harness_goldens",)
PROTOCOL_EXCLUDED_FILES = (
    "recipes/tttd/examples/tttd/harbor/circle_packing_*/environment/score.py",
    "recipes/tttd/examples/tttd/results/*/best_solution.py",
)


def _is_example(path: Path) -> bool:
    """The runnable examples (``recipes/<method>/examples/``) are checked for mandatory syntax rules only."""
    parts = path.relative_to(ROOT).parts
    return parts[0] == "recipes" and parts[2:3] == ("examples",)


@dataclass(frozen=True, order=True)
class Finding:
    code: str
    path: str
    owner: str
    subject: str
    line: int
    message: str

    @property
    def fingerprint(self) -> str:
        return "|".join((self.code, self.path, self.owner, self.subject))

    def diagnostic(self) -> str:
        return f"{self.path}:{self.line}: {self.code} {self.message}"


def _contains_callable(annotation: ast.AST | None, aliases: set[str]) -> bool:
    if annotation is None:
        return False
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval")
        except SyntaxError:
            return False
    return any(
        (isinstance(node, ast.Name) and node.id in aliases)
        or (isinstance(node, ast.Attribute) and node.attr == "Callable")
        for node in ast.walk(annotation)
    )


def _callable_aliases(tree: ast.Module) -> set[str]:
    aliases = {"Callable"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in {"typing", "collections.abc"}:
            for imported in node.names:
                if imported.name == "Callable":
                    aliases.add(imported.asname or imported.name)

    changed = True
    while changed:
        changed = False
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            value = node.value
            if value is None or not _contains_callable(value, aliases):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in aliases:
                    aliases.add(target.id)
                    changed = True
    return aliases


def _arguments(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    if node.args.vararg is not None:
        arguments.append(node.args.vararg)
    if node.args.kwarg is not None:
        arguments.append(node.args.kwarg)
    return arguments


class DesignVisitor(ast.NodeVisitor):
    def __init__(self, path: str, aliases: set[str], *, check_reef_rules: bool = False) -> None:
        self.path = path
        self.aliases = aliases
        self.check_reef_rules = check_reef_rules
        self.check_attribute_probing = check_reef_rules and not any(
            path == boundary or path.startswith(boundary) for boundary in ATTRIBUTE_PROBING_BOUNDARIES
        )
        self.findings: list[Finding] = []
        self.scopes: list[tuple[str, str]] = [("<module>", "module")]
        self.function_stack: list[str] = []

    def _qualname(self) -> str:
        return ".".join(name for name, kind in self.scopes if kind != "module") or "<module>"

    def _class_owner(self) -> str:
        names: list[str] = []
        for name, kind in self.scopes:
            if kind == "class":
                names.append(name)
        return ".".join(names) or "<module>"

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        callable_arguments = [
            argument.arg for argument in _arguments(node) if _contains_callable(argument.annotation, self.aliases)
        ]
        owner = ".".join([*(name for name, kind in self.scopes if kind != "module"), node.name])
        parent_is_class = self.scopes[-1][1] == "class"
        if node.name == "__init__" and parent_is_class and callable_arguments:
            subject = ",".join(callable_arguments)
            self.findings.append(
                Finding(
                    "PYD002",
                    self.path,
                    owner,
                    subject,
                    node.lineno,
                    f"constructor stores behavior as Callable ({subject}); use an abstract base class or cohesive object",
                )
            )
        elif len(callable_arguments) > 1:
            subject = ",".join(callable_arguments)
            self.findings.append(
                Finding(
                    "PYD004",
                    self.path,
                    owner,
                    subject,
                    node.lineno,
                    f"signature bundles multiple Callable parameters ({subject}); introduce a cohesive interface",
                )
            )

        self.scopes.append((node.name, "function"))
        self.function_stack.append(node.name)
        self.generic_visit(node)
        self.function_stack.pop()
        self.scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        # Defaults run where the lambda is made; its body runs when it is called, outside any initializer.
        for default in (*node.args.defaults, *(value for value in node.args.kw_defaults if value is not None)):
            self.visit(default)
        self.function_stack.append("<lambda>")
        self.visit(node.body)
        self.function_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scopes.append((node.name, "class"))
        self.generic_visit(node)
        self.scopes.pop()

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not _contains_callable(node.annotation, self.aliases):
            self.generic_visit(node)
            return

        direct_state = self.scopes[-1][1] in {"module", "class"}
        instance_state = (
            isinstance(node.target, ast.Attribute)
            and isinstance(node.target.value, ast.Name)
            and node.target.value.id in {"self", "cls"}
        )
        if direct_state or instance_state:
            subject = ast.unparse(node.target)
            owner = self._class_owner()
            self.findings.append(
                Finding(
                    "PYD003",
                    self.path,
                    owner,
                    subject,
                    node.lineno,
                    f"long-lived state {subject} is typed as Callable; use an abstract base class or cohesive object",
                )
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if self.check_reef_rules:
            current_function = self.function_stack[-1] if self.function_stack else ""
            if (
                current_function not in INIT_FUNCTIONS
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "__setattr__"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "object"
            ):
                owner = self._qualname()
                self.findings.append(
                    Finding(
                        "PYD006",
                        self.path,
                        owner,
                        "object.__setattr__",
                        node.lineno,
                        "object.__setattr__ outside __init__/__post_init__/__new__ is banned; use mutable state objects",
                    )
                )
            elif (
                self.check_attribute_probing
                and isinstance(node.func, ast.Name)
                and node.func.id in ATTRIBUTE_PROBING_FUNCTIONS
            ):
                owner = self._qualname()
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    subject = f"{node.func.id}:{node.args[1].value}"
                else:
                    subject = node.func.id
                self.findings.append(
                    Finding(
                        "PYD007",
                        self.path,
                        owner,
                        subject,
                        node.lineno,
                        f"{node.func.id}() is banned outside third-party boundary adapters; use typed attributes",
                    )
                )
        self.generic_visit(node)


def _type_checking_finding(tree: ast.Module, path: str) -> Finding | None:
    lines = [
        node.lineno
        for node in ast.walk(tree)
        if (
            (isinstance(node, ast.ImportFrom) and any(imported.name == "TYPE_CHECKING" for imported in node.names))
            or (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING")
            or (isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING")
        )
    ]
    if not lines:
        return None
    return Finding(
        "PYD001",
        path,
        "<module>",
        "TYPE_CHECKING",
        min(lines),
        "TYPE_CHECKING is banned; fix the module boundary or use a runtime/lazy import",
    )


def _protocol_finding(tree: ast.Module, path: str) -> Finding | None:
    typing_modules = {"typing", "typing_extensions"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            typing_modules.update(
                item.asname or item.name for item in node.names if item.name in {"typing", "typing_extensions"}
            )
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            if not isinstance(node.value, ast.Name) or node.value.id not in typing_modules:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in typing_modules:
                    typing_modules.add(target.id)
                    changed = True
    lines = [
        node.lineno
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.ImportFrom)
            and node.module in {"typing", "typing_extensions"}
            and any(item.name in {"Protocol", "runtime_checkable"} for item in node.names)
        )
        or (isinstance(node, ast.Name) and node.id in {"Protocol", "runtime_checkable"})
        or (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in typing_modules
            and node.attr in {"Protocol", "runtime_checkable"}
        )
    ]
    if not lines:
        return None
    return Finding(
        "PYD005",
        path,
        "<module>",
        "Protocol",
        min(lines),
        "Protocol and runtime_checkable are banned; define an ABC and inherit it explicitly",
    )


def inspect_source(
    source: str, path: str, *, check_callables: bool = True, check_reef_rules: bool | None = None
) -> list[Finding]:
    tree = ast.parse(source, filename=path)
    findings: list[Finding] = []
    enforce_reef = path.startswith("reef/") if check_reef_rules is None else check_reef_rules
    if check_callables or enforce_reef:
        aliases = _callable_aliases(tree) if check_callables else set()
        visitor = DesignVisitor(path, aliases, check_reef_rules=enforce_reef)
        visitor.visit(tree)
        if check_callables:
            findings.extend(visitor.findings)
        else:
            findings.extend(finding for finding in visitor.findings if finding.code in {"PYD006", "PYD007"})
    # A name is in the tree only if it is in the text, so most files need no walk for it. Python also normalizes
    # non-ASCII identifiers: a name can then be in the tree only, so a file with non-ASCII text is always walked.
    if not source.isascii() or "TYPE_CHECKING" in source:
        type_checking = _type_checking_finding(tree, path)
        if type_checking is not None:
            findings.append(type_checking)
    if not source.isascii() or "Protocol" in source or "runtime_checkable" in source:
        protocol = _protocol_finding(tree, path)
        if protocol is not None:
            findings.append(protocol)
    return findings


def inspect_file(path: Path, *, check_callables: bool = True, check_reef_rules: bool | None = None) -> list[Finding]:
    relative_path = path.relative_to(ROOT).as_posix()
    try:
        return inspect_source(
            path.read_text(encoding="utf-8"),
            relative_path,
            check_callables=check_callables,
            check_reef_rules=check_reef_rules,
        )
    except (SyntaxError, UnicodeDecodeError) as error:
        return [Finding("PYD000", relative_path, "<module>", "parse", 1, f"cannot inspect file: {error}")]


def _python_files(roots: Iterable[Path]) -> Iterable[Path]:
    for root in roots:
        yield from sorted(root.rglob("*.py"))


def _protocol_excluded(path: Path) -> bool:
    relative = path.relative_to(ROOT).as_posix()
    return any(relative == tree or relative.startswith(tree + "/") for tree in PROTOCOL_EXCLUDED_TREES) or any(
        fnmatchcase(relative, pattern) for pattern in PROTOCOL_EXCLUDED_FILES
    )


def _protocol_python_files() -> Iterable[Path]:
    """Discover all first-party source without entering local dependency trees."""
    for directory, children, files in os.walk(ROOT):
        parent = Path(directory)
        children[:] = sorted(
            name
            for name in children
            if name not in PROTOCOL_IGNORED_DIRECTORIES
            and not name.startswith(".venv")
            and not name.endswith(".egg-info")
            and not (parent / name / "pyvenv.cfg").is_file()
            and not _protocol_excluded(parent / name)
        )
        for name in sorted(files):
            path = parent / name
            if path.suffix == ".py" and not _protocol_excluded(path):
                yield path


def _read_baseline() -> set[str]:
    return {
        line.strip()
        for line in BASELINE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def main() -> int:
    # The scopes overlap, but examples and imported fixtures participate in different checks. Inspect the
    # union once with all applicable rules, then keep a finding if any of its scopes would report it.
    design = set(_python_files(DESIGN_ROOTS))
    required = design if REQUIRED_ROOTS == DESIGN_ROOTS else set(_python_files(REQUIRED_ROOTS))
    callables = {path for path in design if not _is_example(path)}
    protocol = set(_protocol_python_files())
    findings = sorted(
        {
            finding
            for path in sorted(callables | required | protocol)
            for finding in inspect_file(path, check_callables=path in callables)
            if (path in callables and finding.code not in UNSUPPRESSIBLE)
            or (path in required and finding.code != "PYD005")
            or (path in protocol and finding.code in {"PYD000", "PYD005"})
        }
    )
    actual = {finding.fingerprint for finding in findings if finding.code not in UNSUPPRESSIBLE}
    expected = _read_baseline()
    unexpected = [
        finding for finding in findings if finding.code in UNSUPPRESSIBLE or finding.fingerprint not in expected
    ]
    stale = sorted(expected - actual)

    if unexpected:
        for finding in unexpected:
            print(finding.diagnostic())
    if stale:
        print("Stale Python design baseline entries (remove them):")
        for fingerprint in stale:
            print(f"  {fingerprint}")
    if unexpected or stale:
        print("Python design policy failed. Use explicit ABC inheritance and cohesive objects for behavior.")
        return 1

    print(f"Python design policy passed ({len(expected)} documented legacy entries).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
