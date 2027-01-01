#!/usr/bin/env python3
"""Refuse new code that breaks a naming, typing or error-handling convention of Reef.

``RULES`` holds each convention, where it applies, and what to do instead. The baseline counts the findings of each
file from before the check existed. A file may not gain findings. A change that removes some passes without an update,
so that it does not conflict with other changes; ``--write`` records the lower counts, or the counts of moved code.
It refuses a higher total. The difference of the baseline shows a reviewer each file whose count rose.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / ".github" / "code-conventions-baseline.txt"
COMMAND = "python .github/scripts/check_code_conventions.py --write"
#: Byte-exact fixtures, vendored benchmark inputs and published result programs, as in .pre-commit-config.yaml.
EXCLUDED = re.compile(
    r"tests/harness/data/harness_goldens/|third_party/|recipes/tttd/examples/("
    r"tttd/harbor/circle_packing_[^/]+/environment/score\.py|tttd/results/.*/best_solution\.py|guidance_ttt/solutions/)"
)


@dataclass(frozen=True)
class Rule:
    """One convention. ``roots`` are the path prefixes where it applies, and ``advice`` says what to write instead."""

    advice: str
    roots: tuple[str, ...]


EVERYWHERE = ("reef/", "recipes/", "tests/", "docs/", "docker/", "tutorials/", ".github/")
RULES = {
    "underscore-name": Rule(
        "start the name with a letter; only a function nested in a function takes a leading underscore", EVERYWHERE
    ),
    "uncommon-word": Rule(
        "use result or selection_result (verdict); check, validation or evaluation (gate). "
        "docs/site/scripts/check-doc-contracts.mjs refuses more words, also in text",
        EVERYWHERE,
    ),
    "any-annotation": Rule(
        "name the actual type; use JsonValue or an ABC in place of a bare Any", ("reef/", "recipes/")
    ),
    "broad-except": Rule(
        "catch the specific expected errors, or raise again in the handler", ("reef/", "recipes/", ".github/")
    ),
    "class-docstring": Rule(
        "state in the docstring which values the type holds (fields, domains, invariants) and what makes and reads them",
        ("reef/",),
    ),
    "suppression": Rule("fix the finding in place of adding noqa, type: ignore or pragma: no cover", EVERYWHERE),
    "test-module-import": Rule("move the shared helper to tests/support or the suite's conftest.py", ("tests/",)),
}
UNCOMMON_WORDS = frozenset({"verdict", "verdicts", "gate", "gates"})
#: Standard names of other fields that hold such a word, such as the gate of a neural network's layer.
TECHNICAL_NAMES = frozenset({"gate_proj", "gate_projection", "router_gate"})
#: A module that pytest collects, or a name of one.
TEST_MODULE = re.compile(r"tests\.(\w+\.)*(test_\w+|\w+_test)$")
SUPPRESSION = re.compile(r"#\s*(noqa\b|type:\s*ignore\b|pragma:\s*no cover\b)")
WORD_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|_+")


@dataclass(frozen=True, order=True)
class Finding:
    """One break of the convention ``rule`` (a key of ``RULES``) at ``line`` of ``path``; ``subject`` is its text."""

    path: str
    line: int
    rule: str
    subject: str

    def diagnostic(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} ({self.subject}): {RULES[self.rule].advice}"


def is_private(name: str) -> bool:
    return name.startswith("_") and name.strip("_") != "" and not (name.startswith("__") and name.endswith("__"))


def is_bare_any(annotation: ast.expr | None) -> bool:
    """Whether ``annotation`` is ``Any`` itself or a union with it. ``dict[str, Any]`` is not."""
    if isinstance(annotation, ast.BinOp):
        return is_bare_any(annotation.left) or is_bare_any(annotation.right)
    return (isinstance(annotation, ast.Name) and annotation.id == "Any") or (
        isinstance(annotation, ast.Attribute) and annotation.attr == "Any"
    )


def always_raises(statements: list[ast.stmt]) -> bool:
    """Whether every path through ``statements`` meets a raise: directly, in both branches of an ``if``, or in the
    ``finally`` of a ``try``."""
    return any(
        isinstance(statement, ast.Raise)
        or (isinstance(statement, ast.If) and always_raises(statement.body) and always_raises(statement.orelse))
        or (isinstance(statement, ast.Try) and always_raises(statement.finalbody))
        for statement in statements
    )


def leaves_early(node: ast.AST, exits: tuple[type[ast.stmt], ...] = (ast.Return, ast.Break, ast.Continue)) -> bool:
    """Whether a statement of ``exits`` below ``node`` leaves it without a raise. A nested function does not count, and
    a ``break`` or ``continue`` in the body of a loop below ``node`` stays inside it."""
    looped = node.body if isinstance(node, (ast.For, ast.AsyncFor, ast.While)) else []
    for child in ast.iter_child_nodes(node):
        reachable = (ast.Return,) if child in looped else exits
        if isinstance(child, reachable):
            return True
        is_function = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        if not is_function and leaves_early(child, reachable):
            return True
    return False


def is_broad(handler: ast.ExceptHandler) -> bool:
    caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    names = {node.id for node in caught if isinstance(node, ast.Name)}
    is_wide = handler.type is None or bool(names & {"Exception", "BaseException"})
    return is_wide and (leaves_early(handler) or not always_raises(handler.body))


def assigned_names(target: ast.expr) -> Iterator[str]:
    """The variables and the attributes of ``self`` or ``cls`` that an assignment to ``target`` sets."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        if target.value.id in ("self", "cls"):
            yield target.attr
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from assigned_names(element)


def definitions(node: ast.AST, in_function: bool = False) -> Iterator[tuple[int, str, bool]]:
    """The line and the name of each definition below ``node``, and whether it may start with an underscore."""
    for child in ast.iter_child_nodes(node):
        inside = in_function
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield child.lineno, child.name, in_function
            inside = True
        elif isinstance(child, ast.arg):
            # An unused parameter of an interface keeps its underscore.
            yield child.lineno, child.arg, True
        elif isinstance(child, ast.ClassDef):
            yield child.lineno, child.name, False
            inside = False
        elif isinstance(child, (ast.Assign, ast.AnnAssign)):
            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            for target in targets:
                # An unpacked value that the code does not use keeps its underscore.
                is_unpacked = isinstance(target, (ast.Tuple, ast.List))
                yield from ((child.lineno, name, is_unpacked) for name in assigned_names(target))
        elif isinstance(child, (ast.For, ast.AsyncFor, ast.comprehension, ast.NamedExpr)):
            yield from ((child.target.lineno, name, True) for name in assigned_names(child.target))
        elif isinstance(child, ast.withitem) and child.optional_vars:
            yield from ((child.optional_vars.lineno, name, True) for name in assigned_names(child.optional_vars))
        elif isinstance(child, ast.ExceptHandler) and child.name:
            yield child.lineno, child.name, True
        elif isinstance(child, ast.alias) and child.asname:
            yield child.lineno, child.asname, True
        yield from definitions(child, inside)


def imported_names(node: ast.Import | ast.ImportFrom, path: str) -> Iterator[str]:
    """The full name of each module that ``node`` of the file ``path`` imports, also from its package."""
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    else:
        package = path.split("/")[: -node.level] if node.level else []
        module = ".".join([*package, *([node.module] if node.module else [])])
        yield module
        # Only a package has modules to import; a name of a module can start with test_ and be a helper.
        if (ROOT / module.replace(".", "/")).is_dir():
            yield from (f"{module}.{alias.name}" for alias in node.names)


def broad_argument(argument: ast.expr) -> bool:
    """Recognize a broad exception type passed directly or unpacked from a literal sequence."""
    if isinstance(argument, ast.Starred) and isinstance(argument.value, (ast.Tuple, ast.List)):
        return any(broad_argument(element) for element in argument.value.elts)
    return isinstance(argument, ast.Name) and argument.id in {"Exception", "BaseException"}


def irrefutable(pattern: ast.pattern) -> bool:
    """Return whether matching always reaches the guard, regardless of the subject."""
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or irrefutable(pattern.pattern)
    return isinstance(pattern, ast.MatchOr) and any(map(irrefutable, pattern.patterns))


def yields_in_body(node: ast.AST) -> bool:
    """A nested function's yield belongs to its own generator."""
    if isinstance(node, (ast.Yield, ast.YieldFrom)):
        return True
    # Defining a nested callable evaluates its signature and decorators here.
    # Only its body belongs to the new scope. Class bases are evaluated here too.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return (
            yields_in_body(node.args)
            or any(map(yields_in_body, node.decorator_list))
            or (node.returns is not None and yields_in_body(node.returns))
        )
    if isinstance(node, ast.Lambda):
        return yields_in_body(node.args)
    if isinstance(node, ast.ClassDef):
        return any(map(yields_in_body, [*node.decorator_list, *node.bases, *node.keywords]))
    return any(yields_in_body(child) for child in ast.iter_child_nodes(node))


def suppression_imports(node: ast.Import | ast.ImportFrom) -> Iterator[tuple[str, str | None]]:
    """Pair each imported local name with its suppression target, if any."""
    for alias in node.names:
        name = alias.asname or alias.name.split(".")[0]
        if isinstance(node, ast.Import) and alias.name == "contextlib":
            yield name, f"{name}.suppress"
        elif isinstance(node, ast.ImportFrom) and node.module == "contextlib" and alias.name == "suppress":
            yield name, name
        else:
            yield name, None


@dataclass
class GlobalBinding:
    name: str
    alias: str | None
    definite: bool


@dataclass
class CallTarget:
    name: str | None


@dataclass
class Invoke:
    definite: bool


@dataclass
class GlobalWrites:
    """Replay bindings and helper calls in the order they execute."""

    possible: set[str]
    overwritten: set[str]
    steps: list[GlobalBinding | CallTarget | Invoke]


def expression_children(node: ast.AST) -> Iterator[ast.AST]:
    """Python evaluates each dictionary key immediately before its value."""
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if key is not None:
                yield key
            yield value
    else:
        yield from ast.iter_child_nodes(node)


def eager_calls(value: ast.expr | None) -> set[ast.Call]:
    """Collect calls guaranteed on normal completion of the expression."""
    direct: set[ast.Call] = set()
    pending: list[ast.AST] = [value] if value is not None else []
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Call):
            direct.add(node)
        if isinstance(node, ast.BoolOp):
            pending.append(node.values[0])
        elif isinstance(node, ast.IfExp):
            pending.append(node.test)
        elif isinstance(node, ast.Compare):
            pending.extend([node.left, node.comparators[0]])
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            pending.append(node.generators[0].iter)
        elif isinstance(node, ast.Lambda):
            pending.append(node.args)
        else:
            pending.extend(expression_children(node))
    return direct


def global_writes(function: ast.FunctionDef, builtin_print: bool) -> GlobalWrites:
    """Follow module writes in execution order across function and class statements."""
    scope = lexical_bindings(function.body)
    local = scope.local_names(function.args)
    possible: set[str] = set()
    overwritten: set[str] = set()
    steps: list[GlobalBinding | CallTarget | Invoke] = []
    replaced: set[str] = set()

    def write(name: str, binding: str | None) -> None:
        overwritten.add(name)
        replaced.add(name)
        steps.append(GlobalBinding(name, binding, True))

    def visit(body: list[ast.stmt], declared: set[str], hidden: set[str], conditional: bool) -> None:
        for statement in body:
            info = lexical_bindings([statement])
            possible.update(info.bound & declared)
            # Resolve calls before assigning the result. A replaced name no longer
            # denotes its entry definition, even if the replacement has unknown effects.
            value = (
                statement.value if isinstance(statement, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return)) else None
            )
            direct = eager_calls(value)
            for event in info.calls:
                if isinstance(event, CallTarget):
                    name = event.name
                    steps.append(CallTarget(None if name in hidden or name in replaced else name))
                else:
                    steps.append(Invoke(not conditional and event in direct))
            # Class locals shadow the module only after their binding executes.
            if not conditional and isinstance(
                statement, (ast.Assign, ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
            ):
                hidden = hidden | (info.bound - declared)
            if overwritten and any(
                isinstance(part, ast.expr) and not isinstance(part, (ast.Name, ast.Constant))
                for part in ast.walk(statement)
            ):
                overwritten.clear()
            if isinstance(statement, (ast.Global, ast.Pass, ast.Expr)):
                continue
            if isinstance(statement, (ast.Return, ast.Raise)):
                break
            if isinstance(statement, ast.ClassDef):
                child = lexical_bindings(statement.body)
                visit(statement.body, child.declared, local - child.declared, conditional)
                if statement.name in declared and not conditional:
                    write(statement.name, None)
                continue
            if not conditional and isinstance(statement, (ast.Assign, ast.AnnAssign)):
                value = statement.value
                if value is None:
                    continue
                for target in statement.targets if isinstance(statement, ast.Assign) else [statement.target]:
                    if not isinstance(target, ast.Name):
                        overwritten.clear()
                    elif target.id in declared:
                        if isinstance(value, ast.Constant) or (
                            builtin_print and isinstance(value, ast.Name) and value.id == "print"
                        ):
                            write(target.id, None)
                        else:
                            overwritten.discard(target.id)
                continue
            if not conditional and isinstance(statement, (ast.Import, ast.ImportFrom)):
                for name, binding in suppression_imports(statement):
                    if name in declared:
                        write(name, binding)
                continue
            # A control split may skip a write. Keep possible imports on either path.
            overwritten.clear()
            conditional = True
            steps.extend(GlobalBinding(name, binding, False) for name, binding in info.imports if name in declared)
            for cls in info.classes:
                child = lexical_bindings(cls.body)
                visit(cls.body, child.declared, local - child.declared, True)

    visit(function.body, scope.declared, local, False)
    return GlobalWrites(possible, overwritten, steps)


@dataclass
class LexicalBindings:
    """Bindings owned by one namespace and the class bodies it executes."""

    bound: set[str]
    declared: set[str]
    classes: list[ast.ClassDef]
    imports: set[tuple[str, str]]
    calls: list[ast.Call | CallTarget]

    def local_names(self, args: ast.arguments) -> set[str]:
        parameters = {arg.arg for arg in ast.iter_child_nodes(args) if isinstance(arg, ast.arg)}
        return (self.bound | parameters) - self.declared


def empty_iterable(value: ast.expr) -> bool:
    """Recognize empty literals without evaluating any user-defined expression."""
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        return not value.elts
    if isinstance(value, ast.Dict):
        return not value.keys
    return isinstance(value, ast.Constant) and isinstance(value.value, (str, bytes)) and not value.value


def lexical_bindings(body: list[ast.stmt]) -> LexicalBindings:
    """Collect bindings and global declarations without entering nested namespaces."""
    bound: set[str] = set()
    declared: set[str] = set()
    classes: list[ast.ClassDef] = []
    imports: set[tuple[str, str]] = set()
    calls: list[ast.Call | CallTarget] = []
    pending: list[tuple[ast.AST | CallTarget, frozenset[str]]] = [(node, frozenset()) for node in body]
    while pending:
        part, hidden = pending.pop()
        if isinstance(part, CallTarget):
            calls.append(part)
        elif isinstance(part, ast.Global):
            declared.update(part.names)
        elif isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            pending.append((part.args, hidden))
            if not isinstance(part, ast.Lambda):
                bound.add(part.name)
                pending.extend((node, hidden) for node in part.decorator_list)
                if part.returns:
                    pending.append((part.returns, hidden))
        elif isinstance(part, ast.ClassDef):
            classes.append(part)
            bound.add(part.name)
            pending.extend((node, hidden) for node in [*part.decorator_list, *part.bases, *part.keywords])
        elif isinstance(part, ast.GeneratorExp):
            # The generator body, filters and remaining iterables run on consumption.
            pending.append((part.generators[0].iter, hidden))
        elif isinstance(part, (ast.ListComp, ast.SetComp, ast.DictComp)):
            # The first iterable runs outside the comprehension. Walrus targets still bind outside.
            pending.append((part.generators[0].iter, hidden))
            hidden = hidden.union(
                name.id for gen in part.generators for name in ast.walk(gen.target) if isinstance(name, ast.Name)
            )
            for index, gen in enumerate(part.generators):
                if index:
                    pending.append((gen.iter, hidden))
                if empty_iterable(gen.iter):
                    break
                pending.extend((condition, hidden) for condition in gen.ifs)
            else:
                values = [part.key, part.value] if isinstance(part, ast.DictComp) else [part.elt]
                pending.extend((value, hidden) for value in values)
        elif isinstance(part, (ast.Import, ast.ImportFrom)):
            for name, binding in suppression_imports(part):
                bound.add(name)
                if binding:
                    imports.add((name, binding))
        elif isinstance(part, ast.Name) and isinstance(part.ctx, (ast.Store, ast.Del)):
            bound.add(part.id)
        else:
            if isinstance(part, ast.Call):
                callee = part.func.id if isinstance(part.func, ast.Name) and part.func.id not in hidden else None
                # Reversing the traversal puts lookup before arguments and invocation after them.
                calls.append(part)
                pending.append((CallTarget(callee), hidden))
            if isinstance(part, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and part.name:
                bound.add(part.name)
            if isinstance(part, ast.MatchMapping) and part.rest:
                bound.add(part.rest)
            pending.extend((node, hidden) for node in expression_children(part))
    calls.reverse()  # The traversal stack visits the last argument first.
    return LexicalBindings(bound, declared, classes, imports, calls)


def broad_suppressions(
    scope: ast.AST, inherited: set[str], entry: set[str] | None = None, helpers: dict[str, GlobalWrites] | None = None
) -> Iterator[ast.Call]:
    """Track possible contextlib aliases in execution order, deferring only function and generator bodies."""
    delayed: dict[ast.AST, set[str]] = {}
    iterations: list[set[str]] = []
    captured_targets: dict[ast.AST, set[str]] = {}

    def defer(node: ast.AST) -> None:
        delayed.setdefault(node, set())
        if iterations:
            captured_targets[node] = set().union(*iterations)

    # Definition keys travel with aliases through branch copies and joins.
    # A key cannot be a Python identifier and belongs to one lexical scope.
    functions: dict[str, dict[str, set[str]]] = {}
    effects: dict[str, GlobalWrites] = {}
    # A nested class or comprehension body sees the enclosing function or module.
    class_globals: list[set[str]] = []
    cleanup_scopes: list[tuple[int, set[str], set[str]]] = []
    headers: dict[ast.stmt, set[str]] = {}
    # A shadowed print can itself be an alias. Treat uncertain assignments conservatively.
    builtin_print = isinstance(scope, ast.Module) and not any(
        (isinstance(part, ast.Name) and part.id == "print" and isinstance(part.ctx, ast.Store))
        or (isinstance(part, ast.arg) and part.arg == "print")
        or (isinstance(part, ast.alias) and (part.asname or part.name) in {"print", "*"})
        or getattr(part, "name", None) == "print"
        for part in ast.walk(scope)
    )
    exception_scopes: list[tuple[int, set[str]]] = []
    loop_exits: list[dict[str, set[str]]] = []
    # The root collects bindings seen by escaping closures after any cleanup.
    returns: list[set[str]] = [set()]

    def enclosing(names: set[str]) -> set[str]:
        if not class_globals:
            return names
        return {key.removeprefix("@outer:") for key in names if key.startswith("@outer:")}

    def apply_calls(targets: set[str], definite: bool, names: set[str]) -> None:
        """Resolve each helper at its call site and publish its writes before the next call."""
        outer = enclosing(names).copy()
        # A frame holds the next call to visit. Stop recursive cycles without using Python recursion.
        stack = [(key, definite, 0) for key in targets]
        active: dict[str, frozenset[str]] = {}
        captured: list[tuple[set[str], bool]] = []
        completed: dict[tuple[str, bool, frozenset[str]], set[str]] = {}
        while stack:
            key, certain, index = stack.pop()
            if not index:
                state = frozenset(outer)
                if (key, certain, state) in completed:
                    outer = completed[key, certain, state].copy()
                    continue
                active[key] = state
            summary = effects[key]
            if index < len(summary.steps):
                step = summary.steps[index]
                stack.append((key, certain, index + 1))
                if isinstance(step, GlobalBinding):
                    if certain and step.definite:
                        bind(outer, step.name, module=True)
                        # A later implicit call can restore a binding present at entry.
                        if step.name not in summary.overwritten:
                            outer.update(active[key].intersection((step.name, f"{step.name}.suppress")))
                    if step.alias:
                        record_alias(outer, step.alias, 0)
                    continue
                if isinstance(step, CallTarget):
                    callee = step.name
                    known = set(functions.get(callee, ())) & outer if callee else set()
                    captured.append((known, len(known) == 1 and f"{callee}@other" not in outer))
                    continue
                known, resolved = captured.pop()
                if not resolved:
                    outer.update(f"{name}@other" for name in functions)
                stack.extend(
                    (child, certain and step.definite and resolved, 0)
                    for child in known & effects.keys()
                    if child not in active
                )
                continue
            outer.update(f"{name}@other" for name in summary.possible)
            completed[key, certain, active.pop(key)] = outer.copy()
        publish_outer(names, outer)

    def publish_outer(names: set[str], outer: set[str]) -> None:
        """Carry module changes along class control-flow paths without publishing class locals."""
        if not class_globals:
            names.clear()
            names.update(outer)
            return
        previous = enclosing(names)
        names.difference_update(f"@outer:{key}" for key in previous)
        names.update(f"@outer:{key}" for key in outer)
        for key in previous ^ outer:
            if key.startswith("@module:"):
                binding = key.removeprefix("@module:")
                if f"@global:{binding.partition('.')[0]}" in names:
                    if key in outer:
                        names.add(binding)
                    else:
                        names.discard(binding)
                continue
            name = key.partition("@")[0].partition(".")[0]
            if key in outer:
                if f"@fallback:{name}" in names:
                    names.add(key)
            elif f"@local:{key}" not in names:
                names.discard(key)

    def bind(names: set[str], name: str, *, module: bool = False) -> None:
        if class_globals and not module and name in class_globals[-1]:
            outer = enclosing(names)
            bind(outer, name, module=True)
            publish_outer(names, outer)
            return
        if not module and f"@global:{name}" in names:
            names.difference_update((f"@outer:@module:{name}", f"@outer:@module:{name}.suppress"))
        if class_globals and not module:
            names.difference_update((f"@fallback:{name}", f"@local:{name}", f"@local:{name}.suppress"))
        names.difference_update((name, f"{name}.suppress"))
        names.difference_update(functions.get(name, {}))
        # Keep a possible untracked callee across joins, independently of known definitions.
        names.add(f"{name}@other")

    def replace_binding(names: set[str], name: str, binding: str | None, depth: int) -> None:
        """Apply imports and call effects in the namespace that owns the write."""
        if depth and name in class_globals[-1]:
            outer = enclosing(names)
            replace_binding(outer, name, binding, 0)
            publish_outer(names, outer)
            return
        bind(names, name, module=depth == 0)
        if binding is None:
            return
        if depth and f"@global:{name}" in names:
            record_alias(names, f"@outer:@module:{binding}", depth)
        record_alias(names, binding, depth)

    def record_alias(names: set[str], binding: str, depth: int) -> None:
        """Publish a possible alias without discarding other reachable bindings."""
        names.add(binding)
        if depth:
            names.add(f"@local:{binding}")
        for owner, temporary, restored in cleanup_scopes:
            if depth == owner:
                temporary.discard(binding)
                restored.add(binding)
            elif depth == 0:
                # A module write in class cleanup restores both the outer version and
                # its visible fallback. The exit intersection excludes shadowed names.
                versions = {binding, f"@outer:{binding}"}
                temporary.difference_update(versions)
                restored.update(versions)

    def alternatives(
        paths: Iterable[Iterable[ast.AST]], names: set[str], local_imports: set[str] | None
    ) -> Iterator[ast.Call]:
        """Keep any alias live on a possible exit after scanning each path from the same entry."""
        surviving: set[str] = set()
        imported: set[str] = set()
        for path in paths:
            branch = names.copy()
            imports = None if local_imports is None else local_imports.copy()
            yield from scan(path, branch, imports)
            surviving.update(branch)
            if imports:
                imported.update(imports)
        names.clear()
        names.update(surviving)
        if local_imports is not None:
            local_imports.update(imported)

    def scan_exit_suite(
        statements: list[ast.stmt], names: set[str], imports: set[str] | None, escaping: set[str]
    ) -> Iterator[ast.Call]:
        """A failure in else or a handler goes through cleanup, bypassing sibling handlers."""
        exception_scopes.append((len(class_globals), escaping))
        for statement in statements:
            if isinstance(statement, (ast.Raise, ast.Assert, ast.Expr, ast.Import, ast.ImportFrom)):
                escaping.update(names)
            yield from scan([statement], names, imports)
            if isinstance(statement, (ast.Raise, ast.Return)):
                break
        exception_scopes.pop()
        if always_raises(statements):
            escaping.update(names)
            names.clear()

    def comprehension(
        generators: list[ast.comprehension], elements: list[ast.expr], index: int, body: set[str]
    ) -> Iterator[ast.Call]:
        """Join loop entries until no new bindings reach a later iteration."""
        generator = generators[index]
        iterable = generator.iter
        if index:
            yield from scan([iterable], body, None)
        items = iterable.elts if isinstance(iterable, (ast.Tuple, ast.List, ast.Set)) else None
        if empty_iterable(iterable):
            return
        unknown_length = items is None or any(isinstance(item, ast.Starred) for item in items)
        singleton = items is not None and not unknown_length and len(items) == 1
        exits = body.copy() if unknown_length else set()
        header = body.copy()
        while True:
            entry = header.copy()
            yield from scan([generator.target], entry, None)
            for condition in generator.ifs:
                yield from scan([condition], entry, None)
                exits.update(entry)
            if index + 1 < len(generators):
                yield from comprehension(generators, elements, index + 1, entry)
            else:
                yield from scan(elements, entry, None)
            exits.update(entry)
            if singleton or entry <= header:
                break
            header.update(entry)
        body.clear()
        body.update(exits)

    def scan(nodes: Iterable[ast.AST], names: set[str], local_imports: set[str] | None) -> Iterator[ast.Call]:
        for node in nodes:
            # Expression evaluation may fail before any successful call effects or target bindings.
            if (
                exception_scopes
                and exception_scopes[-1][0] == len(class_globals)
                and isinstance(node, ast.expr)
                and not isinstance(node, (ast.Constant, ast.Name))
            ):
                exception_scopes[-1][1].update(names)
            if isinstance(node, ast.Return):
                if node.value is not None:
                    yield from scan([node.value], names, local_imports)
                returns[-1].update(names)
                names.clear()
                break
            if isinstance(node, (ast.If, ast.IfExp)):
                yield from scan([node.test], names, local_imports)
                yes, no = (node.body, node.orelse) if isinstance(node, ast.If) else ([node.body], [node.orelse])
                yield from alternatives([yes, no], names, local_imports)
            elif isinstance(node, ast.BoolOp):
                # An expression may stop after any operand.
                exits: set[str] = set()
                for value in node.values:
                    yield from scan([value], names, local_imports)
                    exits.update(names)
                names.update(exits)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                # Exit methods can suppress exceptions from the body. Keep both
                # the continuation and propagation paths for unknown managers.
                yield from scan(node.items, names, local_imports)
                suppressed: set[str] = set()
                yield from scan_exit_suite(node.body, names, local_imports, suppressed)
                names.update(suppressed)
                if exception_scopes and exception_scopes[-1][0] == len(class_globals):
                    exception_scopes[-1][1].update(suppressed)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                # An exception can leave the try suite after any prefix. Only success enters else.
                # A break or continue in this try must pass through its finally
                # before it reaches the surrounding loop or another cleanup.
                if node.finalbody:
                    returns.append(set())
                if node.finalbody and loop_exits:
                    loop_exits.append({})
                interrupted: set[str] = set()
                exception_scopes.append((len(class_globals), interrupted))
                for statement in node.body:
                    # Nested try statements publish their own exceptional exits after
                    # cleanup. Their entry bindings cannot bypass that cleanup.
                    nested = isinstance(statement, (ast.Try, ast.TryStar))
                    if not nested:
                        interrupted.update(names)
                    yield from scan([statement], names, local_imports)
                    if not nested:
                        interrupted.update(names)
                    if isinstance(statement, (ast.Return, ast.Raise)):
                        break
                exception_scopes.pop()
                reraised: set[str] = set()
                if always_raises(node.body) or any(isinstance(stmt, ast.Return) for stmt in node.body):
                    names.clear()
                else:
                    yield from scan_exit_suite(node.orelse, names, local_imports, reraised)
                # The type expression runs even on a miss. Only except* can continue
                # matching after a handler body ran, on the remainder of the group.
                handler_imports: set[str] = set()
                for handler in node.handlers:
                    if handler.type:
                        yield from scan([handler.type], interrupted, local_imports)
                    caught = interrupted.copy()
                    if handler.name:
                        bind(caught, handler.name)
                    imports = None if local_imports is None else local_imports.copy()
                    raised_here: set[str] = set()
                    yield from scan_exit_suite(handler.body, caught, imports, raised_here)
                    if handler.name:
                        bind(raised_here, handler.name)
                    reraised.update(raised_here)
                    if handler.name:
                        bind(caught, handler.name)
                    names.update(caught)
                    if imports:
                        handler_imports.update(imports)
                    # No exception can bypass an unconditional handler. A re-raise
                    # reaches cleanup with the bindings left by that handler.
                    if handler.type is None or (
                        isinstance(handler.type, ast.Name) and handler.type.id == "BaseException"
                    ):
                        interrupted.clear()
                    elif isinstance(node, ast.TryStar):
                        interrupted.update(caught, raised_here)
                if local_imports is not None:
                    local_imports.update(handler_imports)
                escaping = interrupted | reraised
                if node.finalbody:
                    # Exceptions enter finally after dispatch but do not continue beyond it.
                    pending = loop_exits.pop() if loop_exits else {}
                    returning = returns.pop()
                    entering = names.union(escaping, returning, *pending.values())
                    exceptional_only = entering - names
                    temporary = exceptional_only.copy()
                    names.update(temporary)
                    restored: set[str] = set()
                    cleanup_scopes.append((len(class_globals), temporary, restored))
                    yield from scan(node.finalbody, names, local_imports)
                    cleanup_scopes.pop()
                    # Cleanup may introduce a new alias as well as remove an old one.
                    introduced = (names - entering) | (restored & names)
                    escaping = (escaping & names) | introduced
                    if not always_raises(node.finalbody) and not isinstance(
                        node.finalbody[-1], (ast.Break, ast.Continue, ast.Return)
                    ):
                        if returning:
                            returns[-1].update(returning & names, introduced)
                        for kind, bindings in pending.items():
                            loop_exits[-1].setdefault(kind, set()).update(bindings & names, introduced)
                    names.difference_update(temporary)
                # Exceptional exits reach the enclosing handlers, not the following statement.
                if exception_scopes and exception_scopes[-1][0] == len(class_globals):
                    exception_scopes[-1][1].update(escaping)
            elif isinstance(node, ast.Match):
                yield from scan([node.subject], names, local_imports)
                remaining = names.copy()
                names.clear()
                imported: set[str] = set()
                for case in node.cases:
                    matched = remaining.copy()
                    imports = None if local_imports is None else local_imports.copy()
                    yield from scan([case.pattern], matched, imports)
                    if irrefutable(case.pattern):
                        remaining.clear()
                    if case.guard:
                        yield from scan([case.guard], matched, imports)
                        # A guard failure retains the captures but skips the body.
                        remaining.update(matched)
                    yield from scan(case.body, matched, imports)
                    names.update(matched)
                    if imports:
                        imported.update(imports)
                names.update(remaining)
                if local_imports is not None:
                    local_imports.update(imported)
            elif isinstance(node, (ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
                yield from scan(expression_children(node), names, local_imports)
                captured = node.rest if isinstance(node, ast.MatchMapping) else node.name
                if captured:
                    bind(names, captured)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                # Decorators and defaults see the enclosing bindings, even in a class.
                if not isinstance(node, ast.Lambda):
                    yield from scan(node.decorator_list, names, local_imports)
                yield from scan([node.args], names, local_imports)
                if not isinstance(node, ast.Lambda):
                    if node.returns:
                        yield from scan([node.returns], names, local_imports)
                    bind(names, node.name)
                defer(node)
                # A decorator can replace the callable. Generators and coroutines defer body entry.
                if (
                    isinstance(node, ast.FunctionDef)
                    and not node.decorator_list
                    and not class_globals
                    and not any(map(yields_in_body, node.body))
                ):
                    key = f"{node.name}@{node.lineno}:{node.col_offset}"
                    functions.setdefault(node.name, {})[key] = delayed[node]
                    names.discard(f"{node.name}@other")
                    names.add(key)
                    if isinstance(scope, ast.Module):
                        effects[key] = global_writes(node, builtin_print)
            elif isinstance(node, ast.ClassDef):
                yield from scan([*node.decorator_list, *node.bases, *node.keywords], names, local_imports)
                # Methods close over the enclosing function or module, outside this class namespace.
                outer = enclosing(names)
                body = outer | {f"@outer:{key}" for key in outer}
                # An unbound entry can still fall back to globals after a conditional shadow.
                body.update(f"@fallback:{part.id}" for part in ast.walk(node) if isinstance(part, ast.Name))
                declared = lexical_bindings(node.body).declared
                # A class global bypasses a same-named local in the enclosing function.
                # Keep the lexical environment for methods and the function continuation.
                shadowed = declared & function_locals
                for name in shadowed:
                    body.add(f"@global:{name}")
                    for key in (name, f"{name}.suppress"):
                        body.discard(key)
                        if f"@module:{key}" in outer:
                            body.add(key)
                body.update(f"@fallback:{name}" for name in declared)
                class_globals.append(declared - shadowed)
                class_failures: set[str] = set()
                yield from scan_exit_suite(node.body, body, None, class_failures)
                updated = enclosing(body)
                escaped_outer = enclosing(class_failures)
                class_globals.pop()
                if class_failures and exception_scopes:
                    failed = names.copy()
                    publish_outer(failed, escaped_outer)
                    exception_scopes[-1][1].update(failed)
                publish_outer(names, updated)
                bind(names, node.name)
            elif isinstance(node, ast.GeneratorExp):
                # Only the outermost iterable is evaluated when a generator expression is created.
                yield from scan([node.generators[0].iter], names, local_imports)
                defer(node)
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
                yield from scan([node.generators[0].iter], names, local_imports)
                # Keep iteration targets local while publishing writes by known callees.
                # Each iterable or filter that may skip the element contributes an exit.
                if "@comprehension" in names:
                    # Nested comprehensions close over iteration variables, unlike
                    # class attributes. Keep the saved outer namespace separate.
                    body = names.copy()
                else:
                    outer = enclosing(names)
                    body = outer | {f"@outer:{key}" for key in outer}
                    body.update(f"@fallback:{part.id}" for part in ast.walk(node) if isinstance(part, ast.Name))
                    body.add("@comprehension")
                # Assignment expressions bind outside all nested comprehension
                # scopes. Iteration targets remain private to the comprehension.
                class_globals.append(
                    {
                        part.target.id
                        for part in ast.walk(node)
                        if isinstance(part, ast.NamedExpr) and isinstance(part.target, ast.Name)
                    }
                )
                iterations.append(
                    {
                        part.id
                        for generator in node.generators
                        for part in ast.walk(generator.target)
                        if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)
                    }
                )
                elements = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
                yield from dict.fromkeys(comprehension(node.generators, elements, 0, body))
                updated = enclosing(body)
                iterations.pop()
                class_globals.pop()
                publish_outer(names, updated)
            elif isinstance(node, ast.AnnAssign) and node.value is None:
                if (
                    local_imports is not None
                    and isinstance(node.target, ast.Name)
                    and node.target.id not in local_imports
                ):
                    # A local annotation shadows an outer name, but does not replace a local import.
                    bind(names, node.target.id)
                elif not isinstance(node.target, ast.Name):
                    yield from scan([node.target], names, local_imports)
                yield from scan([node.annotation], names, local_imports)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                if isinstance(node, ast.While):
                    iteration: list[ast.AST] = list(node.body)
                else:
                    yield from scan([node.iter], names, local_imports)
                    iteration = [node.target, *node.body]
                # Join all back edges with the initial entry. Every extra pass
                # adds at least one name from a finite set of syntactic bindings.
                loop_exits.append({})
                # Reuse all previously reached header states on outer-loop revisits.
                # Still scan once to propagate exits into the current enclosing scopes.
                header = headers.setdefault(node, set())
                names.update(header)
                seen: set[ast.Call] = set()
                while True:
                    entry = names.copy()
                    if isinstance(node, ast.While):
                        for call in scan([node.test], entry, local_imports):
                            if call not in seen:
                                seen.add(call)
                                yield call
                    exhausted = entry.copy()
                    if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and not node.test.value:
                        break
                    for call in scan(iteration, entry, local_imports):
                        if call not in seen:
                            seen.add(call)
                            yield call
                    entry.update(loop_exits[-1].pop("continue", set()))
                    if entry <= names:
                        break
                    names.update(entry)
                header.update(names)
                jumps = loop_exits.pop()
                names.clear()
                if not (isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value):
                    names.update(exhausted)
                    yield from scan(node.orelse, names, local_imports)
                names.update(jumps.get("break", set()))
            elif isinstance(node, (ast.Break, ast.Continue)) and loop_exits:
                # Leaving finally cancels a pending exception. Carry the bindings
                # to the innermost loop exit, bypassing its else only for break.
                kind = "break" if isinstance(node, ast.Break) else "continue"
                loop_exits[-1].setdefault(kind, set()).update(names)
                names.clear()
                break
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.AugAssign)):
                # Python evaluates the right side before binding targets, unlike AST field order.
                if node.value is not None:
                    yield from scan([node.value], names, local_imports)
                yield from scan(
                    (child for child in ast.iter_child_nodes(node) if child is not node.value), names, local_imports
                )
            elif isinstance(node, (ast.ImportFrom, ast.Import)):
                for name, binding in suppression_imports(node):
                    replace_binding(names, name, binding, len(class_globals))
                    if local_imports is not None:
                        local_imports.add(name)
            else:
                if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    bind(names, node.id)
                    if class_globals and isinstance(node.ctx, ast.Del):
                        names.add(f"@fallback:{node.id}")
                        names.discard(f"{node.id}@other")
                        outer = enclosing(names)
                        names.update(outer.intersection({node.id, f"{node.id}.suppress", *functions.get(node.id, {})}))
                elif isinstance(node, ast.Call):
                    if any(broad_argument(argument) for argument in node.args) and ast.unparse(node.func) in names:
                        yield node
                    if isinstance(node.func, ast.Name):
                        # Resolve the callee first. Argument assignments occur before body entry.
                        targets = {key: live for key, live in functions.get(node.func.id, {}).items() if key in names}
                        definite = len(targets) == 1 and f"{node.func.id}@other" not in names
                        yield from scan([*node.args, *node.keywords], names, local_imports)
                        if exception_scopes and exception_scopes[-1][0] == len(class_globals):
                            exception_scopes[-1][1].update(names)
                        for live in targets.values():
                            live.update(enclosing(names))
                        if roots := targets.keys() & effects.keys():
                            apply_calls(roots, definite, names)
                    else:
                        yield from scan(expression_children(node), names, local_imports)
                    # Calls can fail inside conditions and assignment expressions,
                    # after argument side effects but before the target is bound.
                    if exception_scopes and exception_scopes[-1][0] == len(class_globals):
                        exception_scopes[-1][1].update(names)
                    continue
                yield from scan(expression_children(node), names, local_imports)

    function_locals: set[str] = set()
    names = {name for name in inherited if "@" not in name}
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        function_locals = lexical_bindings(scope.body).local_names(scope.args)
        # A call can publish a global that was absent at its own entry.
        module = entry if entry is not None else names
        names.update({f"@module:{key}" for key in module if key.partition(".")[0] in function_locals})
    if helpers:
        # Reuse the definitions visible at call time, keeping the child's local
        # bindings distinct from globals that an enclosing helper can change.
        state = entry or inherited
        for key, effect in helpers.items():
            name = key.partition("@")[0]
            if key in state and name not in function_locals:
                functions.setdefault(name, {})[key] = set()
                effects[key] = GlobalWrites(
                    effect.possible - function_locals,
                    effect.overwritten - function_locals,
                    [
                        step
                        for step in effect.steps
                        if not isinstance(step, GlobalBinding) or step.name not in function_locals
                    ],
                )
                names.add(key)
                if f"{name}@other" in state:
                    names.add(f"{name}@other")
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        # The enclosing scope has already evaluated the signature.
        for parameter in ast.iter_child_nodes(scope.args):
            if isinstance(parameter, ast.arg):
                bind(names, parameter.arg)
        yield from scan([scope.body] if isinstance(scope, ast.Lambda) else scope.body, names, set())
    elif isinstance(scope, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)):
        for index, generator in enumerate(scope.generators):
            if index:
                yield from scan([generator.iter], names, None)
            yield from scan([generator.target, *generator.ifs], names, None)
        yield from scan([scope.key, scope.value] if isinstance(scope, ast.DictComp) else [scope.elt], names, None)
    else:
        yield from scan(ast.iter_child_nodes(scope), names, None)
    for child, live in delayed.items():
        # Closure cells for comprehension targets shadow later module bindings.
        visible = names | live | returns[0]
        for target in captured_targets.get(child, set()):
            visible.difference_update((target, f"{target}.suppress"))
        yield from broad_suppressions(child, visible, live or None, effects)


def inspect_source(source: str, path: str) -> list[Finding]:
    """The findings of the Python text ``source``, of the rules that apply to ``path``."""
    tree = ast.parse(source, filename=path)
    found: list[tuple[int, str, str]] = []
    for line, name, may_be_private in definitions(tree):
        if is_private(name) and not may_be_private:
            found.append((line, "underscore-name", name))
        if name not in TECHNICAL_NAMES and UNCOMMON_WORDS & {word.lower() for word in WORD_BOUNDARY.split(name)}:
            found.append((line, "uncommon-word", name))
    if "suppress" in source:
        suppressors = {"suppress", "contextlib.suppress"}
        found.extend(
            (call.lineno, "broad-except", ast.unparse(call)) for call in broad_suppressions(tree, suppressors)
        )
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)) and is_bare_any(node.annotation):
            found.append((node.lineno, "any-annotation", ast.unparse(node)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_bare_any(node.returns):
            found.append((node.lineno, "any-annotation", f"{node.name} -> Any"))
        elif isinstance(node, ast.ExceptHandler) and is_broad(node):
            found.append((node.lineno, "broad-except", ast.unparse(node.type) if node.type else "bare except"))
        elif isinstance(node, ast.ClassDef) and not ast.get_docstring(node):
            found.append((node.lineno, "class-docstring", node.name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (name for name in imported_names(node, path) if TEST_MODULE.match(name))
            found.extend((node.lineno, "test-module-import", name) for name in list(modules)[:1])
    # Few files have a suppression, and reading the tokens of every file takes most of the time.
    tokens = tokenize.generate_tokens(io.StringIO(source).readline) if SUPPRESSION.search(source) else ()
    comments = [token for token in tokens if token.type == tokenize.COMMENT and SUPPRESSION.search(token.string)]
    found += [(comment.start[0], "suppression", comment.string) for comment in comments]
    return sorted(
        Finding(path, line, rule, subject) for line, rule, subject in found if path.startswith(RULES[rule].roots)
    )


def python_files() -> list[str]:
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.py"]
    names = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    return sorted(name for name in set(names) if name and not EXCLUDED.match(name) and (ROOT / name).is_file())


def counts(findings: Iterable[Finding]) -> Counter[tuple[str, str]]:
    return Counter((finding.rule, finding.path) for finding in findings)


def parse_baseline(text: str) -> Counter[tuple[str, str]]:
    entries: Counter[tuple[str, str]] = Counter()
    for line in text.splitlines():
        if line and not line.startswith("#"):
            rule, path, count = line.split("|")
            entries[rule, path] = int(count)
    return entries


def render_baseline(entries: Counter[tuple[str, str]]) -> str:
    header = f"# Findings from before the check existed: rule|path|most findings. Never raise one. Lower them with: {COMMAND}\n"
    return header + "".join(f"{rule}|{path}|{count}\n" for (rule, path), count in sorted(entries.items()))


def problems(findings: list[Finding], allowed: Counter[tuple[str, str]]) -> list[str]:
    """What fails: each finding of a file that has more than its count in ``allowed``."""
    actual = counts(findings)
    above = {key for key in actual if actual[key] > allowed[key]}
    lines = [finding.diagnostic() for finding in findings if (finding.rule, finding.path) in above]
    lines += [
        f"{path}: {rule}: {actual[rule, path]} findings, {allowed[rule, path]} allowed" for rule, path in sorted(above)
    ]
    return lines


def raised_totals(actual: Counter[tuple[str, str]], allowed: Counter[tuple[str, str]]) -> list[str]:
    """The rules whose total in ``actual`` is above that in ``allowed``: a baseline never takes these."""
    totals: Counter[str] = Counter()
    for (rule, _), count in actual.items():
        totals[rule] += count
    for (rule, _), count in allowed.items():
        totals[rule] -= count
    return sorted(rule for rule, difference in totals.items() if difference > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the code conventions of Reef.")
    parser.add_argument("--write", action="store_true", help="record the counts, when no rule has more findings")
    arguments = parser.parse_args()
    if not BASELINE.is_file():
        print(f"{BASELINE.relative_to(ROOT)} is missing: restore it from Git")
        return 1
    findings = [
        finding for path in python_files() for finding in inspect_source((ROOT / path).read_text("utf-8"), path)
    ]
    allowed = parse_baseline(BASELINE.read_text("utf-8"))
    raised = raised_totals(counts(findings), allowed)
    if arguments.write and not raised:
        BASELINE.write_text(render_baseline(counts(findings)), encoding="utf-8")
        allowed = counts(findings)
    failures = problems(findings, allowed)
    print("\n".join(failures) if failures else f"Code conventions passed ({len(findings)} earlier findings).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
