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
import symtable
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
    """Whether a pattern always matches its subject, before evaluating a guard."""
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or irrefutable(pattern.pattern)
    return isinstance(pattern, ast.MatchOr) and any(irrefutable(part) for part in pattern.patterns)


def named_scopes(table: symtable.SymbolTable) -> Iterator[tuple[tuple[int, str], symtable.SymbolTable]]:
    """Index Python's lexical scope information for named definitions."""
    for child in table.get_children():
        if isinstance(child, (symtable.Function, symtable.Class)):
            yield (child.get_lineno(), child.get_name()), child
        yield from named_scopes(child)


def broad_suppressions(
    scope: ast.AST,
    inherited: set[str],
    bindings: dict[tuple[int, str], symtable.SymbolTable],
    module: set[str] | None = None,
) -> Iterator[ast.Call]:
    """Find broad suppress calls using lexical bindings and a single pass over each suite.

    Alternative suites retain possible aliases. Deferred bodies use their enclosing scope's final bindings.
    This rule does not infer call timing, arbitrary side effects or path reachability.
    """
    delayed: list[ast.AST] = []
    class_parents: list[tuple[set[str], set[str]]] = []
    declared_globals: set[str] = set()
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        symbols = bindings[scope.lineno, scope.name].get_symbols()
        declared_globals = {symbol.get_name() for symbol in symbols if symbol.is_declared_global()}

    def enclosing(names: set[str]) -> set[str]:
        return class_parents[-1][0] if class_parents else names

    def bind(names: set[str], name: str) -> None:
        names.difference_update((name, f"{name}.suppress"))

    def delete(names: set[str], name: str) -> None:
        bind(names, name)
        if class_parents:
            names.update(class_parents[-1][1].intersection((name, f"{name}.suppress")))

    def module_bindings(names: set[str]) -> set[str]:
        if module is None:
            return names
        result = module.copy()
        for name in declared_globals:
            bind(result, name)
            result.update(names.intersection((name, f"{name}.suppress")))
        return result

    def namespace(
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, parent: set[str], globals_at_entry: set[str]
    ) -> set[str]:
        result = parent.copy()
        for symbol in bindings[node.lineno, node.name].get_symbols():
            if symbol.is_local() or symbol.is_declared_global():
                name = symbol.get_name()
                bind(result, name)
                # Function locals start unbound. An unbound class attribute falls back to the module.
                if isinstance(node, ast.ClassDef) or symbol.is_declared_global():
                    result.update(globals_at_entry.intersection((name, f"{name}.suppress")))
        return result

    def alternatives(paths: Iterable[Iterable[ast.AST]], names: set[str]) -> Iterator[ast.Call]:
        """Keep any alias live on a possible exit after scanning each path from the same entry."""
        surviving: set[str] = set()
        for path in paths:
            branch = names.copy()
            yield from scan(path, branch)
            surviving.update(branch)
        names.clear()
        names.update(surviving)

    def scan(nodes: Iterable[ast.AST], names: set[str]) -> Iterator[ast.Call]:
        for node in nodes:
            if isinstance(node, (ast.If, ast.IfExp)):
                yield from scan([node.test], names)
                yes, no = (node.body, node.orelse) if isinstance(node, ast.If) else ([node.body], [node.orelse])
                yield from alternatives([yes, no], names)
            elif isinstance(node, ast.BoolOp):
                # An expression may stop after any operand.
                exits: set[str] = set()
                for value in node.values:
                    yield from scan([value], names)
                    exits.update(names)
                names.update(exits)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                # An exception can leave the try suite after any prefix. Only success enters else.
                interrupted = names.copy()
                for statement in node.body:
                    yield from scan([statement], names)
                    interrupted.update(names)
                yield from scan(node.orelse, names)
                for handler in node.handlers:
                    if handler.type:
                        yield from scan([handler.type], interrupted)
                    handled = interrupted.copy()
                    if handler.name:
                        bind(handled, handler.name)
                    yield from scan(handler.body, handled)
                    if handler.name:
                        delete(handled, handler.name)  # Python deletes the exception target on exit.
                    names.update(handled)
                    if isinstance(node, ast.TryStar):
                        # Several except* suites may run for the same group.
                        interrupted.update(handled)
                yield from scan(node.finalbody, names)
            elif isinstance(node, ast.Match):
                yield from scan([node.subject], names)
                remaining = names.copy()
                names.clear()
                for case in node.cases:
                    matched = remaining.copy()
                    yield from scan([case.pattern], matched)
                    if case.guard:
                        yield from scan([case.guard], matched)
                    if irrefutable(case.pattern):
                        # A false guard leaves any captures bound for the next case.
                        remaining = matched.copy() if case.guard else set()
                    yield from scan(case.body, matched)
                    names.update(matched)
                names.update(remaining)
            elif isinstance(node, (ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
                yield from scan(ast.iter_child_nodes(node), names)
                captured = node.rest if isinstance(node, ast.MatchMapping) else node.name
                if captured:
                    bind(names, captured)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                # Decorators and defaults see the enclosing bindings, even in a class.
                if not isinstance(node, ast.Lambda):
                    yield from scan(node.decorator_list, names)
                yield from scan([node.args], names)
                if not isinstance(node, ast.Lambda):
                    if node.returns:
                        yield from scan([node.returns], names)
                    bind(names, node.name)
                delayed.append(node)
            elif isinstance(node, ast.ClassDef):
                yield from scan([*node.decorator_list, *node.bases, *node.keywords], names)
                # Class attributes are visible here, but do not form a closure for nested bodies.
                parent = enclosing(names)
                active = module_bindings(parent)
                local = namespace(node, parent, active)
                fallback = active.copy()
                for symbol in bindings[node.lineno, node.name].get_symbols():
                    if symbol.is_declared_global():
                        bind(fallback, symbol.get_name())
                class_parents.append((parent, fallback))
                yield from scan(node.body, local)
                class_parents.pop()
                bind(names, node.name)
            elif isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)):
                yield from scan([node.generators[0].iter], names)
                if isinstance(node, ast.GeneratorExp):
                    delayed.append(node)
                else:
                    yield from broad_suppressions(node, enclosing(names), bindings, module)
            elif isinstance(node, ast.AnnAssign) and node.value is None:
                # A bare annotation does not replace a value already bound in this scope.
                if not isinstance(node.target, ast.Name):
                    yield from scan([node.target], names)
                yield from scan([node.annotation], names)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                if isinstance(node, ast.While):
                    yield from scan([node.test], names)
                    iteration: list[ast.AST] = list(node.body)
                else:
                    yield from scan([node.iter], names)
                    iteration = [node.target, *node.body]
                if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value:
                    yield from scan(iteration, names)
                else:
                    yield from alternatives([[], iteration], names)
                yield from scan(node.orelse, names)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.AugAssign)):
                # Python evaluates the right side before binding targets, unlike AST field order.
                if node.value is not None:
                    yield from scan([node.value], names)
                yield from scan((child for child in ast.iter_child_nodes(node) if child is not node.value), names)
            elif isinstance(node, (ast.ImportFrom, ast.Import)):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    bind(names, name)
                    if isinstance(node, ast.Import) and alias.name == "contextlib":
                        names.add(f"{name}.suppress")
                    elif isinstance(node, ast.ImportFrom) and node.module == "contextlib" and alias.name == "suppress":
                        names.add(name)
            else:
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
                    delete(names, node.id)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    bind(names, node.id)
                elif (
                    isinstance(node, ast.Call)
                    and any(broad_argument(argument) for argument in node.args)
                    and ast.unparse(node.func) in names
                ):
                    yield node
                yield from scan(ast.iter_child_nodes(node), names)

    names = inherited.copy()
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        names = namespace(scope, inherited, inherited if module is None else module)
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        # AST spellings also cover private parameters mangled by the class symbol table.
        for parameter in ast.iter_child_nodes(scope.args):
            if isinstance(parameter, ast.arg):
                bind(names, parameter.arg)
        yield from scan([scope.body] if isinstance(scope, ast.Lambda) else scope.body, names)
    elif isinstance(scope, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)):
        for index, generator in enumerate(scope.generators):
            if index:
                yield from scan([generator.iter], names)
            yield from scan([generator.target, *generator.ifs], names)
        yield from scan([scope.key, scope.value] if isinstance(scope, ast.DictComp) else [scope.elt], names)
    else:
        yield from scan(ast.iter_child_nodes(scope), names)
    for child in delayed:
        yield from broad_suppressions(child, names, bindings, module_bindings(names))


def inspect_source(source: str, path: str) -> list[Finding]:
    """The findings of the Python text ``source``, of the rules that apply to ``path``."""
    tree = ast.parse(source, filename=path)
    found: list[tuple[int, str, str]] = []
    for line, name, may_be_private in definitions(tree):
        if is_private(name) and not may_be_private:
            found.append((line, "underscore-name", name))
        if name not in TECHNICAL_NAMES and UNCOMMON_WORDS & {word.lower() for word in WORD_BOUNDARY.split(name)}:
            found.append((line, "uncommon-word", name))
    if "suppress" in source and path.startswith(RULES["broad-except"].roots):
        bindings = dict(named_scopes(symtable.symtable(source, path, "exec")))
        suppressors = {"suppress", "contextlib.suppress"}
        found.extend(
            (call.lineno, "broad-except", ast.unparse(call))
            for call in broad_suppressions(tree, suppressors, bindings)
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
