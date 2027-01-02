#!/usr/bin/env python3
"""Check Reef source for high-risk anti-patterns. Each message says what to write instead."""

from __future__ import annotations

import ast
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "reef"
#: The module that holds the safe forms of ``asyncio.shield`` and of waiting for a cancelled task.
CANCELLATION_MODULE = "reef/core/cancellation.py"
#: The module whose ``CallServer`` lets many connections wait to be accepted.
CALL_SERVER_MODULE = "reef/execution/sandbox/relay.py"
UNSAFE_EXTRACT_FILTERS = (None, "fully_trusted")


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    column: int
    message: str

    def diagnostic(self) -> str:
        return f"{self.path}:{self.line}:{self.column}: {self.message}"


def _dict_filter_state(node: ast.Dict) -> str:
    state = "missing"
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            if isinstance(value, ast.Dict):
                nested = _dict_filter_state(value)
                if nested != "missing":
                    state = nested
            else:
                state = "unknown"
        elif isinstance(key, ast.Constant) and key.value == "filter":
            state = "unsafe" if isinstance(value, ast.Constant) and value.value in UNSAFE_EXTRACT_FILTERS else "safe"
    return state


def _unsafe_extractall(node: ast.Call) -> bool:
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "extractall":
        return False
    state = "missing"
    for keyword in node.keywords:
        if keyword.arg == "filter":
            return isinstance(keyword.value, ast.Constant) and keyword.value.value in UNSAFE_EXTRACT_FILTERS
        if keyword.arg is None:
            if isinstance(keyword.value, ast.Dict):
                nested = _dict_filter_state(keyword.value)
                if nested == "unsafe":
                    return True
                if nested != "missing":
                    state = nested
            elif state == "missing":
                state = "unknown"
    return state in ("missing", "unsafe")


def is_splitlines(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "splitlines"


def reads_bytes(node: ast.expr) -> bool:
    """Whether ``node`` is ``data.read_bytes().splitlines()``, whose lines end only at CR and LF."""
    return isinstance(node, ast.Call) and ".read_bytes()" in ast.unparse(node.func)


def reads_json_from(node: ast.AST, target: ast.expr) -> bool:
    """Whether a ``json.loads()`` call below ``node`` reads a name that the loop ``target`` binds."""
    names = {name.id for name in ast.walk(target) if isinstance(name, ast.Name)}
    return any(
        isinstance(name, ast.Name) and name.id in names
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "json.loads"
        for name in ast.walk(call)
    )


def splits_wire_text(node: ast.AST) -> ast.expr | None:
    """The ``splitlines()`` call below ``node`` that splits decoded bytes, or whose lines ``node`` reads as JSON."""
    if isinstance(node, ast.Call) and is_splitlines(node) and ".decode(" in ast.unparse(node.func):
        return node
    loops = [node] if isinstance(node, ast.For) else getattr(node, "generators", [])
    for loop in loops:
        if is_splitlines(loop.iter) and not reads_bytes(loop.iter) and reads_json_from(node, loop.target):
            return loop.iter
    return None


def _is_time_sleep(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "sleep"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "time"
    )


def _is_asyncio_run(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "asyncio"
    )


def is_shield(node: ast.expr) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "shield" and ast.unparse(node.value) == "asyncio") or (
        isinstance(node, ast.Name) and node.id == "shield"
    )


def names_http_server(node: ast.AST) -> bool:
    """Whether ``node`` imports a server of ``http.server``, or names one through its module."""
    servers = ("HTTPServer", "ThreadingHTTPServer")
    if isinstance(node, ast.ImportFrom):
        return node.module == "http.server" and any(alias.name in servers for alias in node.names)
    return (
        isinstance(node, ast.Attribute)
        and node.attr in servers
        and ast.unparse(node.value).rpartition(".")[2] == "server"
    )


def suppresses_cancel(node: ast.Call) -> bool:
    if ast.unparse(node.func) not in ("suppress", "contextlib.suppress"):
        return False
    names = {ast.unparse(argument).rpartition(".")[2] for argument in node.args}
    return bool(names & {"CancelledError", "BaseException"})


def _direct_async_calls(func: ast.AsyncFunctionDef, predicate: Callable[[ast.Call], bool]) -> list[ast.Call]:
    found: list[ast.Call] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            # Decorators, defaults, class bases and class suites run in the enclosing scope; function bodies do not.
            outer: list[ast.AST]
            if isinstance(node, ast.ClassDef):
                outer = [*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords), *node.body]
            else:
                outer = [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
                if not isinstance(node, ast.Lambda):
                    outer = [*node.decorator_list, *outer]
            for child in outer:
                visit(child)
            return
        if isinstance(node, ast.Call) and predicate(node):
            found.append(node)
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in func.body:
        visit(statement)
    return found


def inspect_source(source: str, path: str) -> list[Finding]:
    tree = ast.parse(source, filename=path)
    findings: list[Finding] = []
    for node in ast.walk(tree):
        split = splits_wire_text(node)
        if split is not None:
            findings.append(
                Finding(
                    path,
                    split.lineno,
                    split.col_offset + 1,
                    "str.splitlines() also splits at U+2028 and U+0085, which JSON strings can hold; use "
                    'read_bytes().splitlines(), split(b"\\n") or split("\\n")',
                )
            )
        if isinstance(node, ast.Call) and _unsafe_extractall(node):
            findings.append(
                Finding(
                    path,
                    node.lineno,
                    node.col_offset + 1,
                    "extractall() must pass a safe filter= (not None or 'fully_trusted')",
                )
            )
        elif path != CANCELLATION_MODULE and isinstance(node, ast.Call) and is_shield(node.func):
            findings.append(
                Finding(
                    path,
                    node.lineno,
                    node.col_offset + 1,
                    "asyncio.shield() lets a cancelled caller leave running work behind; use run_to_end() of "
                    f"{CANCELLATION_MODULE}, or await_shared() for a task that someone else keeps",
                )
            )
        elif isinstance(node, ast.Call) and suppresses_cancel(node):
            findings.append(
                Finding(
                    path,
                    node.lineno,
                    node.col_offset + 1,
                    "suppressing CancelledError also swallows the cancel of the caller; use cancel_and_wait() of "
                    f"{CANCELLATION_MODULE}",
                )
            )
        elif path != CALL_SERVER_MODULE and names_http_server(node):
            findings.append(
                Finding(
                    path,
                    node.lineno,
                    node.col_offset + 1,
                    "the servers of http.server lose connections when more than 5 wait; use CallServer of "
                    f"{CALL_SERVER_MODULE}",
                )
            )
        elif isinstance(node, ast.AsyncFunctionDef):
            findings.extend(
                Finding(
                    path,
                    call.lineno,
                    call.col_offset + 1,
                    "time.sleep() inside async def blocks the event loop; use await asyncio.sleep()",
                )
                for call in _direct_async_calls(node, _is_time_sleep)
            )
            findings.extend(
                Finding(
                    path,
                    call.lineno,
                    call.col_offset + 1,
                    "asyncio.run() inside async def fails on a running event loop; await the coroutine instead",
                )
                for call in _direct_async_calls(node, _is_asyncio_run)
            )
    return sorted(findings)


def inspect_file(path: Path) -> list[Finding]:
    relative_path = path.relative_to(ROOT).as_posix()
    try:
        return inspect_source(path.read_text(encoding="utf-8"), relative_path)
    except (SyntaxError, UnicodeDecodeError) as error:
        print(f"{relative_path}: cannot inspect file: {error}")
        return [Finding(relative_path, 1, 1, "unparseable")]


def main() -> int:
    findings = [finding for path in sorted(SOURCE_ROOT.rglob("*.py")) for finding in inspect_file(path)]
    if findings:
        for finding in findings:
            print(finding.diagnostic())
        print("Anti-pattern policy failed.")
        return 1

    print("Anti-pattern policy passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
