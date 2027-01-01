"""Run selected definitions from fixed Reef revisions without importing obsolete packages.

Only use trusted, reviewed Reef revisions. As with the regular tests, this executes Python.
The caller supplies the imports and global bindings needed by the definitions under test.
"""

import __future__

import ast
import functools
import re
import subprocess
from types import SimpleNamespace


@functools.lru_cache(maxsize=64)
def source(revision: str, path: str) -> str:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("pin the complete revision of the implementation being replayed")
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], encoding="utf-8")


def functions(revision: str, path: str, names: tuple[str, ...], **bindings) -> SimpleNamespace:
    filename = f"{revision}:{path}"
    tree = ast.parse(source(revision, path), filename)
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.name in names
    ]
    missing = set(names).difference(node.name for node in definitions)
    if missing:
        raise ValueError(f"{filename} has no definitions for {sorted(missing)}")
    module = ast.Module(body=definitions, type_ignores=[])
    namespace = {"__name__": __name__, **bindings}
    exec(compile(module, filename, "exec", flags=__future__.annotations.compiler_flag), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


@functools.lru_cache(maxsize=32)
def method(revision: str, path: str, owner: str, name: str, **bindings):
    """Load one method when importing the surrounding class requires a removed backend."""
    filename = f"{revision}:{path}"
    tree = ast.parse(source(revision, path), filename)
    (cls,) = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner]
    (definition,) = [
        node for node in cls.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name
    ]
    namespace = {"__name__": __name__, **bindings}
    module = ast.Module(body=[definition], type_ignores=[])
    exec(compile(module, filename, "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]
