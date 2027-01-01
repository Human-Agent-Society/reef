"""Module loader, tool/hook/loop wrappers, and model-binding helpers for Reef's native coding agent."""

from __future__ import annotations

import ast
import importlib.util
import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from reef.core.errors import InternalError
from reef.harness.runners.native.enforce import Tool
from reef.harness.runners.native.graph_loop import TurnLoop
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.checks import NATIVE_EVENTS, NATIVE_LOOP_DEFAULT_MAX_STEPS, scope_bindings, validate_native_loop

#: A tool's declaration: the literal constants its module assigns, which the loop reads without running it.
TOOL_FIELDS: tuple[str, ...] = ("NAME", "DESCRIPTION", "PARAMETERS", "CAPABILITIES")
_SCALAR_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


class LoadError(InternalError):
    """A rendered tool or hook module the loop cannot use; the run ends in error instead of running without it."""


class ToolRunner(ABC):
    """What a tool module's ``run`` looks like: ``run(args, workdir) -> str``."""

    @abstractmethod
    def __call__(self, args: dict[str, Any], workdir: str, /) -> Any: ...


class Next(ABC):
    """A hook's ``next``: the decision of the layer below, computed once."""

    @abstractmethod
    def __call__(self) -> dict[str, Any]: ...


class HookListener(ABC):
    """What a hook module's ``listen`` looks like: ``listen(payload, next) -> decision``."""

    @abstractmethod
    def listen(self, payload: dict[str, Any], next_: Next, /) -> Any: ...


class ToolModule(Tool):
    """One rendered ``native_tool`` node: its declaration for the model and its ``run``."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        run: ToolRunner,
        capabilities: Sequence[str] = (),
        path: Path | None = None,
        builtin_tool: bool = False,
    ) -> None:
        self._name = name
        self.description = description
        self.parameters = dict(parameters) or {"type": "object", "properties": {}}
        self._runner = run
        self._capabilities = tuple(str(item) for item in capabilities)
        # The module file, imported only where a call runs: afresh in a sandboxing enforcer's child, or at the
        # first in process call; a tool built in code has none.
        self._path = path
        # Reef's own code rather than the tree's (the serve form's self tools): it runs in process whatever
        # enforcer the environment names, since the enforcer confines what a tree file may do.
        self.builtin_tool = builtin_tool

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> tuple[str, ...]:
        return self._capabilities

    @property
    def path(self) -> Path | None:
        return self._path

    def run(self, args: dict[str, Any], workdir: str, /) -> Any:
        return self._runner(args, workdir)

    def declaration(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    def validate(self, args: Any) -> str | None:
        """The first schema violation, checked before ``run``: required keys and top-level scalar types."""
        if not isinstance(args, dict):
            return "arguments must be a JSON object"
        properties = self.parameters.get("properties") or {}
        for key in self.parameters.get("required") or ():
            if key not in args:
                return f"missing required argument {key!r}"
        for key, value in args.items():
            expected = _SCALAR_TYPES.get(str((properties.get(key) or {}).get("type", "")))
            if expected is not None and (
                not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool)
            ):
                return f"argument {key!r} must be {properties[key]['type']}"
        return None


class HookModule(HookListener):
    """One rendered hook module and its event, invoked at the script boundary."""

    def __init__(self, name: str, event: str, module: ModuleType) -> None:
        self.name = name
        self.event = event
        self._module = module

    def listen(self, payload: dict[str, Any], next_: Next, /) -> Any:
        return self._module.listen(payload, next_)


@dataclass(frozen=True, init=False)
class LoopModule(TurnLoop):
    """One rendered ``native_loop`` node: the module whose ``run_turn(ctx)`` replaces the graph for the root turn."""

    _name: str
    #: The module file; None for a loop built in code.
    path: Path | None
    _max_steps: int
    module: ModuleType

    def __init__(self, name: str, path: Path | None, max_steps: int, module: ModuleType) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "_max_steps", max_steps)
        object.__setattr__(self, "module", module)

    @property
    def name(self) -> str:
        return self._name

    @property
    def max_steps(self) -> int:
        return self._max_steps

    def run_turn(self, ctx: Any) -> Any:
        return self.module.run_turn(ctx)


def import_module_file(path: Path, prefix: str) -> ModuleType:
    """Import one rendered module outside ``sys.modules``; a failure is a LoadError naming the file.

    The source is compiled directly rather than through the bytecode cache: a
    module rewritten in place within the same second and at the same length
    would otherwise run its previous code."""
    spec = importlib.util.spec_from_file_location(f"{prefix}_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise LoadError(f"{path.name} is not an importable module")
    module = importlib.util.module_from_spec(spec)
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # bytes: the coding cookie and BOM apply
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # a top level that exits the interpreter is the module's failure, not the loop's
        raise LoadError(f"{path.name} failed to import: {type(exc).__name__}: {exc}") from exc
    return module


def _modules(directory: Path, prefix: str) -> Iterator[tuple[Path, ModuleType]]:
    """Import every ``*.py`` in name order (hooks: they run in this process); a module that fails to import fails the run, so the tree that carries it loses."""
    for path in sorted(directory.glob("*.py")):
        yield path, import_module_file(path, prefix)


def _imported_run(path: Path) -> ModuleType:
    """The ``run`` a tool module binds once imported; a name the static read saw bound may still be missing (a branch not taken) or not callable."""
    module = import_module_file(path, "reef_native_tool")
    namespace = vars(module)
    if "run" not in namespace:
        raise LoadError(f"tool {path.name} did not bind run(args, workdir) when imported")
    if not callable(namespace["run"]):
        raise LoadError(f"tool {path.name} binds run but it is not callable")
    return module


class _ModuleRun(ToolRunner):
    """A tool module's ``run`` for the in process enforcer: imported at the first call, never at load, and once, so a top level that raised fails every later call the same way without running again."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._run: ModuleType | None = None
        self._error: LoadError | None = None

    def __call__(self, args: dict[str, Any], workdir: str, /) -> Any:
        run = self._run
        if run is None:
            with self._lock:
                if self._run is None and self._error is None:
                    try:
                        self._run = _imported_run(self._path)
                    except LoadError as exc:
                        self._error = exc
                run = self._run
            if run is None:
                # A fresh instance: raising the kept one again would grow its traceback at every call.
                raise LoadError(str(self._error)) from self._error
        return run.run(args, workdir)


def _literal(path: Path, name: str, value: ast.expr) -> Any:
    """The constant a declaration assignment carries, evaluated as a literal and never as code."""
    try:
        return ast.literal_eval(value)
    except (ValueError, TypeError) as exc:
        raise LoadError(f"tool {path.name} must declare {name} as a literal") from exc


def _module_scope(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Every node at module scope in source order: compound statement bodies and expressions are followed, function, class and lambda bodies are not."""
    # An explicit stack: a long flat operator chain is a tree as deep as it has terms.
    stack = list(nodes)[::-1]
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(list(ast.iter_child_nodes(node))[::-1])


def _target_names(target: ast.expr) -> Iterator[str]:
    """The names an assignment target binds: a name, or every name under a tuple, list or star target."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_names(element)
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)


def _bindings(node: ast.AST) -> Iterator[str]:
    """The names one node binds in the scope it sits in: a def, class or import name; an assignment, for, with, except or walrus target; a match capture."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        yield from (alias.asname or alias.name.partition(".")[0] for alias in node.names)
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            yield from _target_names(target)
    elif isinstance(node, (ast.AnnAssign, ast.For, ast.AsyncFor)):
        yield from _target_names(node.target)
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        yield from _target_names(node.optional_vars)
    elif isinstance(node, ast.NamedExpr):
        yield node.target.id
    elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name is not None:
        yield node.name
    elif isinstance(node, ast.MatchMapping) and node.rest is not None:
        yield node.rest


def tool_from_source(path: Path) -> ToolModule:
    """The tool a rendered module declares, read from its source without running it: the last module scope assignment to a declaration constant binds (compound statement bodies are followed, function and class bodies are not), and ``run`` is what the enforcer imports where the call runs."""
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))  # bytes: the coding cookie and BOM apply
    except OSError as exc:
        raise LoadError(f"{path.name} cannot be read: {type(exc).__name__}: {exc}") from exc
    except Exception as exc:  # SyntaxError, a null byte, or a RecursionError from a tree too deep to build
        raise LoadError(f"{path.name} failed to parse: {type(exc).__name__}: {exc}") from exc
    bound: set[str] = set()
    assigned: dict[str, ast.expr] = {}
    for node in _module_scope(tree.body):
        bound.update(_bindings(node))
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name) and target.id in TOOL_FIELDS:
                    assigned[target.id] = node.value
    if "run" not in bound:
        raise LoadError(f"no top level statement of {path.name} binds run(args, workdir)")
    fields = {name: _literal(path, name, value) for name, value in assigned.items()}
    parameters = fields.get("PARAMETERS", {})
    capabilities = fields.get("CAPABILITIES", ())
    return ToolModule(
        str(fields.get("NAME", path.stem)),
        str(fields.get("DESCRIPTION", "")),
        parameters if isinstance(parameters, dict) else {},
        _ModuleRun(path),
        capabilities if isinstance(capabilities, (list, tuple)) else (),
        path=path,
    )


def hook_from_module(path: Path, module: ModuleType) -> HookModule:
    """The hook a rendered module declares: ``listen`` at the ``EVENT`` the module assigns."""
    listen = getattr(module, "listen", None)
    event = str(getattr(module, "EVENT", ""))
    if not callable(listen) or event not in NATIVE_EVENTS:
        raise LoadError(f"hook {path.name} defines no listen(payload, next) at a known event")
    return HookModule(str(getattr(module, "NAME", path.stem)), event, module)


def loop_from_module(path: Path | None, module: ModuleType, options: Mapping[str, Any]) -> LoopModule:
    """The loop a rendered module declares: ``run_turn`` plus the name and budget of its admitted options."""
    name = str(options["name"])
    if not callable(getattr(module, "run_turn", None)):
        raise LoadError(f"loop {path.name if path is not None else name} defines no run_turn(ctx)")
    return LoopModule(name, path, int(options.get("max_steps", NATIVE_LOOP_DEFAULT_MAX_STEPS)), module)


def _admit_loop(path: Path, options: Mapping[str, Any]) -> Mapping[str, Any]:
    """``options`` admitted as a native_loop node, or the LoadError naming the file that carries them."""
    try:
        return validate_native_loop(options)
    except ValueError as exc:
        raise LoadError(f"loop {path.name} cannot run: {exc}") from exc


def _loop_header(path: Path, code: str) -> dict[str, Any]:
    """The ``NAME`` and ``MAX_STEPS`` literals the module assigns, read without running it.

    Any other binding of the two names at module scope is refused: the import would set what this read
    could not, and the module's top level would have run before admission saw it."""
    header: dict[str, Any] = {"name": path.stem, "code": code}
    try:
        # The bytes the import compiles: a coding cookie or a BOM reads the same here.
        tree = ast.parse(code.encode("utf-8"), path.name)
    except (SyntaxError, ValueError) as exc:
        raise LoadError(f"loop {path.name} cannot run: code does not compile: {exc}") from exc
    written: list[ast.Name] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    written.append(target)
                    if target.id == "NAME":
                        header["name"] = node.value.value
                    elif target.id == "MAX_STEPS":
                        header["max_steps"] = node.value.value
    for name, binding in scope_bindings(tree):
        if name in ("NAME", "MAX_STEPS") and not any(binding is target for target in written):
            raise LoadError(f"loop {path.name} cannot run: NAME and MAX_STEPS must be plain literal assignments")
    return header


def load_loop(loops_dir: Path) -> LoopModule | None:
    """The one ``*.py`` under ``loops/``, admitted again like an agent file; two files are a LoadError, none is None."""
    paths = sorted(loops_dir.glob("*.py")) if loops_dir.is_dir() else []
    if len(paths) > 1:
        raise LoadError(f"one loop per tree: loops/ holds {', '.join(path.name for path in paths)}")
    if not paths:
        return None
    path = paths[0]
    code = path.read_text(encoding="utf-8")
    # The text and its written header meet admission before the import runs the module; what the module binds meets it after.
    _admit_loop(path, _loop_header(path, code))
    module = import_module_file(path, "reef_native_loop")
    options = _admit_loop(
        path,
        {
            "name": str(getattr(module, "NAME", path.stem)),
            "code": code,
            "max_steps": getattr(module, "MAX_STEPS", NATIVE_LOOP_DEFAULT_MAX_STEPS),
        },
    )
    return loop_from_module(path, module, options)


def load_tools(tools_dir: Path) -> dict[str, ToolModule]:
    """Every tool read from its source in name order; no tool module runs in this process at load."""
    tools: dict[str, ToolModule] = {}
    for path in sorted(tools_dir.glob("*.py")):
        tool = tool_from_source(path)
        tools[tool.name] = tool
    return tools


def load_hooks(hooks_dir: Path) -> dict[str, list[HookModule]]:
    """Every hook under its event, in file name order: that order is the waterfall order."""
    hooks: dict[str, list[HookModule]] = {event: [] for event in NATIVE_EVENTS}
    for path, module in _modules(hooks_dir, "reef_native_hook"):
        hook = hook_from_module(path, module)
        hooks[hook.event].append(hook)
    return hooks


def load_agents(agents_dir: Path) -> dict[str, Mapping[str, Any]]:
    """Every ``*.json`` under ``agents/`` by name, admitted again here so a hand edited file cannot run unchecked."""
    from reef.harness.tree.checks import validate_native_agent

    agents: dict[str, Mapping[str, Any]] = {}
    for path in sorted(agents_dir.glob("*.json")) if agents_dir.is_dir() else []:
        try:
            options = validate_native_agent(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise LoadError(f"agent {path.name} cannot run: {exc}") from exc
        agents[str(options["name"])] = options
    return agents


def binding_from(models_path: Path) -> ModelBinding:
    data = json.loads(models_path.read_text(encoding="utf-8"))
    return ModelBinding(
        base_url=str(data["base_url"]),
        model=str(data["model"]),
        api_key=str(data.get("api_key") or ""),
        api=str(data.get("api") or "openai"),
    )


def context_window_from(models_path: Path) -> int:
    """``context_window`` in models.json (a config node with target ``models`` sets it), else the default."""
    from reef.harness.runners.native.graph import DEFAULT_CONTEXT_WINDOW  # late: graph.py imports this module

    data = json.loads(models_path.read_text(encoding="utf-8"))
    value = data.get("context_window")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return DEFAULT_CONTEXT_WINDOW
    return value
