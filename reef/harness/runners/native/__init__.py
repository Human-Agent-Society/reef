"""Reef's native coding agent: a headless single prompt loop whose tools and loop events are files of its tree.

One run is one process and one turn. The rendered native directory
(``REEF_NATIVE_DIR``) holds ``RULES.md``, ``skills/``, ``tools/``, ``hooks/``,
``graphs/``, ``agents/``, ``loops/`` and ``models.json``; the loop reads them once into a
``NativeHost`` (``reef.harness.runners.native.host``), talks to the served model
through the rendered binding, dispatches tool calls to the tool modules
through the capability enforcer ``REEF_NATIVE_ENFORCE`` selects, asks the
hook modules at four events, and appends one JSONL session the
``native-jsonl`` trajectory reader decodes. Everything the model saw is in
that log: the rendered system prompt, the tool declarations, every message,
every call, every result with what was enforced on it, and every hook
decision that changed the loop's course.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from reef_client.provider_protocol import usage_of

from reef.harness.runners.native.enforce import (
    Enforcer,
    InProcessEnforcer,
    SandboxFailedError,
    ToolFailedError,
    select_enforcer,
)
from reef.harness.runners.native.loader import HookModule, LoadError, Next, ToolModule, binding_from
from reef.harness.runs.model_binding import ModelBinding, ModelBindingError

#: Step and tool result budgets; a run also runs under the executor's wall clock.
MAX_STEPS = 12
MAX_RESULT_CHARS = 20_000
#: A result over the cap is saved whole to this directory under the workspace; the model reads the head, a
#: marker naming the file, and this many characters of tail.
TOOL_OUTPUT_DIR = ".reef/tool-output"
TOOL_OUTPUT_TAIL_CHARS = 2_000
#: Tokens one model call may generate; a local single slot server stalls every other caller behind an unbounded one.
MAX_COMPLETION_TOKENS = 4096
#: Provider attempts one step may spend and the longest wait between them, whatever a request_error hook asks.
MAX_REQUEST_ATTEMPTS = 4
MAX_RETRY_DELAY_MS = 10_000
DEFAULT_SYSTEM_PROMPT = "You are a coding agent. Use the tools to complete the task, then answer."
SESSION_VERSION = 1
#: What the loop decides at each event when no hook says otherwise.
_DEFAULTS: dict[str, dict[str, Any]] = {
    "pre_step": {"kind": "enter", "messages": []},
    "pre_execute": {"kind": "allow"},
    "request_error": {"kind": "fail"},
    "post_execute": {"kind": "accept", "contexts": []},
}


#: Matches any unpaired UTF-16 surrogate code point (U+D800..U+DFFF).
SURROGATES = re.compile(r"[\ud800-\udfff]")


def clean_utf8(text: str) -> str:
    """Return ``text`` with any unpaired UTF-16 surrogate replaced by U+FFFD, unchanged when already valid UTF-8."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return SURROGATES.sub("\ufffd", text)


class Session:
    """The trajectory: ``{type, seq, time, data}`` per line, appended and flushed as the loop goes."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")
        self._seq = 0

    def write(self, type_: str, data: Mapping[str, Any]) -> None:
        event = {"type": type_, "seq": self._seq, "time": int(time.time() * 1000), "data": dict(data)}
        self._seq += 1
        self._handle.write(clean_utf8(json.dumps(event, ensure_ascii=False, default=str)) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class _Layer(Next):
    """``next`` as one hook sees it: the layer below runs once however often it is called.

    The hook gets a copy; the pristine decision stays here for the comparison
    and the fallback, so an in-place edit is a change like any other."""

    def __init__(
        self,
        hooks: Sequence[HookModule],
        index: int,
        payload: Mapping[str, Any],
        default: Mapping[str, Any],
        trace: list[dict[str, Any]],
    ) -> None:
        self._hooks = hooks
        self._index = index
        self._payload = payload
        self._default = default
        self._trace = trace
        self._decision: dict[str, Any] | None = None
        self._handed: dict[str, Any] | None = None

    @property
    def called(self) -> bool:
        return self._decision is not None

    @property
    def decision(self) -> dict[str, Any]:
        if self._decision is None:
            self._decision = _waterfall(self._hooks, self._index, self._payload, self._default, self._trace)
        return self._decision

    def __call__(self) -> dict[str, Any]:
        if self._handed is None:
            self._handed = copy.deepcopy(self.decision)
        return self._handed


def _plain(decision: dict[str, Any]) -> dict[str, Any]:
    """A decision as the loop and the log carry it: text lists normalized, and proven JSON encodable."""
    plain: dict[str, Any] = dict(decision)
    for key in ("messages", "contexts"):
        if key in plain:
            plain[key] = _texts(plain[key])
    json.dumps(plain, default=str)
    return plain


def _waterfall(
    hooks: Sequence[HookModule],
    index: int,
    payload: Mapping[str, Any],
    default: Mapping[str, Any],
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    """Hook ``index`` decides, seeing the layer below through ``next``; the last layer is the loop's default.

    A hook owns the decision by returning without calling ``next``. A hook
    that raises, or returns anything but a plain object the log can carry,
    is skipped and the layer below stands. ``trace`` receives every hook
    whose decision differs from the one below it, so the log names who
    changed the loop's course."""
    if index == len(hooks):
        return copy.deepcopy(dict(default))
    hook = hooks[index]
    below = _Layer(hooks, index + 1, payload, default, trace)
    try:
        decision = hook.listen(copy.deepcopy(dict(payload)), below)
        if isinstance(decision, dict):
            decision = _plain(decision)
    except Exception as exc:
        trace.append({"hook": hook.name, "error": f"{type(exc).__name__}: {exc}"[:600]})
        return below.decision
    if not isinstance(decision, dict):
        return below.decision
    if not below.called or decision != below.decision:
        trace.append({"hook": hook.name, "owned": not below.called, "decision": copy.deepcopy(decision)})
    return decision


def _decide(
    session: Session, hooks: Sequence[HookModule], event: str, step: int, payload: Mapping[str, Any]
) -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    decision = _waterfall(hooks, 0, payload, _DEFAULTS[event], trace)
    for entry in trace:
        session.write("hook/error" if "error" in entry else "hook/decision", {"event": event, "step": step, **entry})
    return decision


def _texts(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str) and item] if isinstance(value, list) else []


def _complete(
    binding: ModelBinding, body: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, int] | None]:
    """One provider attempt: the assistant message and the usage it reported, or the closed MODEL_ERROR failure."""
    try:
        response = binding.complete(dict(body))
        return dict(response["choices"][0]["message"]), None, usage_of(response)
    except (ModelBindingError, KeyError, IndexError, TypeError) as exc:
        failure: dict[str, Any] = {"code": "MODEL_ERROR", "message": f"{type(exc).__name__}: {exc}"[:600]}
        if isinstance(exc, ModelBindingError) and exc.status is not None:
            failure["status"] = exc.status
        return None, failure, None


def _request(
    session: Session, binding: ModelBinding, hooks: Sequence[HookModule], body: Mapping[str, Any], step: int
) -> tuple[dict[str, Any] | None, dict[str, int] | None]:
    """The step's model call and the usage it reported, retried while a request_error hook says so;
    ``(None, None)`` once the turn ended in error."""
    for attempt in range(1, MAX_REQUEST_ATTEMPTS + 1):
        message, failure, usage = _complete(binding, body)
        if failure is None:
            return message, usage
        session.write("request/error", {"step": step, "attempt": attempt, "error": failure})
        action = _decide(session, hooks, "request_error", step, {"step": step, "attempt": attempt, "error": failure})
        if action.get("kind") == "retry" and attempt < MAX_REQUEST_ATTEMPTS:
            delay = action.get("delay_ms")
            time.sleep(
                min(float(delay) if isinstance(delay, (int, float)) and delay > 0 else 0.0, MAX_RETRY_DELAY_MS) / 1000
            )
            continue
        _abort(session, failure, attempts=attempt)
        return None, None
    return None, None


def _abort(session: Session, failure: Mapping[str, Any], turn: int = 1, **detail: Any) -> int:
    """End the turn in error: the closed failure in the log, its message on stderr, exit status 1."""
    session.write("turn/end", {"turn": turn, "reason": {"kind": "error", "error": dict(failure), **detail}})
    print(f"[reef-native] {failure['message']}", file=sys.stderr)
    return 1


def _judged(result: dict[str, Any], verdict: Mapping[str, Any]) -> dict[str, Any]:
    """The result the model sees after post_execute: blocked with feedback, replaced content, or as run."""
    if verdict.get("kind") == "block":
        feedback = clean_utf8(str(verdict.get("feedback") or "blocked by a hook"))
        return {
            "content": f"Error: {feedback}",
            "is_error": True,
            "error": {"code": "HOOK_BLOCKED", "message": feedback},
            "arguments": result.get("arguments"),
        }
    if isinstance(verdict.get("content"), str):
        return {**result, "content": clean_utf8(verdict["content"])[:MAX_RESULT_CHARS]}
    return result


def run_loop(prompt: str, root: Path, session_dir: Path, workdir: Path) -> int:
    """One turn: the tree's loop as code when it carries one, else its graph (or the seed graph) walked stage by stage."""
    from reef.harness.runners.native import graph as graphs  # late: graph.py imports this module
    from reef.harness.runners.native.host import NativeHost

    binding = binding_from(root / "models.json")
    session = Session(session_dir / "session.jsonl")
    header = {
        "version": SESSION_VERSION,
        "task": prompt,
        "model": binding.model,
        "base_url": binding.base_url,
        "cwd": str(workdir),
    }
    try:
        try:
            # The enforcer is chosen before any module of the tree runs in this process, so the tree cannot choose it.
            enforcer = select_enforcer(os.environ)
            header["enforcement"] = enforcer.mode
            host = NativeHost.from_root(root)
            graph = host.graph("main")
        except (LoadError, graphs.GraphError, ValueError) as exc:
            session.write("session", {**header, "tools": [], "hooks": {}, "graph": None, "loop": None})
            session.write("turn/start", {"turn": 1})
            return _abort(session, {"code": "LOAD_ERROR", "message": str(exc)[:600]})
        tools, hooks, module = host.tools, host.hooks, host.loop
        session.write(
            "session",
            {
                **header,
                "agent": "root",
                "turn": 1,
                "tools": sorted(tools),
                "capabilities": {name: list(tools[name].capabilities) for name in sorted(tools)},
                "hooks": {hook.name: event for event, listeners in hooks.items() for hook in listeners},
                # The graph stays named beside the loop: it is what the agents the loop calls fall back to.
                "graph": graph.source,
                "loop": None if module is None else module.name,
                "agents": sorted(host.agents),
            },
        )
        session.write("turn/start", {"turn": 1})
        loop = _Loop(session, root, session_dir, header, enforcer=enforcer)
        run = graphs.Run(loop, prompt, binding, host, workdir)
        if module is not None:
            from reef.harness.runners.native import graph_loop

            return graph_loop.run_loop_module(run, module)
        return graphs.run_graph(run, graph)
    finally:
        session.close()


def _clip(text: str, workdir: Path, full_output_path: Path | None) -> tuple[str, dict[str, Any]]:
    """What the model reads of a result over the cap: with ``full_output_path``, the whole text lands there and the model gets the head, a marker naming the file, and the tail; without it, the head alone."""
    if len(text) <= MAX_RESULT_CHARS:
        return text, {"truncated": False}
    if full_output_path is None:
        return text[:MAX_RESULT_CHARS], {"truncated": True}
    full_output_path.parent.mkdir(parents=True, exist_ok=True)
    full_output_path.write_text(text, encoding="utf-8")
    relative = full_output_path.relative_to(workdir).as_posix()
    tail = text[-TOOL_OUTPUT_TAIL_CHARS:]
    marker = f"\n... [{len(text) - MAX_RESULT_CHARS} characters omitted; the full result is in {relative}] ...\n"
    head = text[: max(0, MAX_RESULT_CHARS - len(marker) - len(tail))]
    return head + marker + tail, {"truncated": True, "output_file": relative}


def _error(code: str, message: str, arguments: Any) -> dict[str, Any]:
    """A result the model reads as an error, with one closed code."""
    clean = clean_utf8(message)
    return {
        "content": f"Error: {clean}",
        "is_error": True,
        "error": {"code": code, "message": clean},
        "arguments": arguments,
    }


def _refused(decision: Mapping[str, Any], arguments: dict[str, Any]) -> dict[str, Any] | None:
    """The result when pre_execute did not allow the call: denied with a reason, or asked with no one here to answer."""
    kind = decision.get("kind")
    if kind == "deny":
        return _error("HOOK_DENIED", str(decision.get("reason") or "denied by a hook"), arguments)
    if kind == "ask":
        reason = str(decision.get("reason") or "this call needs approval")
        return _error(
            "APPROVAL_REQUIRED", f"{reason} (headless run: no one to ask, so the call did not run)", arguments
        )
    return None


def enforcer_for(tool: ToolModule, enforcer: Enforcer | None) -> Enforcer:
    """The enforcer one call runs under: the environment's, except a built-in tool always runs in process."""
    if tool.builtin_tool or enforcer is None:
        return InProcessEnforcer()
    return enforcer


def _invoke(
    tools: Mapping[str, ToolModule],
    name: str,
    raw: str,
    workdir: Path,
    *,
    full_output_path: Path | None = None,
    gate: Callable[[ToolModule, dict[str, Any]], Mapping[str, Any]] | None = None,
    enforcer: Enforcer | None = None,
) -> dict[str, Any]:
    """One result for one call: content, is_error, and a closed error code; run only sees valid arguments the gate allowed, under the enforcer's profile."""
    try:
        arguments = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        arguments = raw

    tool = tools.get(name)
    if tool is None:
        return _error(
            "UNKNOWN_TOOL", f"unknown tool {name!r}; available: {', '.join(sorted(tools)) or 'none'}", arguments
        )
    if not isinstance(arguments, dict):
        return _error("INVALID_ARGS", "arguments must be a JSON object", arguments)
    violation = tool.validate(arguments)
    if violation is not None:
        return _error("INVALID_ARGS", violation, arguments)
    if gate is not None:
        decision = gate(tool, arguments)
        refused = _refused(decision, arguments)
        if refused is not None:
            return refused
        # An allow may rewrite the call; the rewrite meets the schema like the model's own arguments.
        if isinstance(decision.get("arguments"), dict):
            arguments = dict(decision["arguments"])
            violation = tool.validate(arguments)
            if violation is not None:
                return _error("INVALID_ARGS", f"rewritten by a hook: {violation}", arguments)
    started = time.monotonic()
    try:
        result = enforcer_for(tool, enforcer).run(tool, arguments, workdir)
    except SandboxFailedError as exc:
        return _error("SANDBOX_FAILED", str(exc), arguments)
    except ToolFailedError as exc:
        return _error("TOOL_FAILED", str(exc), arguments)
    except Exception as exc:
        return _error("TOOL_FAILED", f"{type(exc).__name__}: {exc}", arguments)
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    text = clean_utf8(text)
    content, clipped = _clip(text, workdir, full_output_path)
    return {
        "content": content,
        "is_error": False,
        "arguments": arguments,
        "meta": {"duration_ms": int((time.monotonic() - started) * 1000), **clipped},
    }


class _Loop:
    """What the stage handlers reach of this module: the session, the root, and the loop's own helpers."""

    TOOL_OUTPUT_DIR = TOOL_OUTPUT_DIR
    MAX_COMPLETION_TOKENS = MAX_COMPLETION_TOKENS

    def __init__(
        self,
        session: Session,
        root: Path,
        session_dir: Path,
        header: Mapping[str, Any] = {},
        enforcer: Enforcer | None = None,
    ) -> None:
        self.session = session
        self.root = root
        self.session_dir = session_dir
        self.header = dict(header)
        self.enforcer = enforcer or InProcessEnforcer()
        self.turns = 1
        self.open: list[Session] = []

    def open_turn(self, agent: str) -> tuple[Session, int]:
        """A session file for one agent turn, numbered in run order under ``agents/``; the root's file sorts last."""
        self.turns += 1
        session = Session(self.session_dir / "agents" / f"{self.turns:03d}-{agent}.jsonl")
        self.open.append(session)
        return session, self.turns

    def before_step(self, run: Any) -> None:
        """Called at the top of every model stage; the run form has nothing to land between steps."""

    _decide = staticmethod(_decide)
    _complete = staticmethod(_complete)
    _request = staticmethod(_request)
    _invoke = staticmethod(_invoke)
    enforcer_for = staticmethod(enforcer_for)
    _judged = staticmethod(_judged)
    _texts = staticmethod(_texts)
    _abort = staticmethod(_abort)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reef-native", description="Reef's native coding agent, one prompt per run.")
    parser.add_argument("-p", "--prompt", help="the task; the whole problem must be in it")
    parser.add_argument("-V", "--version", action="store_true", help="print the reef version and exit")
    args = parser.parse_args(argv)
    if args.version:
        from reef.core.version import __version__

        print(f"reef-native {__version__}")
        return 0
    if not args.prompt:
        parser.error("-p/--prompt is required")
    root = Path(os.environ.get("REEF_NATIVE_DIR") or "native")
    session_dir = Path(os.environ.get("REEF_NATIVE_SESSION_DIR") or root / "sessions")
    return run_loop(args.prompt, root, session_dir, Path.cwd())
