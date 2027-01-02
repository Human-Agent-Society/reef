"""Session-log readers: one per harness trajectory format.

A reader is a pure function from the descriptor's trajectory directory to an
ordered tuple of event objects; most harnesses keep plain files there, and
opencode a SQLite database. A missing directory reads as an empty trajectory
(a crashed run still yields a result); corruption raises, except for one
torn final JSONL line per file, which a mid-write crash legitimately leaves
behind (the same tolerance the commit history applies).

Subclass :class:`TrajectoryReader`, set the class attribute ``format``, implement
:meth:`TrajectoryReader.__call__`, and decorate with ``@register_trajectory_reader``::

    @register_trajectory_reader
    class MyReader(TrajectoryReader):
        format = "my-format"

        def __call__(self, path):
            ...

A reader that Reef does not bundle is named by the reference
``"package.module:ClassName"`` of its :class:`TrajectoryReader` subclass, which
:func:`reader_for` resolves.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from reef.core.plain_files import copy_plain_tree
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import resolve_plugin_class
from reef.protocol.base import JsonValue, ReefError


class TrajectoryError(ReefError):
    """A session log exists but cannot be decoded as its declared format."""


class TrajectoryReader(ABC):
    """Base class for harness trajectory readers.

    Required (subclass must set):
        ``format`` — canonical format name matched against the descriptor's
        ``trajectory_format``.

    Implement:
        ``__call__`` — read the trajectory directory and return an ordered
        tuple of event objects.

    Optionally override:
        ``to_atif`` — the run as ATIF documents for verifiers.
        ``agent_work`` — per agent name, the ``AGENT_COUNTERS`` of a run's
        events, for the step metrics of an evaluation.
    """

    format: str

    @abstractmethod
    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        """Read the trajectory directory and return ordered event objects."""

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        """The run in the trajectory directory as ATIF documents, in order (RFC #1290).

        A run gives one document for each session or conversation, in the order that they started. A compaction
        can start a new document. A format without a converter gives no documents, and so does a directory that
        holds no session.
        """
        return ()

    def agent_work(self, trajectory: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
        """The ``AGENT_COUNTERS`` of each agent in ``trajectory``, the events of a run in this format.

        A format whose reader does not count them gives none, and so does a trajectory with no session.
        """
        return {}


TRAJECTORY_READERS: dict[str, type[TrajectoryReader]] = {}
"""The bundled trajectory readers by format name, filled at import time by
:func:`register_trajectory_reader` and read by :func:`reader_for`.
"""


def register_trajectory_reader(cls: type[TrajectoryReader]) -> type[TrajectoryReader]:
    """Class decorator: register a bundled trajectory reader under its ``format``."""
    if cls.format in TRAJECTORY_READERS:
        raise ValueError(f"trajectory reader {cls.format!r} is already registered")
    TRAJECTORY_READERS[cls.format] = cls
    return cls


def reader_for(format_: str) -> TrajectoryReader:
    """The reader of the trajectory format ``format_``, made with no arguments.

    ``format_`` is a registered format name, or the ``package.module:ClassName`` reference of a
    ``TrajectoryReader`` subclass. Raise ``TrajectoryError`` for any other value: a task run reports it as a
    trajectory failure.
    """
    try:
        reader_class = resolve_plugin_class(
            format_,
            builtins=TRAJECTORY_READERS,
            base=TrajectoryReader,  # type: ignore[type-abstract]  # the base is a value; the result is concrete
            setting="trajectory format",
        )
    except PluginConfigError as exc:
        raise TrajectoryError(str(exc)) from exc
    return reader_class()


@contextmanager
def session_copy(path: Path) -> Iterator[Path]:
    """A private copy of the trajectory directory ``path`` for a reader, removed at the end. The agent can write
    ``path`` from its container or sandbox, so the copy holds no link, which the reader would follow on this host."""
    with tempfile.TemporaryDirectory(prefix="reef-sessions-") as temporary:
        copied = Path(temporary) / Path(path).name
        copy_plain_tree(Path(path), copied)
        yield copied


def parse_json(text: str | bytes) -> JsonValue:
    """The JSON value of ``text``, which an agent wrote. ``ValueError`` when it is none: bytes that are not UTF-8, as
    a write that stops inside a character leaves, text that is not JSON, and a number or a nesting over a limit."""
    try:
        return json.loads(text.decode("utf-8") if isinstance(text, bytes) else text)
    except (RecursionError, TypeError) as exc:
        raise ValueError(f"not a JSON text that Reef reads: {exc}") from exc


def mapping(value: object) -> Mapping[str, Any]:
    """``value`` when it is an object, else an empty one. An agent can write any value in its log."""
    return value if isinstance(value, Mapping) else {}


def sequence(value: object) -> Sequence[Any]:
    """``value`` when it is an array, else an empty one."""
    return value if isinstance(value, list | tuple) else ()


def token_count(value: object) -> int:
    """The whole part of ``value`` when it is a finite number, else 0."""
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else 0
    return value if isinstance(value, int) else 0


def _read_jsonl_tree(path: Path, label: str) -> tuple[dict[str, Any], ...]:
    """Every ``*.jsonl`` under ``path`` in path order, one event object per line.

    Each file tolerates one torn final line, the residue a crash mid-write
    leaves behind; a corrupt line anywhere else is an error naming ``label``.
    """
    return tuple(event for file in sorted(Path(path).rglob("*.jsonl")) for event in read_jsonl_file(file, label))


def read_jsonl_file(file: Path, label: str) -> list[dict[str, Any]]:
    """One event object per line of ``file``, with the tolerance of ``_read_jsonl_tree``."""
    events: list[dict[str, Any]] = []
    # Each line is decoded alone: only the last one can be torn, also inside a character.
    lines = file.read_bytes().removesuffix(b"\n").split(b"\n")
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            event = parse_json(line)
        except ValueError as exc:
            if index == len(lines) - 1:
                break  # torn tail from a crash mid-write; the event never landed
            raise TrajectoryError(f"{label} {file} has a corrupt event at line {index + 1}") from exc
        if not isinstance(event, dict):
            raise TrajectoryError(f"{label} {file} line {index + 1} is not an event object")
        events.append(event)
    return events


def harbor_atif(path: Path, layout: str, convert: Callable[[Path], Any]) -> tuple[dict[str, Any], ...]:
    """The ATIF document of Harbor's converter for the sessions in ``path``, or none.

    ``layout`` is where Harbor's agent keeps the sessions under its log directory, and ``convert`` takes that
    directory and gives a Harbor ``Trajectory`` or ``None``. Harbor's converters read the agent's main session.
    """
    if not Path(path).is_dir():
        return ()
    with tempfile.TemporaryDirectory(prefix="reef-atif-") as temporary:
        logs_dir = Path(temporary)
        shutil.copytree(path, logs_dir / layout, symlinks=True)
        trajectory = convert(logs_dir)
    return () if trajectory is None else (trajectory.to_json_dict(),)


def chat_document(session_id: str, agent: str, model: Any, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """An ATIF document of OpenAI chat ``messages``, with the steps that Reef makes of recorded calls."""
    from reef.core.trajectory.atif_calls import folded_steps
    from reef.core.trajectory.payloads import OPENAI_CHAT, message_entry

    return {
        "schema_version": "ATIF-v1.7",
        "session_id": session_id,
        "agent": {"name": agent, "version": "unknown", **({"model_name": model} if isinstance(model, str) else {})},
        "steps": folded_steps([message_entry(message, OPENAI_CHAT, copied=False) for message in messages]),
    }


#: What one event of a session log is to the model: its model and system prompt (``header``), a chat message
#: (``message``), or the summary that replaces the earlier steps (``compacted``).
LogItem = tuple[str, Any]


def log_documents(
    path: Path,
    agent: str,
    translate: Callable[[Mapping[str, Any]], Iterable[LogItem]],
    *,
    files: Iterable[Path] | None = None,
) -> tuple[dict[str, Any], ...]:
    """The ATIF documents of a log of ``{type, seq, time, data}`` events, as native and dsh write it.

    Each file is one session. By default, read all JSONL files under ``path`` in path order. A reader can supply the
    files of its sessions in the order to read them. A compaction starts a new document with the system prompt and
    the summary. A segment without a user or agent message gives none.
    """
    documents: list[dict[str, Any]] = []
    if files is None:
        files = sorted(Path(path).rglob("*.jsonl"))
    for file in files:
        model, system = None, None
        segments: list[list[dict[str, Any]]] = [[]]
        for event in read_jsonl_file(file, f"{agent} session"):
            for kind, value in translate(event):
                if kind == "header":
                    # dsh gives the model and the system prompt in two events.
                    model, system = value[0] or model, value[1] or system
                    if system and not any(message["role"] == "system" for message in segments[-1]):
                        segments[-1].insert(0, {"role": "system", "content": system})
                elif kind == "message":
                    segments[-1].append(value)
                else:
                    head = [{"role": "system", "content": system}] if system else []
                    segments.append([*head, {"role": "user", "content": f"Summary of the earlier steps:\n{value}"}])
        session_id = file.relative_to(path).as_posix()
        documents.extend(
            chat_document(session_id, agent, model, messages)
            for messages in segments
            if any(message["role"] != "system" for message in messages)
        )
    return tuple(documents)


def native_items(event: Mapping[str, Any]) -> list[LogItem]:
    """What one native session event is to the model (``log_documents``)."""
    data = event.get("data") or {}
    match event.get("type"):
        case "session" if data.get("task"):
            return [("message", {"role": "user", "content": data["task"]})]
        case "request/header":
            return [("header", (data.get("model"), data.get("system")))]
        case "user/message":
            return [("message", {"role": "user", "content": data.get("content")})]
        case "assistant/message":
            reasoning = {key: data[key] for key in ("reasoning_content",) if data.get(key)}
            calls = {"tool_calls": data["tool_calls"]} if data.get("tool_calls") else {}
            return [("message", {"role": "assistant", "content": data.get("content"), **reasoning, **calls})]
        case "tool/result":
            return [("message", {"role": "tool", "tool_call_id": data.get("call_id"), "content": data.get("content")})]
        case "context/compacted" if data.get("fired"):
            return [("compacted", data.get("summary", ""))]
    return []


def block_text(blocks: Any, kind: str = "text") -> str:
    """The text of the ``kind`` blocks of a dsh content list, or the value itself when it is text."""
    if isinstance(blocks, str):
        return blocks
    texts = [block.get("text") for block in blocks or () if isinstance(block, dict) and block.get("type") == kind]
    return "\n".join(text for text in texts if isinstance(text, str))


def dsh_items(event: Mapping[str, Any]) -> list[LogItem]:
    """What one dsh session event is to the model (``log_documents``)."""
    data = event.get("data") or {}
    # A message that replaces earlier ones is a tool result that dsh cut for space, or the text of a
    # compaction/summary event. The system prompt is written again after a compaction.
    is_replacement = isinstance(event.get("surfaceOp"), Mapping)
    match event.get("type"):
        case "system/message":
            return [("header", (None, block_text((data.get("message") or {}).get("content"))))]
        case "request/header":
            return [("header", (((data.get("header") or {}).get("config") or {}).get("model"), None))]
        case "user/message" | "tool/result" if is_replacement:
            return []
        case "user/message":
            return [("message", {"role": "user", "content": block_text(data.get("content"))})]
        case "assistant/message":
            blocks = (data.get("message") or {}).get("content") or []
            calls = [
                {
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": (
                            arguments
                            if isinstance(arguments := block.get("arguments"), str)
                            else json.dumps(arguments)
                        ),
                    },
                }
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "tool-call"
            ]
            message = {"role": "assistant", "content": block_text(blocks)}
            if reasoning := block_text(blocks, "reasoning"):
                message["reasoning_content"] = reasoning
            return [("message", {**message, **({"tool_calls": calls} if calls else {})})]
        case "tool/result":
            result = data.get("message") or {}
            content = block_text(result.get("content"))
            return [("message", {"role": "tool", "tool_call_id": result.get("toolCallId"), "content": content})]
        case "compaction/summary":
            return [("compacted", block_text(data.get("summary")))]
    return []


@register_trajectory_reader
class PiSessionReader(TrajectoryReader):
    """Read pi session JSONL trees: every ``*.jsonl`` under ``path``, in order."""

    format = "pi-session-jsonl"

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        return _read_jsonl_tree(path, "pi session")

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        from harbor.agents.installed.pi import Pi

        def convert(logs_dir: Path) -> Any:
            loaded = Pi(logs_dir=logs_dir)._load_trajectory()
            return None if loaded is None else loaded[0]

        return harbor_atif(path, Pi._SESSIONS_DIRECTORY, convert)

    def agent_work(self, trajectory: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
        """The counters of a pi session tree, all under ``root``: pi runs no other agent.

        A ``session`` line is one turn. An assistant message is one step, the reply of one model call, and each
        of its ``toolCall`` parts is one tool call. A ``toolResult`` message with ``isError`` is one tool error.
        A ``compaction`` or ``branch_summary`` entry carries the usage of the model call that wrote its summary.
        pi splits the input tokens that the endpoint reported into ``input``, ``cacheRead`` and ``cacheWrite``, so
        their sum is the input tokens; ``output`` is the output tokens.
        """
        work: dict[str, int] | None = None
        for event in trajectory:
            type_, message = event.get("type"), event.get("message")
            if type_ != "message" or not isinstance(message, Mapping):
                message = {}
            role = message.get("role")
            if type_ == "session":
                work = work or dict.fromkeys(AGENT_COUNTERS, 0)
                work["turns"] += 1
                continue
            if work is None:
                continue
            if role == "assistant":
                work["steps"] += 1
                parts = message.get("content")
                work["tool_calls"] += sum(
                    isinstance(part, Mapping) and part.get("type") == "toolCall" for part in sequence(parts)
                )
                usage = message.get("usage")
            elif type_ in ("compaction", "branch_summary"):
                usage = event.get("usage")
            else:
                if role == "toolResult" and message.get("isError"):
                    work["tool_errors"] += 1
                continue
            if isinstance(usage, Mapping):
                work["input_tokens"] += sum(
                    token_count(usage.get(key)) for key in ("input", "cacheRead", "cacheWrite")
                )
                work["output_tokens"] += token_count(usage.get("output"))
        return {} if work is None else {"root": work}


@register_trajectory_reader
class ClaudeSessionReader(TrajectoryReader):
    """Read Claude Code session JSONL trees: every ``*.jsonl`` under ``path``.

    Claude Code writes one transcript per session under
    ``CLAUDE_CONFIG_DIR/projects/<cwd-slug>/<session-id>.jsonl``, one event
    object per line. Sorting by relative path orders sessions by their
    project slug and id; the reader tolerates one torn final line per file,
    the residue a crash mid-write leaves behind.
    """

    format = "claude-session-jsonl"

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        return _read_jsonl_tree(path, "claude session")

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        from harbor.agents.installed.claude_code import ClaudeCode

        return harbor_atif(
            path, "sessions/projects", lambda logs_dir: ClaudeCode(logs_dir=logs_dir).convert_trajectory(logs_dir)
        )


@register_trajectory_reader
class CodexSessionReader(TrajectoryReader):
    """Read Codex run JSONL trees: every ``*.jsonl`` under ``path``.

    Codex writes runs below ``CODEX_HOME/sessions/YYYY/MM/DD``. Sorting
    by relative path preserves the date hierarchy and run id order; the
    common JSONL reader tolerates one torn final line per run.
    """

    format = "codex-session-jsonl"

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        return _read_jsonl_tree(path, "codex session")

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        from harbor.agents.installed.codex import Codex

        return harbor_atif(path, "sessions", lambda logs_dir: Codex(logs_dir=logs_dir).convert_trajectory(logs_dir))


@register_trajectory_reader
class DeepseekSessionReader(TrajectoryReader):
    """Read the latest raw JSONL generation in each DeepSeek Harness session directory, in path order.

    dsh writes ``session.jsonl`` (generation zero) or ``session.vN.jsonl`` and can keep older generations
    beside the latest one. The log starts with a ``session`` header and has one ``{type, seq, time, data}`` event per line.
    The adapter keeps the log uncompressed (dsh's default is zstd framed).
    Each event's ``data`` fields are lifted beside ``type``, ``seq`` and
    ``time``, so an ``assistant/message`` event carries its ``message`` at the
    top, where the scorers that read pi's events find it.
    """

    format = "deepseek-session-jsonl"

    @staticmethod
    def session_logs(path: Path) -> list[Path]:
        """Select the highest canonical generation number per directory, as dsh does for uncompressed sessions."""
        latest: dict[Path, tuple[int, Path]] = {}
        for file in Path(path).rglob("session*.jsonl"):
            match = re.fullmatch(r"session(?:\.v([1-9][0-9]*))?\.jsonl", file.name)
            if match is None:
                continue
            generation = int(match[1] or 0)
            # dsh accepts only JavaScript safe integers in a generation filename.
            if generation >= 2**53:
                continue
            previous = latest.get(file.parent)
            if previous is None or generation > previous[0]:
                latest[file.parent] = generation, file
        return sorted(file for _, file in latest.values())

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        events = []
        for file in self.session_logs(path):
            for event in read_jsonl_file(file, "deepseek session"):
                data = event.get("data")
                if isinstance(data, dict):
                    event = {**{key: value for key, value in event.items() if key != "data"}, **data}
                events.append(event)
        return tuple(events)

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        return log_documents(path, "dsh", dsh_items, files=self.session_logs(path))

    def agent_work(self, trajectory: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
        """The counters of a dsh session tree, all under ``root``.

        A ``session`` line is one turn, a ``step/start`` event one step and a ``tool/call`` event one tool call.
        A ``tool/result`` whose message or ``tool-result`` block has ``isError`` is one tool error. The ``usage`` of
        an ``assistant/message`` event holds the ``inputTokens`` and ``outputTokens`` that dsh reported.
        """
        work: dict[str, int] | None = None
        for event in trajectory:
            type_ = event.get("type")
            if type_ == "session":
                work = work or dict.fromkeys(AGENT_COUNTERS, 0)
                work["turns"] += 1
            elif work is None:
                continue
            elif type_ == "step/start":
                work["steps"] += 1
            elif type_ == "tool/call":
                work["tool_calls"] += 1
            elif isinstance(event.get("surfaceOp"), Mapping):
                # The event rewrites an earlier one for the context, such as a tool result that dsh cut short.
                continue
            elif type_ == "tool/result" and isinstance(message := event.get("message"), Mapping):
                # A log before version 4 has the flag in a ``tool-result`` block, a later one in the message.
                results = [
                    message,
                    *(block for block in sequence(message.get("content")) if isinstance(block, Mapping)),
                ]
                work["tool_errors"] += any(bool(result.get("isError")) for result in results)
            elif type_ == "assistant/message" and isinstance(usage := event.get("usage"), Mapping):
                work["input_tokens"] += token_count(usage.get("inputTokens"))
                work["output_tokens"] += token_count(usage.get("outputTokens"))
        return {} if work is None else {"root": work}


@register_trajectory_reader
class HermesSessionReader(TrajectoryReader):
    """Read Hermes Agent session snapshots: every ``session_*.json`` under ``path``, in path order.

    With ``sessions.write_json_snapshots`` on, hermes rewrites
    ``HERMES_HOME/sessions/session_<id>.json`` after every persistence point:
    one object holding the session facts and a ``messages`` list. Each
    snapshot becomes a ``session`` event carrying the facts, then one
    ``message`` event per message (``role``, ``content``, and for the
    assistant ``tool_calls`` and ``finish_reason``, for tool rows
    ``tool_name`` and ``tool_call_id``).
    """

    format = "hermes-session-json"

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        events: list[dict[str, Any]] = []
        for file in sorted(Path(path).rglob("session_*.json")):
            try:
                snapshot = parse_json(file.read_bytes())
            except ValueError as exc:
                raise TrajectoryError(f"hermes session {file} is not valid JSON") from exc
            messages = snapshot.pop("messages", None) if isinstance(snapshot, dict) else None
            if not isinstance(snapshot, dict) or not isinstance(messages, list):
                raise TrajectoryError(f"hermes session {file} is not a session snapshot with a messages list")
            events.append({"type": "session", **snapshot})
            for message in messages:
                if not isinstance(message, dict):
                    raise TrajectoryError(f"hermes session {file} holds a message that is not an object")
                events.append({"type": "message", **message})
        return tuple(events)

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        """One document for each snapshot, with Harbor's Hermes converter. It reads one snapshot as one line."""
        from harbor.agents.installed.hermes import Hermes

        documents = []
        with tempfile.TemporaryDirectory(prefix="reef-atif-") as logs_dir:
            agent = Hermes(logs_dir=Path(logs_dir))
            for file in sorted(Path(path).rglob("session_*.json")):
                snapshot = json.loads(file.read_text(encoding="utf-8"))
                trajectory = agent._convert_hermes_session_to_atif(json.dumps(snapshot), file.stem)
                if trajectory is not None:
                    documents.append(trajectory.to_json_dict())
        return tuple(documents)

    def agent_work(self, trajectory: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
        """The counters of hermes session snapshots, all under ``root``.

        A snapshot is one turn. An assistant message is one step, and each entry of its ``tool_calls`` is one tool
        call. Its ``usage``, when present, holds ``prompt_tokens`` and ``completion_tokens``, as Harbor's converter
        reads them. A tool message records no failure, so tool errors stay 0.
        """
        work: dict[str, int] | None = None
        for event in trajectory:
            if event.get("type") == "session":
                work = work or dict.fromkeys(AGENT_COUNTERS, 0)
                work["turns"] += 1
            elif work is not None and event.get("role") == "assistant":
                work["steps"] += 1
                work["tool_calls"] += len(calls) if isinstance(calls := event.get("tool_calls"), list) else 0
                if isinstance(usage := event.get("usage"), Mapping):
                    work["input_tokens"] += token_count(usage.get("prompt_tokens"))
                    work["output_tokens"] += token_count(usage.get("completion_tokens"))
        return {} if work is None else {"root": work}


@register_trajectory_reader
class OpencodeSessionReader(TrajectoryReader):
    """Read opencode's session database: ``opencode.db`` under ``path``, one event per message.

    opencode 1.18 keeps its sessions in SQLite in its data directory. A
    ``message`` row holds a message's facts (``role`` among them) and each
    ``part`` row one piece of a message (a text, a tool call, a step
    boundary), both as a JSON object in the ``data`` column. Each message
    becomes a ``message`` event with its ``id``, its ``sessionID`` and its
    facts, and its parts in id order as ``content``, so the final assistant
    text reads as a list of text parts, as in a pi session. opencode's ids
    grow with time, so id order is the order the run created them in, across
    every session of the run. The database opens read only, and a missing one
    reads as an empty trajectory.
    """

    format = "opencode-session-sqlite"

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        # Here, not at the top: importing reef loads this module, and the record contracts load no database module.
        import sqlite3

        database_path = Path(path).resolve() / "opencode.db"
        if not database_path.is_file():
            return ()

        def decoded(table: str, row_id: str, data: str) -> dict[str, Any]:
            try:
                value = parse_json(data)
            except ValueError as exc:
                raise TrajectoryError(f"opencode {table} {row_id} in {database_path} is not valid JSON") from exc
            if not isinstance(value, dict):
                raise TrajectoryError(f"opencode {table} {row_id} in {database_path} is not an object")
            return value

        try:
            connection = sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True)
            try:
                messages = connection.execute("SELECT id, session_id, data FROM message ORDER BY id").fetchall()
                parts = connection.execute("SELECT id, message_id, data FROM part ORDER BY id").fetchall()
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise TrajectoryError(f"opencode session database {database_path} cannot be read: {exc}") from exc
        content: dict[str, list[dict[str, Any]]] = {}
        for part_id, message_id, data in parts:
            content.setdefault(message_id, []).append({"id": part_id, **decoded("part", part_id, data)})
        return tuple(
            {
                "type": "message",
                "id": message_id,
                "sessionID": session_id,
                **decoded("message", message_id, data),
                "content": content.get(message_id, []),
            }
            for message_id, session_id, data in messages
        )

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        """One document for each session, in the order of its first message, with Harbor's OpenCode converter.

        Harbor converts the events of ``opencode run --format json``. Each event there carries one part, as the
        database holds it, so each part becomes the event that would carry it. Harbor keeps the first user message.
        """
        from harbor.agents.installed.opencode import OpenCode

        kinds = {"step-start": "step_start", "step-finish": "step_finish", "tool": "tool_use"}
        sessions: dict[str, list[dict[str, Any]]] = {}
        for message in self(path):
            events = sessions.setdefault(message["sessionID"], [])
            created = (message.get("time") or {}).get("created")
            if message.get("role") == "user":
                events.append({"type": "user", "parts": message["content"], "timestamp": created})
                continue
            for part in message["content"]:
                kind = kinds.get(part.get("type"), part.get("type"))
                events.append({"type": kind, "sessionID": message["sessionID"], "part": part, "timestamp": created})
        documents = []
        with tempfile.TemporaryDirectory(prefix="reef-atif-") as logs_dir:
            agent = OpenCode(logs_dir=Path(logs_dir))
            for events in sessions.values():
                trajectory = agent._convert_events_to_trajectory(events)
                if trajectory is not None:
                    documents.append(trajectory.to_json_dict())
        return tuple(documents)


@register_trajectory_reader
class PythonSessionReader(TrajectoryReader):
    """Read the session tree of a python adapter's program: every ``*.jsonl`` under ``path``, one event per line.

    For ATIF, each line that has a ``response`` is one model call: the request body, with the response body as
    ``response``, as Reef keeps an evaluation call. Other lines are the program's own events.
    """

    format = "python-jsonl"

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        return _read_jsonl_tree(path, "python session")

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        """One document for each conversation of the program's calls, in the order of its first call."""
        from reef.core.trajectory.atif import TrajectoryBuilder
        from reef.core.trajectory.index import conversations
        from reef.protocol.records import AgentRecord, RequestType

        calls = [
            AgentRecord(f"python-call-{index}", "python", RequestType.INFERENCE, event, float(index))
            for index, event in enumerate(event for event in self(path) if isinstance(event.get("response"), dict))
        ]
        documents = []
        for conversation in conversations(calls):
            builder = TrajectoryBuilder()
            for call in conversation:
                builder.add(call)
            documents.append(dict(builder.sample().trajectory))
        return tuple(documents)


# The readers reef.harness exports as functions.
read_pi_session = PiSessionReader()
read_opencode_session = OpencodeSessionReader()


@register_trajectory_reader
class NativeSessionReader(TrajectoryReader):
    """Read the native harness session tree: every ``*.jsonl`` under ``path``, in order, like a pi session."""

    format = "native-jsonl"

    def __call__(self, path: Path) -> tuple[dict[str, Any], ...]:
        return PiSessionReader()(path)

    def to_atif(self, path: Path) -> tuple[dict[str, Any], ...]:
        return log_documents(path, "reef-native", native_items)

    def agent_work(self, trajectory: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
        """Turns, steps, tool calls, tool errors and reported tokens per agent of a native-jsonl trajectory."""
        work: dict[str, dict[str, int]] = {}
        agent: str | None = None
        for event in trajectory:
            type_, data = event.get("type"), mapping(event.get("data"))
            if type_ == "session":
                agent = str(data.get("agent") or "root")
                work.setdefault(agent, dict.fromkeys(AGENT_COUNTERS, 0))["turns"] += 1
            elif agent is None:
                continue
            elif type_ in ("assistant/message", "context/compacted") and isinstance(data.get("usage"), Mapping):
                work[agent]["input_tokens"] += token_count(data["usage"].get("input_tokens"))
                work[agent]["output_tokens"] += token_count(data["usage"].get("output_tokens"))
            elif type_ == "step/start":
                work[agent]["steps"] += 1
            elif type_ == "tool/call":
                work[agent]["tool_calls"] += 1
            elif type_ == "tool/result" and data.get("is_error"):
                work[agent]["tool_errors"] += 1
        return work


def final_assistant_text(trajectory: Sequence[Mapping[str, Any]]) -> str | None:
    """Read the final assistant text from flat, pi, or Codex session events.

    Codex wraps Responses messages in ``response_item.payload`` with
    ``output_text`` parts; pi wraps messages in ``message`` with ``text``
    parts. A non-mapping ``message`` (an ATIF step's text) is not a wrapped
    message.
    """
    for event in reversed(trajectory):
        nested = event.get("payload") if event.get("type") == "response_item" else event.get("message")
        message = nested if isinstance(nested, Mapping) else event
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [
                part["text"]
                for part in content
                if isinstance(part, Mapping)
                and part.get("type") in ("text", "output_text")
                and isinstance(part.get("text"), str)
            ]
            if texts:
                return "\n".join(texts)
    return None


def failed_trial_error(trajectory: Sequence[Mapping[str, Any]]) -> str:
    """The error of a Harbor trial that never ran (a failed ``verifier`` row with an error), else empty."""
    for event in trajectory:
        if event.get("type") == "verifier" and event.get("failed") and event.get("error"):
            return str(event["error"])
    return ""


def root_header(trajectory: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The root's ``session`` line of a native-jsonl trajectory (the agents' files sort first); empty for other formats."""
    for event in trajectory:
        data = mapping(event.get("data"))
        if event.get("type") == "session" and str(data.get("agent") or "root") == "root":
            return data
    return {}


def stage_path(trajectory: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The root's ``stage/exit`` stage names in order and its ``turn/end`` reason kind; empty for other formats."""
    stages: list[str] = []
    reason: str | None = None
    errors: dict[str, Mapping[str, Any]] = {}
    agent: str | None = None
    for event in trajectory:
        type_, data = event.get("type"), mapping(event.get("data"))
        if type_ == "session":
            agent = str(data.get("agent") or "root")
        elif type_ == "turn/end" and agent is not None:
            details = mapping(data.get("reason"))
            kind = details.get("kind")
            if kind == "error" and isinstance(details.get("error"), Mapping):
                errors[agent] = details["error"]
            if agent == "root":
                reason = None if kind is None else str(kind)
        elif agent != "root":
            continue
        elif type_ == "stage/exit":
            stages.append(str(data.get("stage")))
    path: dict[str, Any] = {"stages": stages, "reason": reason}
    # The root's own error, else the error of an agent whose failure ended the run before the root wrote its end:
    # a subagent's model error aborts the whole run with no root turn/end.
    errored = "root" if "root" in errors else next((name for name in errors if reason is None), None)
    if errored is not None:
        path["error"] = dict(errors[errored])
        if errored != "root":
            path["errored_agent"] = errored
    return path


#: The counters a result carries per agent; the token pair is what the endpoint reported, zero when it reported none.
AGENT_COUNTERS = ("turns", "steps", "tool_calls", "tool_errors", "input_tokens", "output_tokens")


def sum_agents(runs: Iterable[Mapping[str, Mapping[str, int]]]) -> dict[str, dict[str, int]]:
    """The per-agent counters of several runs, summed per agent and sorted by agent name."""
    total: dict[str, dict[str, int]] = {}
    for work in runs:
        for agent, counts in work.items():
            sums = total.setdefault(agent, dict.fromkeys(AGENT_COUNTERS, 0))
            for key, value in counts.items():
                sums[key] = sums.get(key, 0) + value
    return {agent: total[agent] for agent in sorted(total)}
