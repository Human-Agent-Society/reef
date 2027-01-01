"""Shared constants, errors, session/event logs, and leaf helpers for ``reef.harness.runners.native.serve``."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import stat
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef.core.errors import InternalError
from reef.harness.runners.native import Session, clean_utf8
from reef.harness.runners.native.artifact_client import ArtifactClient, EventWriter
from reef.harness.runners.native.enforce import Enforcer, InProcessEnforcer, Tool
from reef.harness.tree.tree import HarnessTree

SERVE_LOG = "serve.jsonl"
SOCKET_NAME = "serve.sock"
#: The directory under ``native/`` that holds one rendered directory per mount; only the current one stays.
MOUNTS_DIR = "mounts"
#: The snapshot file the serve process writes at the tree root: the snapshot it mounted, so a restart resumes it.
HARNESS_SNAPSHOT_FILE = ".reef-harness-release"
#: The directory beside the snapshot file that holds the mounted artifact's source tree.
SOURCE_DIR = "source"
FOLLOW_MODES = ("head", "pinned")
DEFAULT_POLL_INTERVAL_S = 60.0
DEFAULT_TURN_TIMEOUT_S = 600.0
#: Longer than this and the socket path does not fit ``sun_path``; a short one in a private directory under /tmp stands in.
MAX_SOCKET_PATH_BYTES = 100
SHORT_SOCKET_ROOT = Path("/tmp")
_SESSION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class ServeError(InternalError):
    """The serve process cannot start, or a request cannot be served; the message says why."""


class EventSink(ABC):
    """Where a turn's events are echoed line by line: the socket connection that asked for the turn."""

    @abstractmethod
    def send(self, line: str) -> None: ...


# -- the tree on disk --------------------------------------------------------------------------------------


def tree_layout(tree: Path) -> tuple[Path, Path]:
    """(the pulled tree root, where the snapshot file sits; its ``native/`` directory); the native directory itself is accepted."""
    tree = tree.resolve()
    if (tree / "native" / "models.json").is_file():
        return tree, tree / "native"
    if tree.name == "native" and (tree / "models.json").is_file():
        return tree.parent, tree
    raise ServeError(
        f"{tree} holds no native/models.json; --tree names the pulled tree, the directory that holds native/"
    )


def private_socket_directory() -> Path:
    """The directory under /tmp for the sockets of this user, made on first use. ``ServeError`` when the entry is not a
    directory that this user owns and that is closed to every other user: another user could listen in it."""
    directory = SHORT_SOCKET_ROOT / f"reef-native-{os.getuid()}"
    with contextlib.suppress(FileExistsError):  # an existing entry is checked below, whoever made it
        directory.mkdir(mode=0o700)
    entry = directory.lstat()
    if not stat.S_ISDIR(entry.st_mode) or entry.st_uid != os.getuid() or stat.S_IMODE(entry.st_mode) & 0o077:
        raise ServeError(f"{directory} is not a private directory of this user; name a socket with --socket")
    return directory


def socket_path(tree: Path, override: Path | None = None) -> Path:
    """``native/serve.sock`` under the tree, or a short path in ``private_socket_directory`` when that one does not fit
    a socket address."""
    if override is not None:
        return override
    dest, native = tree_layout(tree)
    path = native / SOCKET_NAME
    if len(str(path).encode("utf-8")) > MAX_SOCKET_PATH_BYTES:
        return private_socket_directory() / f"{hashlib.sha256(str(dest).encode('utf-8')).hexdigest()[:12]}.sock"
    return path


def read_source(dest: Path) -> HarnessTree | None:
    """The source tree of the snapshot the process mounted last; ``None`` before the first mount."""
    directory = dest / SOURCE_DIR
    if not directory.is_dir():
        return None
    try:
        return HarnessTree.read(directory)
    except ValueError as exc:
        raise ServeError(f"{directory} is not a harness tree: {exc}") from exc


def tree_of(manifest: Mapping[str, Any]) -> HarnessTree:
    """The source tree a ``form=source`` manifest carries as ``files``."""
    try:
        return HarnessTree(dict(manifest.get("files") or {}))
    except (TypeError, ValueError) as exc:
        raise ServeError(f"artifact {manifest.get('artifact_id')!r} carries no source tree: {exc}") from exc


def read_artifact_info(dest: Path) -> dict[str, Any]:
    """The snapshot file beside the tree, or an empty record when there is none or it is unreadable."""
    try:
        record = json.loads((dest / HARNESS_SNAPSHOT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(record) if isinstance(record, Mapping) else {}


def _without_v1(url: str) -> str:
    url = url.rstrip("/")
    return url.removesuffix("/v1")


def _last_text(messages: Sequence[Mapping[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant" and isinstance(message.get("content"), str):
            return str(message["content"])
    return ""


# -- sessions and the log ----------------------------------------------------------------------------------


class ServeSession(Session):
    """A session file opened for append with ``seq`` continuing, safe across threads, echoed line by line to a sink."""

    def __init__(self, path: Path, sink: EventSink | None = None) -> None:
        # seq continues where the file ends: a reader wants one contiguous sequence per file across turns.
        written = 0
        if path.is_file():
            written = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        super().__init__(path)
        self._seq = written
        self._sink = sink
        self._lock = threading.Lock()
        self.path = path

    def write(self, type_: str, data: Mapping[str, Any]) -> None:
        with self._lock:
            event = {"type": type_, "seq": self._seq, "time": int(time.time() * 1000), "data": dict(data)}
            self._seq += 1
            line = clean_utf8(json.dumps(event, ensure_ascii=False, default=str))
            self._handle.write(line + "\n")
            self._handle.flush()
            if self._sink is not None:
                self._sink.send(line)


class EventLog(EventWriter):
    """Where the process's own events land: the open turn's session while one is bound, else ``serve.jsonl``."""

    def __init__(self, path: Path) -> None:
        self._own = ServeSession(path)
        self._bound: Session | None = None
        self._lock = threading.Lock()

    def bind(self, session: Session | None) -> None:
        with self._lock:
            self._bound = session

    def write(self, type_: str, data: Mapping[str, Any]) -> None:
        with self._lock:
            (self._bound or self._own).write(type_, data)

    def close(self) -> None:
        self._own.close()


class BuiltinToolEnforcer(Enforcer):
    """A built-in tool runs in process whatever ``REEF_NATIVE_ENFORCE`` says: it is reef's code, not the tree's."""

    def __init__(self, inner: Enforcer) -> None:
        self._inner = inner
        self._local = InProcessEnforcer()

    @property
    def mode(self) -> str:
        return self._inner.mode

    @staticmethod
    def _is_builtin_tool(tool: Tool | None) -> bool:
        return bool(getattr(tool, "builtin_tool", False))

    def describe(self, tool: Tool | None) -> dict[str, Any]:
        return (self._local if self._is_builtin_tool(tool) else self._inner).describe(tool)

    def run(self, tool: Tool, arguments: dict[str, Any], workdir: Path) -> Any:
        return (self._local if self._is_builtin_tool(tool) else self._inner).run(tool, arguments, workdir)


class _Pending:
    """One queued harness mount and the answer whoever queued it waits for; the manifest is fetched when it lands.

    Values: ``artifact_id`` is the artifact to mount. ``identity`` names the mount in status and logs. ``watched`` is
    true for a head that the watch announced, and false for a mount that an operator asked for. ``source`` names who
    asked, for the log. ``manifest`` is the artifact's manifest, or None until ``Server.prepare_manifest`` fetched it.
    ``generation`` is 0 until the server first queues the mount; then it is a positive int that does not change, larger
    than that of each mount queued before. ``result`` is empty until ``settle``, which stores the answer and then sets ``_done``, so a caller
    of ``wait`` reads a complete answer. A mount is settled once.
    """

    def __init__(
        self, artifact_id: str, source: str, manifest: Mapping[str, Any] | None = None, *, watched: bool = False
    ) -> None:
        self.watched = watched
        self.manifest: dict[str, Any] | None = None if manifest is None else dict(manifest)
        self.source = source
        self.artifact_id = artifact_id
        self.generation: int = 0
        self.result: dict[str, Any] = {}
        self._done = threading.Event()

    @property
    def identity(self) -> dict[str, str]:
        """``{"artifact_id": ...}``."""
        return {"artifact_id": self.artifact_id}

    def fetch(self, client: ArtifactClient) -> dict[str, Any]:
        """The manifest to mount: the queued one, or the one Reef answers for ``artifact_id``."""
        if self.manifest is not None:
            return self.manifest
        return client.fetch(self.artifact_id)

    def settle(self, result: Mapping[str, Any]) -> None:
        self.result = dict(result)
        self._done.set()

    def wait(self, timeout_s: float) -> dict[str, Any]:
        if not self._done.wait(timeout_s):
            return {"mounted": False, **self.identity, "error": f"no mount within {timeout_s:.0f} s"}
        return self.result


__all__ = [
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_TURN_TIMEOUT_S",
    "FOLLOW_MODES",
    "HARNESS_SNAPSHOT_FILE",
    "MAX_SOCKET_PATH_BYTES",
    "MOUNTS_DIR",
    "SERVE_LOG",
    "SHORT_SOCKET_ROOT",
    "SOCKET_NAME",
    "SOURCE_DIR",
    "BuiltinToolEnforcer",
    "EventLog",
    "EventSink",
    "ServeError",
    "ServeSession",
    "private_socket_directory",
    "read_artifact_info",
    "read_source",
    "socket_path",
    "tree_layout",
    "tree_of",
]
