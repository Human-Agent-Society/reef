"""``reef-native serve``: one resident process that runs a scenario's harness artifact and follows its head.

A mount renders a source tree for the native adapter into a fresh directory
under ``native/mounts/`` and builds a ``NativeHost`` from the rendered files.
The process boots on the source tree it mounted last (``source/`` beside the
snapshot file), else on the head's, read through
``GET /reef/harness?form=source``. It starts the capture proxy in process
and listens on a Unix socket for turns and control requests. A session holds
one ``Run`` across turns. A new head reaches the process through the artifact
poll, and its host
replaces the current one between two steps of the open turn, or at once when
no turn is open. A tree that does not render or load leaves the current host
in place. Every mount, unmount and failed mount is an event in the open
turn's session, else in ``sessions/serve.jsonl``. ``reef-native -p`` stays
the run form: one process, one turn.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import signal
import socket
import socketserver
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
from reef.harness.capture import CaptureError, CaptureProxy
from reef.harness.runners.native import SESSION_VERSION, TOOL_OUTPUT_DIR, Session, _Loop
from reef.harness.runners.native.artifact_client import (
    ArtifactClient,
    ArtifactClientError,
    ArtifactUpdateListener,
    HeadWatch,
)
from reef.harness.runners.native.enforce import Enforcer, select_enforcer
from reef.harness.runners.native.graph import GraphError, Run, run_graph
from reef.harness.runners.native.graph_loop import run_loop_module
from reef.harness.runners.native.host import NativeHost
from reef.harness.runners.native.loader import LoadError, binding_from
from reef.harness.runners.native.mounts import HostMounts
from reef.harness.runners.native.selftools import HostTool, ServeState, self_tools
from reef.harness.runners.native.serve_types import (
    _SESSION_NAME,
    DEFAULT_POLL_INTERVAL_S,
    DEFAULT_TURN_TIMEOUT_S,
    FOLLOW_MODES,
    HARNESS_SNAPSHOT_FILE,
    MOUNTS_DIR,
    SERVE_LOG,
    SOURCE_DIR,
    BuiltinToolEnforcer,
    EventLog,
    EventSink,
    ServeError,
    ServeSession,
    _Pending,
    _without_v1,
    read_artifact_info,
    read_source,
    socket_path,
    tree_layout,
    tree_of,
)
from reef.harness.runners.native.text import clean_utf8
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.harness.tree.validate import validate_patch


class _ServeLoop(_Loop):
    """One session's loop in the serve form: a queued mount lands and the wall clock is checked before each step."""

    def __init__(
        self,
        server: Server,
        session: Session,
        root: Path,
        session_dir: Path,
        header: Mapping[str, Any],
        enforcer: Enforcer,
    ) -> None:
        super().__init__(session, root, session_dir, header, enforcer=enforcer)
        self._server = server

    def before_step(self, run: Any) -> None:
        self._server.between_steps(run)


class _Conversation:
    """One session held across turns: its loop and its run, built at the first turn."""

    def __init__(self, id_: str, directory: Path) -> None:
        self.id = id_
        self.dir = directory
        self.loop: _ServeLoop | None = None
        self.run: Run | None = None


# -- the process -------------------------------------------------------------------------------------------


class Server(ServeState, ArtifactUpdateListener):
    """The resident process: the mounted host, the sessions, the proxy, the snapshot watch and the socket.

    Values of the mount queue, which ``_state_lock`` guards:

    * ``queued_mount`` is the one queued mount, or None. A newer request replaces it and settles the old one.
    * ``next_generation`` is the number of mount requests so far; each request gets the next number.
    * ``mounted_generation`` and ``failed_generation`` are the largest number of a mount that landed and of one that
      failed, or 0. Neither is larger than ``next_generation``.
    * ``replaced_head`` is a head of the watch that a newer request replaced, or None, and ``replaced_generation``
      is the number of the request that named it, or 0.
    * ``preparing_count`` is the number of manifest fetches that run now. ``stop`` waits until it is 0.
    """

    @property
    def client(self) -> ArtifactClient:
        return self._client

    def __init__(
        self,
        tree: Path,
        *,
        scenario: str,
        follow: str = "head",
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        self_tools: bool = False,
        socket_override: Path | None = None,
        reef_url: str | None = None,
        turn_timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
        token: str | None = None,
        artifact_timeout_s: float = 30.0,
    ) -> None:
        if follow not in FOLLOW_MODES:
            raise ServeError(f"--follow must be one of {', '.join(FOLLOW_MODES)}, not {follow!r}")
        if not scenario:
            raise ServeError("the scenario is required: --scenario NAME or REEF_HARNESS_SCENARIO")
        self.dest, self.native = tree_layout(tree)
        self.scenario = scenario
        self.follow = follow
        self.poll_interval_s = float(poll_interval_s)
        self.self_tools = self_tools
        self.turn_timeout_s = float(turn_timeout_s)
        self.socket_path = socket_path(tree, socket_override)
        self.sessions_dir = self.native / "sessions"
        self.mounts_dir = self.native / MOUNTS_DIR
        self.descriptor = get_adapter("native")
        self.mounts = HostMounts(self.mounts_dir, self.descriptor)
        try:
            self._installed_binding = binding_from(self.native / "models.json")
        except (OSError, ValueError, KeyError) as exc:
            raise ServeError(f"{self.native / 'models.json'} does not bind a model: {exc}") from exc
        self.reef_url = _without_v1(reef_url or self._installed_binding.base_url)
        #: An explicit token wins, then REEF_TOKEN, then the key the directory's own binding carries.
        self.token = (
            token if token is not None else (os.environ.get("REEF_TOKEN") or self._installed_binding.api_key or None)
        )
        self.binding: ModelBinding = self._installed_binding
        self._client = ArtifactClient(self.reef_url, self.token, scenario, timeout_s=artifact_timeout_s)
        #: The served artifact's source tree, and the tree the current host runs: the served one, or a trial's.
        self._tree = HarnessTree({})
        self._artifact_id: str | None = None
        self._parent_artifact_id: str | None = None
        self.queued_mount: _Pending | None = None
        self.next_generation = 0
        self.mounted_generation = 0
        self.failed_generation = 0
        #: The last head of the watch that a newer mount replaced, until a mount succeeds or the head is announced again.
        self.replaced_head: str | None = None
        #: The generation of the mount request that named ``replaced_head``; 0 before the first one.
        self.replaced_generation = 0
        self.preparing_count = 0
        self._trial: str | None = None
        self._builtin_tools: list[HostTool] = []
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()
        self.max_conversations = 256
        self._current: _Conversation | None = None
        self._deadline = 0.0
        self._turn_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.prepare_cond = threading.Condition(self._state_lock)
        self._stopped = threading.Event()
        self._started = False
        self._log: EventLog
        self._proxy: CaptureProxy
        self._watch: HeadWatch
        self._enforcer: BuiltinToolEnforcer
        self._socket_server: _SocketServer | None = None

    # -- what the self tools and the status read ---------------------------------------------------------------

    @property
    def artifact_id(self) -> str | None:
        return self._artifact_id

    @property
    def host(self) -> NativeHost:
        return self.mounts.host

    def live_tree(self) -> HarnessTree:
        """The tree the current host runs: the served one, or the trial's for the rest of a turn."""
        return self.mounts.live_tree

    def served_tree(self) -> HarnessTree:
        with self._state_lock:
            return self._tree

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "artifact_id": self._artifact_id,
                "parent_artifact_id": self._parent_artifact_id,
                "follow": self.follow,
                "files": len(self._tree.files),
                "pending_mount": (
                    None if self.queued_mount is None else next(iter(self.queued_mount.identity.values()))
                ),
                "sessions": len(self._conversations),
                "socket": str(self.socket_path),
                "self_tools": self.self_tools,
            }

    # -- lifecycle ---------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Boot: the proxy, the boot tree as a mount with source ``boot``, the snapshot watch, the socket."""
        self._refuse_second_process()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._log = EventLog(self.sessions_dir / SERVE_LOG)
        self._started = True
        try:
            self._enforcer = BuiltinToolEnforcer(select_enforcer(os.environ))
        except ValueError as exc:
            raise ServeError(str(exc)) from exc
        artifact_info = read_artifact_info(self.dest)
        artifact_id = str(artifact_info["artifact_id"]) if artifact_info.get("artifact_id") else None
        parent = str(artifact_info["parent_artifact_id"]) if artifact_info.get("parent_artifact_id") else None
        stored = read_source(self.dest) if artifact_id is not None else None
        checksum = artifact_info.get("tree_checksum")
        if stored is not None and checksum is not None and checksum != stored.checksum():
            # A stop between the two renames of ``_install`` left the tree of another artifact.
            stored = None
        manifest: Mapping[str, Any] | None = None
        if stored is None:
            # Nothing mounted here yet: the head's source tree, which the boot mount stores for the next start.
            try:
                manifest = self.client.fetch(artifact_id)
            except ArtifactClientError as exc:
                raise ServeError(
                    f"no source tree under {self.dest / SOURCE_DIR} and Reef answered none: {exc}"
                ) from exc
            stored = tree_of(manifest)
            artifact_id = str(manifest["artifact_id"])
            parent = None if manifest.get("parent_artifact_id") is None else str(manifest["parent_artifact_id"])
        self._watch = HeadWatch(self.client, self, self._log, self.poll_interval_s, mounted=artifact_id)
        self._proxy = CaptureProxy(
            self.reef_url,
            self.scenario,
            self.token,
            tags={"artifact_id": artifact_id} if artifact_id else {},
            keeps_bodies=False,
        )
        try:
            self._proxy.start()
        except CaptureError as exc:
            raise ServeError(str(exc)) from exc
        self.binding = replace(
            self._installed_binding, base_url=f"http://127.0.0.1:{self._proxy.port}", api_key=self._proxy.api_key
        )
        # A crashed process leaves its mounts behind; none of them is current.
        self.mounts.clear()
        if self.self_tools:
            self._builtin_tools = self_tools(self)
        failure = self._mount(stored, artifact_id, parent, source="boot", manifest=manifest)
        if failure is not None:
            self.stop()
            raise ServeError(f"artifact {artifact_id} does not mount: {failure['error']}")
        self._watch.start()
        self._socket_server = _SocketServer(self.socket_path, self)
        threading.Thread(target=self._socket_server.serve_forever, name="reef-native-socket", daemon=True).start()

    def _refuse_second_process(self) -> None:
        path = self.socket_path
        if not path.exists():
            return
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()  # a stale socket file: the process that owned it is gone
        else:
            raise ServeError(f"a serve process already listens at {path}")
        finally:
            probe.close()

    def wait(self) -> None:
        """Block until SIGINT or SIGTERM; the caller stops the process after."""

        def on_signal(signum: int, frame: Any) -> None:
            self._stopped.set()

        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, on_signal)
        while not self._stopped.wait(1.0):
            pass

    def stop(self) -> None:
        """Take the process down: the socket, the watch, every module's inverse, the proxy, the log."""
        with self._state_lock:
            self._stopped.set()
            queued, self.queued_mount = self.queued_mount, None
        if queued is not None:
            self.settle_mount(queued, {"mounted": False, **queued.identity, "error": "server stopped"})
        if self._socket_server is not None:
            self._socket_server.shutdown()
            self._socket_server.server_close()
            self._socket_server = None
            self.socket_path.unlink(missing_ok=True)
        if hasattr(self, "_watch"):
            self._watch.stop()
        with self.prepare_cond:
            self.prepare_cond.wait_for(lambda: self.preparing_count == 0)
        with self._turn_lock:
            self.mounts.clear()
        if hasattr(self, "_proxy"):
            self._proxy.stop()
        if self._started:
            self._log.close()
            self._started = False

    # -- requests over the socket ------------------------------------------------------------------------------

    def handle(self, request: Any, sink: EventSink) -> dict[str, Any]:
        """One request's final answer; a turn's events went to ``sink`` on the way."""
        if not isinstance(request, Mapping):
            return _error("request must be a JSON object")
        if "turn" in request:
            turn = request["turn"]
            if not isinstance(turn, Mapping) or not isinstance(turn.get("prompt"), str):
                return _error("turn must be an object with a string prompt")
            session = turn.get("session")
            if session is not None and not isinstance(session, str):
                return _error("turn session must be a string or null")
            workdir = turn.get("workdir")
            if workdir is not None and not isinstance(workdir, str):
                return _error("turn workdir must be a string")
            try:
                result = self.turn(turn["prompt"], session, Path(workdir or os.getcwd()), sink)
            except ServeError as exc:
                return _error(str(exc))
            return {"type": "turn/result", "data": result}
        if "control" in request:
            control = request["control"]
            if control == "status":
                return {"type": "control/result", "data": self.status()}
            if control == "mount":
                artifact_id = request.get("artifact_id")
                if not isinstance(artifact_id, str) or not artifact_id:
                    return _error("mount needs an artifact_id")
                return {"type": "control/result", "data": self.mount(artifact_id)}
            return _error(f"unknown control {control!r}; status or mount")
        return _error("request must carry turn or control")

    def mount(self, artifact_id: str) -> dict[str, Any]:
        """A manual mount: queue the snapshot and answer once it landed or failed."""
        pending = self._enqueue(_Pending(artifact_id, "release"))
        self._drain_if_idle()
        return pending.wait(self.turn_timeout_s + 5.0)

    # -- the head ----------------------------------------------------------------------------------------------

    def new_head(self, artifact_id: str, source: str) -> None:
        """A head the watch learned of: queued for a mount under ``head``, announced and left alone under ``pinned``."""
        if self.follow == "pinned":
            self._log.write("artifact/available", {"artifact_id": artifact_id})
            return
        # Only the id is queued here: the caller may be the proxy's relay thread, and the manifest fetch belongs
        # to the thread that mounts, so an inference answer is never held behind a round trip to reef.
        self._enqueue(_Pending(artifact_id, "release", watched=True))
        self._drain_if_idle()

    def _enqueue(self, pending: _Pending) -> _Pending:
        with self._state_lock:
            if self._stopped.is_set():
                stopped = True
                previous: _Pending | None = None
            else:
                stopped = False
                self.next_generation += 1
                pending.generation = self.next_generation
                previous, self.queued_mount = self.queued_mount, pending
        if stopped:
            self.settle_mount(pending, {"mounted": False, **pending.identity, "error": "server stopped"})
            return pending
        if previous is not None:
            self.settle_mount(
                previous,
                {
                    "mounted": False,
                    **previous.identity,
                    "error": f"superseded by {next(iter(pending.identity.values()))}",
                },
            )
        return pending

    def settle_mount(self, pending: _Pending, result: Mapping[str, Any]) -> None:
        """Answer ``pending`` with ``result``; the caller does not hold the state lock.

        The watch announces a head once. When a newer mount replaces a head of the watch and then fails, nothing
        would mount that head any more, so the watch forgets it here and the next poll announces it again."""
        with self._state_lock:
            if result["mounted"]:
                # An older mount can settle after newer requests replaced the head: only a newer one makes up for it.
                if pending.generation >= self.replaced_generation:
                    self.replaced_head = None
            else:
                self.failed_generation = max(self.failed_generation, pending.generation)
                # A fetch of an older head can fail after a newer head was replaced: the newest one counts.
                oldest_generation = max(self.mounted_generation, self.replaced_generation)
                if pending.watched and oldest_generation < pending.generation < self.next_generation:
                    self.replaced_head, self.replaced_generation = pending.artifact_id, pending.generation
            lost_head = None
            if self.failed_generation == self.next_generation:
                lost_head, self.replaced_head = self.replaced_head, None
            if lost_head is not None:
                # Under the lock, so that no newer mount lands before the watch forgets the head.
                self._watch.forget(lost_head)
        pending.settle(result)

    def log_mount_failure(self, artifact_id: str | None, source: str, error: Exception) -> None:
        """Log a failed mount. A full disk can fail the log too, and the caller must still get the failure."""
        with contextlib.suppress(OSError):
            self._log.write(
                "harness/mount-failed", {"artifact_id": artifact_id, "source": source, "error": str(error)}
            )

    def requeue(
        self, pending: _Pending, prepared: dict[str, Any] | tuple[dict[str, Any], HarnessTree]
    ) -> dict[str, Any] | None:
        """Queue ``pending`` again behind the running turn, or return the answer to settle it with.

        ``prepared`` is its ``prepare_manifest`` result. A failure there is an answer: a request queued again would
        repeat the fetch while a turn waits. So is a stop of the server, and a newer request."""
        with self._state_lock:
            if self._stopped.is_set():
                error = "server stopped"
            elif self.queued_mount is not None:
                error = f"superseded by {next(iter(self.queued_mount.identity.values()))}"
            elif pending.generation < self.next_generation or pending.generation <= self.mounted_generation:
                error = "superseded by a newer mount"
            elif isinstance(prepared, dict):
                return prepared
            else:
                self.queued_mount = pending
                return None
        return {"mounted": False, **pending.identity, "error": error}

    def _drain_if_idle(self) -> None:
        while True:
            if not self._turn_lock.acquire(blocking=False):
                return
            try:
                with self._state_lock:
                    if self._stopped.is_set() or self._trial is not None:
                        return
                    pending, self.queued_mount = self.queued_mount, None
                    if pending is not None:
                        self.preparing_count += 1
            finally:
                self._turn_lock.release()
            if pending is None:
                # A request queued between the check above and the release found the turn lock held, and its thread
                # left the drain to this one. Look at the queue again after the release.
                with self._state_lock:
                    if self._stopped.is_set() or self.queued_mount is None:
                        return
                continue

            drain_again = False
            try:
                # Fetch the manifest outside _turn_lock so turns do not wait on network I/O.
                prepared = self.prepare_manifest(pending)
                if isinstance(prepared, tuple):
                    # A requeued request mounts this manifest later without a second fetch.
                    pending.manifest = prepared[0]
                if not self._turn_lock.acquire(blocking=False):
                    refusal = self.requeue(pending, prepared)
                    if refusal is None:
                        drain_again = True
                    else:
                        self.settle_mount(pending, refusal)
                else:
                    try:
                        with self._state_lock:
                            stopped = self._stopped.is_set()
                            superseded = self.queued_mount
                            is_stale = (
                                pending.generation < self.next_generation
                                or pending.generation <= self.mounted_generation
                            )
                        if stopped:
                            self.settle_mount(
                                pending, {"mounted": False, **pending.identity, "error": "server stopped"}
                            )
                            return
                        if self._trial is not None:
                            refusal = self.requeue(pending, prepared)
                            if refusal is not None:
                                self.settle_mount(pending, refusal)
                            return
                        if superseded is not None:
                            self.settle_mount(
                                pending,
                                {
                                    "mounted": False,
                                    **pending.identity,
                                    "error": f"superseded by {next(iter(superseded.identity.values()))}",
                                },
                            )
                        elif is_stale:
                            self.settle_mount(
                                pending, {"mounted": False, **pending.identity, "error": "superseded by a newer mount"}
                            )
                        elif isinstance(prepared, dict):
                            self.settle_mount(pending, prepared)
                        else:
                            # Build under the turn lock, as a turn's own mount does: loading native modules runs their
                            # top-level code in this process, so no turn may run while they load.
                            manifest, tree = prepared
                            parent = manifest.get("parent_artifact_id")
                            failure = self._mount(
                                tree,
                                pending.artifact_id,
                                None if parent is None else str(parent),
                                source=pending.source,
                                manifest=manifest,
                                generation=pending.generation,
                            )
                            outcome = {"mounted": True, "error": None} if failure is None else failure
                            self.settle_mount(pending, {"artifact_id": pending.artifact_id, **outcome})
                        self._drain_pending()
                        # Another preparation can requeue its request between this drain and the release of the turn
                        # lock. Look at the queue again after the release, so that request does not wait for a turn.
                        drain_again = True
                    finally:
                        self._turn_lock.release()
            finally:
                with self.prepare_cond:
                    self.preparing_count -= 1
                    if self.preparing_count == 0:
                        self.prepare_cond.notify_all()
            if not drain_again:
                return

    def prepare_manifest(self, pending: _Pending) -> dict[str, Any] | tuple[dict[str, Any], HarnessTree]:
        """The manifest and the tree of ``pending``, fetched without the turn lock, or the failure to settle it with."""
        try:
            manifest = pending.fetch(self.client)
            tree = tree_of(manifest)
        except (ServeError, ArtifactClientError) as exc:
            self.log_mount_failure(pending.artifact_id, pending.source, exc)
            if isinstance(exc, ArtifactClientError) and exc.timed_out and pending.artifact_id is not None:
                # A newer mount can land during the fetch, which holds no turn lock. The next poll must not undo it.
                with self._state_lock:
                    if pending.generation > self.mounted_generation:
                        self._watch.forget(pending.artifact_id)
            return {"mounted": False, **pending.identity, "error": str(exc)}
        return manifest, tree

    def _drain_pending(self) -> None:
        """Land the newest queued mount; the caller holds the turn lock. A trial keeps its tree until the turn ends."""
        while self._trial is None:
            with self._state_lock:
                stopped = self._stopped.is_set()
                pending, self.queued_mount = self.queued_mount, None
                is_stale = pending is not None and pending.generation <= self.mounted_generation
            if pending is None:
                return
            if stopped:
                self.settle_mount(pending, {"mounted": False, **pending.identity, "error": "server stopped"})
                return
            if is_stale:
                self.settle_mount(
                    pending, {"mounted": False, **pending.identity, "error": "superseded by a newer mount"}
                )
                continue
            self.settle_mount(pending, self._mount_manifest(pending))

    def _mount_manifest(self, pending: _Pending) -> dict[str, Any]:
        try:
            manifest = pending.fetch(self.client)
            tree = tree_of(manifest)
        except (ServeError, ArtifactClientError) as exc:
            self.log_mount_failure(pending.artifact_id, pending.source, exc)
            if isinstance(exc, ArtifactClientError) and exc.timed_out and pending.artifact_id is not None:
                # Reef is busy (an evolve step holds the manifest as it holds the catalog), not gone: the next poll
                # that names this head announces it again, so the mount is retried at the interval, not forgotten.
                self._watch.forget(pending.artifact_id)
            return {"mounted": False, **pending.identity, "error": str(exc)}
        parent = manifest.get("parent_artifact_id")
        failure = self._mount(
            tree,
            pending.artifact_id,
            None if parent is None else str(parent),
            source=pending.source,
            manifest=manifest,
            generation=pending.generation,
        )
        outcome = {"mounted": True, "error": None} if failure is None else failure
        return {"artifact_id": pending.artifact_id, **outcome}

    # -- mounts ------------------------------------------------------------------------------------------------

    def _mount(
        self,
        tree: HarnessTree,
        artifact_id: str | None,
        parent_artifact_id: str | None,
        *,
        source: str,
        manifest: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        generation: int | None = None,
    ) -> dict[str, Any] | None:
        """Make ``tree`` the current host's tree; None on success, else the failure.

        The failure has the message ``error`` and the bool ``mounted``. ``mounted`` is False when the current host
        stays, and True when ``tree`` runs but could not be stored for the next start.

        ``source`` is ``boot`` or ``release`` for a served artifact, ``try`` for
        a trial and ``rollback`` for the served tree back after one. A served
        artifact with its ``manifest`` is stored for the next start.
        """
        try:
            host, directory = self.build_host(tree)
        except (RenderError, LoadError, GraphError, OSError) as exc:
            # OSError: the rendered files could not be written, for example on a full disk.
            self.log_mount_failure(artifact_id, source, exc)
            return {"mounted": False, "error": str(exc)}
        install_error = self.activate_host(
            host,
            directory,
            tree,
            artifact_id,
            parent_artifact_id,
            source=source,
            manifest=manifest,
            extra=extra,
            generation=generation,
        )
        if install_error is None:
            return None
        return {"mounted": True, "error": f"the artifact runs, but is not stored for the next start: {install_error}"}

    def activate_host(
        self,
        host: NativeHost,
        directory: Path,
        tree: HarnessTree,
        artifact_id: str | None,
        parent_artifact_id: str | None,
        *,
        source: str,
        manifest: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        generation: int | None = None,
    ) -> str | None:
        """Make ``host`` the current host, with ``tree`` built into ``directory``; the other values are those of
        ``_mount``.

        The mount holds as soon as the host is replaced, so an ``OSError`` of the later writes does not fail it.
        When the tree is not stored for the next start, the result is that error, which the mount event also has as
        ``install_error``. Else the result is None.
        """
        install_error: str | None = None
        if source == "try":
            self.mounts.enter_trial(host, directory, tree)
        else:
            self.mounts.replace(host, directory, tree)
        if source in ("boot", "release"):
            with self._state_lock:
                self._tree = tree
                self._artifact_id = artifact_id
                self._parent_artifact_id = parent_artifact_id
                if generation is not None and generation > self.mounted_generation:
                    self.mounted_generation = generation
            if artifact_id:
                self._proxy.tags["artifact_id"] = artifact_id
            else:
                self._proxy.tags.pop("artifact_id", None)
            self._watch.mounted(artifact_id)
            if manifest is not None:
                try:
                    self._install(tree, manifest)
                except (OSError, ServeError) as exc:
                    install_error = str(exc)
        with contextlib.suppress(OSError):
            self._log.write(
                "harness/mount",
                {
                    "artifact_id": artifact_id,
                    "parent_artifact_id": parent_artifact_id,
                    "source": source,
                    "files": len(tree.files),
                    **({} if install_error is None else {"install_error": install_error}),
                    **(extra or {}),
                },
            )
        return install_error

    def build_host(self, tree: HarnessTree) -> tuple[NativeHost, Path]:
        """Build a candidate host without replacing the current mount."""
        return self.mounts.build(tree, self._builtin_tools)

    def _install(self, tree: HarnessTree, manifest: Mapping[str, Any]) -> None:
        """What a restart boots from: the snapshot's source tree under ``source/`` and the snapshot file naming it."""
        staging = self.dest / f".{SOURCE_DIR}.part"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        tree.write(staging)
        # The record of an earlier Reef has no checksum. It gets the one of its tree before that tree goes, so that a
        # stop between the two renames below is seen. When this write fails, nothing is replaced.
        installed = read_artifact_info(self.dest)
        if installed and installed.get("tree_checksum") is None:
            installed_tree = read_source(self.dest)
            if installed_tree is not None:
                self.write_record({**installed, "tree_checksum": installed_tree.checksum()}).replace(
                    self.dest / HARNESS_SNAPSHOT_FILE
                )
        record = {
            "artifact_id": manifest.get("artifact_id"),
            "parent_artifact_id": manifest.get("parent_artifact_id"),
            "installed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "tree_checksum": tree.checksum(),
        }
        # Both are written in full first, so a full disk does not leave a new source under the name of the old artifact.
        staged_record = self.write_record(record)
        shutil.rmtree(self.dest / SOURCE_DIR, ignore_errors=True)
        staging.rename(self.dest / SOURCE_DIR)
        staged_record.replace(self.dest / HARNESS_SNAPSHOT_FILE)

    def write_record(self, record: Mapping[str, Any]) -> Path:
        """Write ``record`` in full beside the snapshot file, and return the path that the caller renames onto it."""
        staged_record = self.dest / f"{HARNESS_SNAPSHOT_FILE}.part"
        staged_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return staged_record

    def try_patch(self, patch: TreePatch, try_id: str) -> dict[str, Any]:
        """Mount the served tree with ``patch`` applied for the rest of the open turn; the snapshot file stays."""
        if self._current is None:
            return {"error": "no turn is open"}
        if self._trial is not None:
            self._unmount_trial()  # one trial at a time: a second try replaces the first
        served = self.served_tree()
        validation = validate_patch(served, patch, self.descriptor)
        if not validation.passed:
            return {"error": validation.message()}
        failure = self._mount(
            served.apply(patch),
            self._artifact_id,
            self._parent_artifact_id,
            source="try",
            extra={"try_id": try_id, "paths": sorted(patch.changes)},
        )
        if failure is not None:
            return {"error": failure["error"]}
        self._trial = try_id
        self._proxy.tags["trial"] = try_id
        return {"try_id": try_id, "mounted": True}

    def _unmount_trial(self) -> None:
        if self._trial is None:
            return
        try_id, self._trial = self._trial, None
        # Before the writes, which a full disk can fail: a later turn's calls must not carry the trial's tag.
        self._proxy.tags.pop("trial", None)
        if not self.mounts.exit_trial():
            self._mount(self.served_tree(), self._artifact_id, self._parent_artifact_id, source="rollback")
        else:
            self._log.write(
                "harness/mount",
                {
                    "artifact_id": self._artifact_id,
                    "parent_artifact_id": self._parent_artifact_id,
                    "source": "rollback",
                    "files": len(self.mounts.live_tree.files),
                },
            )
        self._log.write("harness/unmount", {"try_id": try_id, "artifact_id": self._artifact_id})

    # -- turns -------------------------------------------------------------------------------------------------

    def between_steps(self, run: Run) -> None:
        """At the top of every model stage: the wall clock ends the turn, then a queued mount lands on ``run``."""
        if time.monotonic() > self._deadline:
            run.end_turn({"kind": "turn-timeout", "seconds": self.turn_timeout_s}, "budget")
        self._drain_pending()
        run.host = self.host

    def _conversation(self, session_id: str | None) -> _Conversation:
        with self._state_lock:
            if session_id is None:
                session_id = secrets.token_hex(6)
                while session_id in self._conversations:
                    session_id = secrets.token_hex(6)
            conversation = self._conversations.get(session_id)
            if conversation is None:
                if (self.sessions_dir / session_id / "session.jsonl").exists():
                    # The history is on disk but not in this process; resuming as turn 1 would hide that.
                    raise ServeError(
                        f"session {session_id!r} predates this process or was evicted from memory and cannot be "
                        "continued; start a new session"
                    )
                conversation = self._conversations[session_id] = _Conversation(
                    session_id, self.sessions_dir / session_id
                )
            else:
                self._conversations.move_to_end(session_id)
            if len(self._conversations) > self.max_conversations:
                for key in list(self._conversations):
                    if len(self._conversations) <= self.max_conversations:
                        break
                    if self._conversations[key] is not self._current:
                        self._conversations.pop(key)
            return conversation

    def turn(
        self, prompt: str, session_id: str | None, workdir: Path, sink: EventSink | None = None
    ) -> dict[str, Any]:
        """One turn on one session; the events go to ``sink`` as written and the result comes back.

        The result holds the exit status, the session, the turn number, the
        final text, and ``receipts``: the receipts of the model calls the turn
        made on the served tree, in order, which a report references; the
        calls of a ``harness_try`` trial are left out.
        """
        if session_id is not None and not _SESSION_NAME.fullmatch(session_id):
            raise ServeError(f"session id {session_id!r} must match {_SESSION_NAME.pattern}")
        try:
            with self._turn_lock:
                conversation = self._conversation(session_id)
                session = ServeSession(conversation.dir / "session.jsonl", sink)
                self._current = conversation
                self._log.bind(session)
                self._deadline = time.monotonic() + self.turn_timeout_s
                run: Run | None = None
                try:
                    run = self._begin_turn(conversation, prompt, workdir, session)
                    # Read at each turn start: a mount between turns lands on the next one, and a mount inside the turn
                    # (landed by before_step) changes the host under a loop that keeps this module object until the end.
                    module = self.host.loop
                    exit_code = (
                        run_graph(run, self.host.graph("main")) if module is None else run_loop_module(run, module)
                    )
                    result = {
                        "exit": exit_code,
                        "session": conversation.id,
                        "turn": run.turn,
                        "text": run.answer,
                    }
                except Exception as exc:
                    # The host changes under a graph pinned at turn start (a mount that dropped an agent the graph
                    # names), so the turn ends in the log with the failure instead of the connection dying on it.
                    failure = {"code": "TURN_ERROR", "message": f"{type(exc).__name__}: {exc}"[:600]}
                    turn_number = run.turn if run is not None else 1
                    session.write("turn/end", {"turn": turn_number, "reason": {"kind": "error", "error": failure}})
                    result = {"exit": 1, "session": conversation.id, "turn": turn_number, "text": ""}
                finally:
                    try:
                        self._unmount_trial()
                    finally:
                        if conversation.loop is not None:
                            conversation.loop.open.clear()
                        self._log.bind(None)
                        self._current = None
                        session.close()
                        self._drain_pending()
                # The receipts of the model calls this turn made on the served tree, so its caller reports feedback
                # against them; a trial's calls answered another tree and carry the trial tag.
                result["receipts"] = [
                    capture["receipt"]
                    for capture in self._proxy.drain()
                    if capture.get("receipt") and "trial" not in capture["tags"]
                ]
        except BaseException as turn_error:
            # Also after a refused turn: a mount that a preparation put back while this turn held the lock waits for
            # this drain. A failure of the drain is logged, so the turn's own error goes to the caller.
            try:
                self._drain_if_idle()
            except Exception as exc:
                with contextlib.suppress(OSError):
                    self._log.write(
                        "harness/mount-failed", {"source": "release", "error": f"{type(exc).__name__}: {exc}"}
                    )
                raise turn_error from None
            raise
        self._drain_if_idle()
        return result

    def _begin_turn(self, conversation: _Conversation, prompt: str, workdir: Path, session: ServeSession) -> Run:
        loop, run = conversation.loop, conversation.run
        if loop is None or run is None:
            header = {
                "version": SESSION_VERSION,
                "model": self.binding.model,
                "base_url": self.binding.base_url,
                "cwd": str(workdir),
                "enforcement": self._enforcer.mode,
                "mode": "serve",
                "session": conversation.id,
                "artifact_id": self._artifact_id,
            }
            loop = _ServeLoop(self, session, self.native, conversation.dir, header, self._enforcer)
            run = Run(loop, prompt, self.binding, self.host, workdir, session=session)
            tools, hooks, module = run.tools, run.hooks, self.host.loop
            session.write(
                "session",
                {
                    **header,
                    "task": prompt,
                    "agent": "root",
                    "turn": 1,
                    "tools": sorted(tools),
                    "capabilities": {name: list(tools[name].capabilities) for name in sorted(tools)},
                    "hooks": {hook.name: event for event, listeners in hooks.items() for hook in listeners},
                    "graph": self.host.graph("main").source,
                    "loop": None if module is None else module.name,
                    "agents": sorted(self.host.agents),
                },
            )
            conversation.loop, conversation.run = loop, run
        else:
            loop.session = session
            run.session = session
            # A mount between turns built a new host; the held run reads it from this turn on.
            run.host = self.host
            run.turn += 1
            run.prompt = prompt
            run.answer = ""
            run.workdir = workdir
            run.messages.append({"role": "user", "content": prompt})
            run.step, run.tool_calls, run.tool_errors, run.step_open, run.last = 0, 0, 0, False, {}
        # Steps restart at 1 each turn, so each turn gets its own directory for complete tool outputs.
        loop.TOOL_OUTPUT_DIR = f"{TOOL_OUTPUT_DIR}/t{run.turn}"
        session.write("turn/start", {"turn": run.turn, "prompt": prompt, "cwd": str(workdir)})
        return run


def _error(message: str) -> dict[str, Any]:
    return {"type": "error", "data": {"message": message}}


# -- the socket --------------------------------------------------------------------------------------------


class _ConnectionSink(EventSink):
    """Lines to one connection; a client that went away stops the echo and never the turn."""

    def __init__(self, wfile: Any) -> None:
        self._wfile = wfile
        self.alive = True

    def send(self, line: str) -> None:
        if not self.alive:
            return
        try:
            self._wfile.write((line + "\n").encode("utf-8"))
            self._wfile.flush()
        except OSError:
            self.alive = False


class _Handler(socketserver.StreamRequestHandler):
    """One request per connection: one JSON line in, the events and the final answer out."""

    def handle(self) -> None:
        server: _SocketServer = self.server  # type: ignore[assignment]
        sink = _ConnectionSink(self.wfile)
        try:
            request = json.loads(self.rfile.readline().decode("utf-8"))
        except ValueError:
            sink.send(json.dumps(_error("request is not one JSON line")))
            return
        try:
            reply = server.reef.handle(request, sink)
        except Exception as exc:
            traceback.print_exc()
            reply = _error(f"{type(exc).__name__}: {exc}"[:600])
        sink.send(clean_utf8(json.dumps(reply, ensure_ascii=False, default=str)))


class _SocketServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, reef: Server) -> None:
        self.reef = reef
        super().__init__(str(path), _Handler)


def request(path: Path, payload: Mapping[str, Any], sink: EventSink | None = None) -> dict[str, Any]:
    """One request to a serve process: every line but the last goes to ``sink``; the last is the answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        try:
            conn.connect(str(path))
        except OSError as exc:
            raise ServeError(f"no serve process at {path}: {exc}") from exc
        conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        last: str | None = None
        with conn.makefile("r", encoding="utf-8") as lines:
            for line in lines:
                if last is not None and sink is not None:
                    sink.send(last)
                last = line.rstrip("\n")
    if last is None:
        raise ServeError("the serve process closed the connection without an answer")
    return json.loads(last)


# -- the subcommands ---------------------------------------------------------------------------------------


class _Stdout(EventSink):
    def __init__(self, quiet: bool) -> None:
        self._quiet = quiet

    def send(self, line: str) -> None:
        if not self._quiet:
            print(line, flush=True)


def serve_command(args: Any) -> int:
    try:
        server = Server(
            args.tree,
            scenario=args.scenario or "",
            follow=args.follow,
            poll_interval_s=args.poll_interval,
            self_tools=args.self_tools,
            socket_override=args.socket,
            reef_url=args.reef_url,
            turn_timeout_s=args.turn_timeout,
        )
        server.start()
    except ServeError as exc:
        print(f"reef-native serve: {exc}", file=sys.stderr)
        return 2
    print(f"reef-native serve: artifact {server.artifact_id} on {server.socket_path}", file=sys.stderr, flush=True)
    try:
        server.wait()
    finally:
        server.stop()
    return 0


def turn_command(args: Any) -> int:
    payload = {
        "turn": {"prompt": args.prompt, "session": args.session, "workdir": str(Path(args.workdir or ".").resolve())}
    }
    try:
        reply = request(socket_path(args.tree, args.socket), payload, _Stdout(args.quiet))
    except ServeError as exc:
        print(f"reef-native turn: {exc}", file=sys.stderr)
        return 2
    if reply.get("type") != "turn/result":
        print(f"reef-native turn: {(reply.get('data') or {}).get('message', reply)}", file=sys.stderr)
        return 2
    data = reply["data"]
    print(
        clean_utf8(data.get("text", "")) if args.quiet else clean_utf8(json.dumps(reply, ensure_ascii=False)),
        flush=True,
    )
    return int(data.get("exit", 1))


def control_command(args: Any) -> int:
    payload: dict[str, Any] = {"control": args.command}
    if args.command == "mount":
        payload["artifact_id"] = args.artifact_id
    try:
        reply = request(socket_path(args.tree, args.socket), payload)
    except ServeError as exc:
        print(f"reef-native {args.command}: {exc}", file=sys.stderr)
        return 2
    if reply.get("type") != "control/result":
        print(f"reef-native {args.command}: {(reply.get('data') or {}).get('message', reply)}", file=sys.stderr)
        return 2
    print(json.dumps(reply["data"], indent=2, sort_keys=True), flush=True)
    if args.command == "status":
        return 0
    # An error beside ``mounted`` says that the artifact runs, but that a restart does not bring it back.
    return 0 if reply["data"].get("mounted") and not reply["data"].get("error") else 1


def run_command(args: Any) -> int:
    if args.command == "serve":
        return serve_command(args)
    if args.command == "turn":
        return turn_command(args)
    return control_command(args)


__all__ = [
    "Server",
    "request",
    "run_command",
]
