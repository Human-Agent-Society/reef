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
import signal
import sys
import threading
import time
import traceback
from argparse import Namespace
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
from reef.harness.capture import CaptureError, CaptureProxy
from reef.harness.runners.native.artifact_client import (
    ArtifactClient,
    ArtifactClientError,
    ArtifactUpdateListener,
    HeadWatch,
)
from reef.harness.runners.native.conversations import Conversation, TurnHost
from reef.harness.runners.native.enforce import select_enforcer
from reef.harness.runners.native.graph import GraphError, Run, run_graph
from reef.harness.runners.native.graph_loop import run_loop_module
from reef.harness.runners.native.host import NativeHost
from reef.harness.runners.native.loader import LoadError, binding_from
from reef.harness.runners.native.mounts import HostMounts, MountQueue
from reef.harness.runners.native.selftools import HostTool, ServeState, self_tools
from reef.harness.runners.native.serve_cli import client_command
from reef.harness.runners.native.serve_snapshot import boot_snapshot, install_snapshot
from reef.harness.runners.native.serve_socket import (
    CommandResponder,
    CommandSocket,
    command_reply,
    error_response,
    refuse_second_process,
)
from reef.harness.runners.native.serve_types import (
    _SESSION_NAME,
    DEFAULT_POLL_INTERVAL_S,
    DEFAULT_TURN_TIMEOUT_S,
    FOLLOW_MODES,
    MOUNTS_DIR,
    SERVE_LOG,
    BuiltinToolEnforcer,
    EventLog,
    EventSink,
    ServeError,
    ServeSession,
    _Pending,
    _without_v1,
    socket_path,
    tree_layout,
    tree_of,
)
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.harness.tree.validate import validate_patch


class Server(ServeState, ArtifactUpdateListener, TurnHost, CommandResponder):
    """The resident process: the mounted host, the sessions, the proxy, the snapshot watch and the socket.

    The state lock guards the mount queue, active artifact and conversation order. The turn lock
    serializes host replacement with model steps. Shutdown waits for in-flight manifest fetches
    before removing the live host.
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
        self.mount_queue = MountQueue()
        self.preparing_count = 0
        self._trial: str | None = None
        self._builtin_tools: list[HostTool] = []
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()
        self.max_conversations = 256
        self._current: Conversation | None = None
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
        self._socket_server: CommandSocket | None = None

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

    @property
    def queued_mount(self) -> _Pending | None:
        return self.mount_queue.pending

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "artifact_id": self._artifact_id,
                "parent_artifact_id": self._parent_artifact_id,
                "follow": self.follow,
                "files": len(self._tree.files),
                "pending_mount": (None if self.queued_mount is None else self.queued_mount.artifact_id),
                "sessions": len(self._conversations),
                "socket": str(self.socket_path),
                "self_tools": self.self_tools,
            }

    # -- lifecycle ---------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Boot: the proxy, the boot tree as a mount with source ``boot``, the snapshot watch, the socket."""
        refuse_second_process(self.socket_path)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._log = EventLog(self.sessions_dir / SERVE_LOG)
        self._started = True
        try:
            self._enforcer = BuiltinToolEnforcer(select_enforcer(os.environ))
        except ValueError as exc:
            raise ServeError(str(exc)) from exc
        boot = boot_snapshot(self.dest, self.client)
        artifact_id = boot.artifact_id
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
        failure = self._mount(boot.tree, artifact_id, boot.parent, source="boot", manifest=boot.manifest)
        if failure is not None:
            self.stop()
            raise ServeError(f"artifact {artifact_id} does not mount: {failure['error']}")
        try:
            self._watch.start()
            listener = CommandSocket(self.socket_path, self)
            listener.start()
            self._socket_server = listener
        except BaseException:
            # A failed bind or thread start must release the proxy, watch and mounted host.
            self.stop()
            raise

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
            queued = self.mount_queue.take()
        if queued is not None:
            self.settle_mount(queued, {"mounted": False, **queued.identity, "error": "server stopped"})
        if self._socket_server is not None:
            self._socket_server.stop()
            self._socket_server = None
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

    def respond(self, message: object, sink: EventSink) -> dict[str, Any]:
        """Report a failed command to its caller without terminating the server."""
        try:
            return self.handle(message, sink)
        except Exception as exc:
            traceback.print_exc()
            return error_response(f"{type(exc).__name__}: {exc}"[:600])

    def handle(self, request: object, sink: EventSink) -> dict[str, Any]:
        """One request's final answer; a turn's events went to ``sink`` on the way."""
        if not isinstance(request, Mapping):
            return error_response("request must be a JSON object")
        if "turn" in request:
            turn = request["turn"]
            if not isinstance(turn, Mapping) or not isinstance(turn.get("prompt"), str):
                return error_response("turn must be an object with a string prompt")
            session = turn.get("session")
            if session is not None and not isinstance(session, str):
                return error_response("turn session must be a string or null")
            workdir = turn.get("workdir")
            if workdir is not None and not isinstance(workdir, str):
                return error_response("turn workdir must be a string")
            try:
                result = self.turn(turn["prompt"], session, Path(workdir or os.getcwd()), sink)
            except ServeError as exc:
                return error_response(str(exc))
            return {"type": "turn/result", "data": result}
        if "control" in request:
            control = request["control"]
            if control == "status":
                return {"type": "control/result", "data": self.status()}
            if control == "mount":
                artifact_id = request.get("artifact_id")
                if not isinstance(artifact_id, str) or not artifact_id:
                    return error_response("mount needs an artifact_id")
                return {"type": "control/result", "data": self.mount(artifact_id)}
            return error_response(f"unknown control {control!r}; status or mount")
        return error_response("request must carry turn or control")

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
            stopped = self._stopped.is_set()
            previous = None if stopped else self.mount_queue.enqueue(pending)
        if stopped:
            self.settle_mount(pending, {"mounted": False, **pending.identity, "error": "server stopped"})
        elif previous is not None:
            self.settle_mount(
                previous,
                {"mounted": False, **previous.identity, "error": f"superseded by {pending.artifact_id}"},
            )
        return pending

    def settle_mount(self, pending: _Pending, result: Mapping[str, Any]) -> None:
        """Update watch state before waking the caller, which may immediately request another mount."""
        with self._state_lock:
            lost_head = self.mount_queue.settled(pending, result["mounted"])
            if lost_head is not None:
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
            error = "server stopped" if self._stopped.is_set() else self.mount_queue.refusal(pending)
            if error is not None:
                return {"mounted": False, **pending.identity, "error": error}
            if isinstance(prepared, dict):
                return prepared
            self.mount_queue.pending = pending
            return None

    def _drain_if_idle(self) -> None:
        while True:
            if not self._turn_lock.acquire(blocking=False):
                return
            try:
                with self._state_lock:
                    if self._stopped.is_set() or self._trial is not None:
                        return
                    pending = self.mount_queue.take()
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
                            superseded = self.mount_queue.refusal(pending)
                        if stopped:
                            self.settle_mount(
                                pending, {"mounted": False, **pending.identity, "error": "server stopped"}
                            )
                            return
                        if self._trial is not None:
                            rejected = self.requeue(pending, prepared)
                            if rejected is not None:
                                self.settle_mount(pending, rejected)
                            return
                        # Native module loading executes top-level code, so keep the turn lock.
                        result = (
                            {"mounted": False, **pending.identity, "error": superseded}
                            if superseded is not None
                            else self.mount_prepared(pending, prepared)
                        )
                        self.settle_mount(pending, result)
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
        """Fetch the manifest once. An idle preparation can run concurrently with a turn or another mount."""
        try:
            manifest = pending.fetch(self.client)
            tree = tree_of(manifest)
        except (ServeError, ArtifactClientError) as exc:
            self.log_mount_failure(pending.artifact_id, pending.source, exc)
            if isinstance(exc, ArtifactClientError) and exc.timed_out and pending.artifact_id is not None:
                # A newer mount can land during the fetch, which holds no turn lock. The next poll must not undo it.
                with self._state_lock:
                    if pending.generation > self.mount_queue.mounted_generation:
                        self._watch.forget(pending.artifact_id)
            return {"mounted": False, **pending.identity, "error": str(exc)}
        return manifest, tree

    def _drain_pending(self) -> None:
        """Land the newest queued mount; the caller holds the turn lock. A trial keeps its tree until the turn ends."""
        while self._trial is None:
            with self._state_lock:
                stopped = self._stopped.is_set()
                pending = self.mount_queue.take()
                is_stale = pending is not None and pending.generation <= self.mount_queue.mounted_generation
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
            self.settle_mount(pending, self.mount_prepared(pending, self.prepare_manifest(pending)))

    def mount_prepared(
        self, pending: _Pending, prepared: dict[str, Any] | tuple[dict[str, Any], HarnessTree]
    ) -> dict[str, Any]:
        """Apply a preparation under the turn lock, preserving failures from fetch or installation."""
        if isinstance(prepared, dict):
            return prepared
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
                if generation is not None and generation > self.mount_queue.mounted_generation:
                    self.mount_queue.mounted_generation = generation
            if artifact_id:
                self._proxy.tags["artifact_id"] = artifact_id
            else:
                self._proxy.tags.pop("artifact_id", None)
            self._watch.mounted(artifact_id)
            if manifest is not None:
                try:
                    install_snapshot(self.dest, tree, manifest)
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

    def _conversation(self, session_id: str | None) -> Conversation:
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
                conversation = self._conversations[session_id] = Conversation(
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
                    run = conversation.begin(
                        prompt,
                        workdir,
                        session,
                        native=self.native,
                        binding=self.binding,
                        artifact_id=self._artifact_id,
                        enforcer=self._enforcer,
                        server=self,
                    )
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


def request(path: Path, payload: Mapping[str, Any], sink: EventSink | None = None) -> dict[str, Any]:
    """Send a command, stream its events to ``sink`` and decode the final reply."""
    return json.loads(command_reply(path, payload, sink))


def run_command(args: Namespace) -> int:
    """Start the resident server or send a command to the running instance."""
    if args.command != "serve":
        return client_command(args, request)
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


__all__ = [
    "Server",
    "request",
    "run_command",
]
