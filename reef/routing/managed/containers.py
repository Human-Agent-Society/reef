"""Docker boundary for the one Semantic Router container of a managed routing deployment."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


from reef.core.errors import InternalError
from reef.execution import owner_guard
from reef.routing.managed.registry import DeploymentOwnership

# Supported upstream source revision, shipped in wheels without requiring a Git checkout.
SEMANTIC_ROUTER_REVISION = "c89d5d4c15117b0a7b1e09c87c6c863dd1efcb59"
#: The build context of the router image: Docker fetches this exact commit itself, so no checkout is needed.
SEMANTIC_ROUTER_BUILD_CONTEXT = f"https://github.com/vllm-project/semantic-router.git#{SEMANTIC_ROUTER_REVISION}"
SEMANTIC_ROUTER_DOCKERFILE = "src/vllm-sr/Dockerfile"
REVISION_LABEL = "org.opencontainers.image.revision"
#: The label of an image that Reef built: the build recipe it was built with.
BUILD_RECIPE_LABEL = "io.reef.semantic-router.build"
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
#: One image inspection returns the image's ID and labels together, as one JSON object.
IMAGE_IDENTITY_FORMAT = '{"id": {{json .Id}}, "labels": {{json .Config.Labels}}}'
#: The build metadata's digests of the built image: Docker's classic image store names a local image by its config
#: digest, the containerd image store by its image (manifest) digest.
BUILD_CONFIG_DIGEST_KEY = "containerimage.config.digest"
BUILD_IMAGE_DIGEST_KEY = "containerimage.digest"


def image_build_arguments(metadata_file: str, recipe: str, tag: str) -> list[str]:
    """The ``docker`` arguments that build the router image from the pinned commit and load it into the daemon.

    The build writes its result metadata, with the image's config and image digests, to ``metadata_file`` and
    labels the image with the pinned revision and ``recipe``; ``tag`` names it. No build argument, secret or
    registry push is part of it.
    """
    return [
        "buildx",
        "build",
        "--load",
        "--progress",
        "plain",
        "--metadata-file",
        metadata_file,
        "-f",
        SEMANTIC_ROUTER_DOCKERFILE,
        "--label",
        f"{REVISION_LABEL}={SEMANTIC_ROUTER_REVISION}",
        "--label",
        f"{BUILD_RECIPE_LABEL}={recipe}",
        "-t",
        tag,
        SEMANTIC_ROUTER_BUILD_CONTEXT,
    ]


#: Names how Reef builds the image: the hash of the build's arguments, source included, with placeholders for the
#: per-build metadata file, the recipe and the tag. A changed build gets another recipe and cache tag.
IMAGE_BUILD_RECIPE = hashlib.sha256(
    json.dumps(image_build_arguments("{metadata_file}", "{recipe}", "{tag}")).encode()
).hexdigest()[:16]
#: The tag of the image that Reef built with this recipe, which later startups reuse.
IMAGE_CACHE_TAG = f"reef-semantic-router:{SEMANTIC_ROUTER_REVISION[:12]}-{IMAGE_BUILD_RECIPE}"


class ContainerCommandError(InternalError):
    """The CLI failed; a submitted mutation may still have reached the daemon.

    ``outcome_unknown`` is a bool. True means a mutation may have reached the daemon although its result is
    unknown, so callers must not assume a rollback or start a replacement; false makes no claim about the
    resource's health. The message never contains CLI output, which may hold secrets.
    """

    def __init__(self, message: str, *, outcome_unknown: bool = False) -> None:
        if type(outcome_unknown) is not bool:
            raise ValueError("container command outcome_unknown must be a boolean")
        super().__init__(message)
        self.outcome_unknown = outcome_unknown


@dataclass(frozen=True)
class ContainerState:
    """One owned container as Docker reported it, whether or not it is usable.

    Values: ``resource_id`` and ``service`` are strings as Docker reported them (the Compose service label);
    ``running`` and ``paused`` are bools; ``health`` is None (no health check) or Docker's health status,
    including values Reef does not know.
    Purpose: ``ContainerRuntime.inspect`` makes it; the controller's ``inspect_ready`` alone decides whether
    it is the one healthy Semantic Router.
    """

    resource_id: str
    service: str
    running: bool
    health: str | None
    paused: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.resource_id, str) or not isinstance(self.service, str):
            raise ValueError("container identity and service must be strings")
        if type(self.running) is not bool or type(self.paused) is not bool:
            raise ValueError("container running and paused states must be booleans")
        if self.health is not None and not isinstance(self.health, str):
            raise ValueError("container health must be None or a string")


@dataclass(frozen=True)
class ContainerInventory:
    """Every owned container and network one ownership-checked inspection found.

    Values: ``containers`` is a tuple of ``ContainerState`` and ``network_ids`` a tuple of strings, in the order
    found; either may be empty. Nothing is removed or merged, so several, duplicate or failed observations
    stay visible to the reader. Order has no meaning.
    Purpose: ``ContainerRuntime.inspect`` makes it; the controller checks readiness with it, and cleanup
    checks that it is empty. It describes resources and owns none of them.
    """

    containers: tuple[ContainerState, ...] = ()
    network_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.containers) is not tuple or not all(isinstance(item, ContainerState) for item in self.containers):
            raise ValueError("container inventory containers must be a tuple of container states")
        if type(self.network_ids) is not tuple or not all(isinstance(item, str) for item in self.network_ids):
            raise ValueError("container inventory network IDs must be a tuple of strings")


@dataclass(frozen=True)
class ContainerEvent:
    """One Docker event, or the end of the observation.

    Values: ``container_id`` and ``action`` are strings as Docker reported them; any action, including one
    Reef does not interpret, is a valid event. The action ``stream_disconnected`` is not a Docker action:
    the event stream adds it, with an empty ``container_id``, when its reader stops, overflows or reads
    malformed input, so the observation is incomplete.
    Purpose: a ``ContainerEventStream`` makes it; the controller reacts to the disconnect and to failure
    actions of its own containers and ignores the rest.
    """

    container_id: str
    action: str

    def __post_init__(self) -> None:
        if not isinstance(self.container_id, str) or not isinstance(self.action, str):
            raise ValueError("container event identity and action must be strings")


class ContainerEventStream(ABC):
    """Docker events for one deployment, owned by the controller that subscribed.

    ``poll(timeout_seconds)`` waits up to ``timeout_seconds`` and returns the oldest queued event, removing
    it, or None if none arrived; None is silence, not the end. The end of the observation is the
    ``stream_disconnected`` event. ``close`` stops and reaps the reader; the stream is not used after it.
    """

    @abstractmethod
    def poll(self, timeout_seconds: float = 0) -> ContainerEvent | None:
        """Return an event; EOF is a stream_disconnected event, not silence."""

    @abstractmethod
    def close(self) -> None:
        """Stop and reap the CLI reader within a bounded time."""


class ContainerRuntime(ABC):
    """Local container operations for one deployment owner, each limited to resources it owns.

    ``compose_environment`` holds the private values later Compose commands receive; ``use_environment``
    replaces it with a copy. Its values never appear in arguments or files, and an image build never gets
    them. ``inspect`` returns every resource the ownership labels match and refuses a foreign one; ``start``
    and ``remove`` change only owned resources; ``events`` returns a new stream that the caller owns.
    ``resolve_image`` creates no container or network. One runtime serves one owner, because its environment
    is mutable.
    """

    #: Variables Compose substitutes into containers, such as the router management token.
    compose_environment: dict[str, str]

    def use_environment(self, values: Mapping[str, str]) -> None:
        """Pass private values to later Compose commands through their environment only."""
        self.compose_environment = dict(values)

    @abstractmethod
    def ensure_available(self) -> None:
        """Validate local daemon access and Compose availability."""

    @abstractmethod
    def resolve_image(self, build_log: Path, timeout_seconds: float, stop_requested: Callable[[], bool]) -> str:
        """The local ID (``sha256:<hex>``) of the router image that this Reef version builds.

        A cached image is reused when its labels name the pinned revision and ``IMAGE_BUILD_RECIPE``. Without
        one, the image is built, for at most ``timeout_seconds``, with its progress in the private file
        ``build_log``; ``stop_requested`` is polled meanwhile and stops the build when it returns true.

        Raises:
            ContainerCommandError: Docker failed, the cached image has other labels, or the build failed or
                timed out. The message never holds build output.
            InterruptedError: ``stop_requested`` stopped the build.
        """

    @abstractmethod
    def start(self, compose_file: Path, ownership: DeploymentOwnership, timeout_seconds: float) -> None:
        """Start the frozen configuration after checking resource ownership."""

    @abstractmethod
    def inspect(self, ownership: DeploymentOwnership, timeout_seconds: float = 5) -> ContainerInventory:
        """Inspect resources, rejecting every conflicting project/deployment label."""

    @abstractmethod
    def remove(self, ownership: DeploymentOwnership, stop_timeout_seconds: float) -> None:
        """Remove only resources with verified ownership, with their anonymous volumes; never a named volume."""

    @abstractmethod
    def events(self, ownership: DeploymentOwnership) -> ContainerEventStream:
        """Subscribe before inspecting; inspect again on every reconnect."""


class GuardedCommand:
    """An isolated CLI group whose lifetime is bounded by its caller's pipe.

    Values: ``command`` is a non-empty sequence of strings, not itself a string or bytes, whose first item
    (the executable) is non-empty; later arguments may be empty. ``timeout_seconds`` is a finite positive
    number. Both are checked before any pipe or process exists. If the guard cannot be spawned, both ends
    of the owner pipe are closed before the error propagates. ``output`` is None, or an open file descriptor
    that receives the CLI's stdout and stderr instead of pipes; the caller keeps and closes it.
    State: ``process`` is the guard (``reef.execution.owner_guard``), leader of a new process group that also holds
    the CLI and its descendants. ``owner_descriptor`` is the write end of the guard's owner pipe while this
    object holds it, and None once released. ``release_owner`` closes it at most once, from any thread, and
    makes the guard stop the group; ``close`` also waits for the guard and kills the group if the guard does
    not exit. Without ``output``, the caller reads and closes the guard's stdout and stderr.
    """

    def __init__(
        self,
        command: Sequence[str],
        timeout_seconds: float,
        *,
        discard_stderr: bool = False,
        environment: Mapping[str, str] | None = None,
        output: int | None = None,
    ) -> None:
        if (
            isinstance(command, (str, bytes))
            or not isinstance(command, Sequence)
            or not command
            or any(not isinstance(argument, str) for argument in command)
            or not command[0]
        ):
            raise ValueError("a guarded command needs a non-empty executable and string arguments")
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("a guarded command needs a finite positive timeout")
        if output is not None and (isinstance(output, bool) or not isinstance(output, int) or output < 0):
            raise ValueError("a guarded command's output must be an open file descriptor")
        if output is None:
            stdout: int = subprocess.PIPE
            stderr: int = subprocess.DEVNULL if discard_stderr else subprocess.PIPE
        else:
            stdout, stderr = output, subprocess.STDOUT
        self.owner_lock = threading.Lock()
        read_descriptor, write_descriptor = os.pipe()
        self.owner_descriptor: int | None = write_descriptor
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    str(owner_guard.SCRIPT),
                    str(read_descriptor),
                    "--timeout-seconds",
                    str(timeout_seconds),
                    "--grace-seconds",
                    "2",
                    "--stop-on-signal",
                    "--",
                    *command,
                ],
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                pass_fds=(read_descriptor,),
                start_new_session=True,
                # Secret values reach Compose through its environment, never its arguments.
                env=None if environment is None else {**os.environ, **environment},
            )
        except (OSError, ValueError, TypeError):
            # Spawning failed, or Popen refused an argument or environment value it cannot encode.
            os.close(write_descriptor)
            self.owner_descriptor = None
            raise
        finally:
            os.close(read_descriptor)

    def release_owner(self) -> None:
        with self.owner_lock:
            if self.owner_descriptor is not None:
                os.close(self.owner_descriptor)
                self.owner_descriptor = None

    def close(self) -> None:
        self.release_owner()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=2)


class DockerEventStream(ContainerEventStream):
    """``docker events`` read by one thread into a queue of at most 1024 events.

    The reader queues each JSON line as one event, in arrival order. A malformed line or the end of the
    CLI's output queues a ``stream_disconnected`` event after the earlier ones; a full queue instead
    discards what is queued and keeps only that event. The reader then stops, and ``poll`` returns what is
    left, then None. ``closed`` is set when the observation must stop; ``close`` sets it, ends the guarded
    command, joins the reader and closes the command's pipes.
    """

    def __init__(self, command: Sequence[str]) -> None:
        # Events intentionally outlive individual CLI timeouts. The owner pipe
        # and explicit close bound their lifetime to this controller instance.
        self.command = GuardedCommand(command, timeout_seconds=365 * 24 * 3600, discard_stderr=True)
        self.pending: queue.Queue[ContainerEvent] = queue.Queue(maxsize=1024)
        self.closed = threading.Event()
        self.reader = threading.Thread(target=self.read_events, name="reef-routing-docker-events", daemon=True)
        self.reader.start()

    def enqueue(self, event: ContainerEvent) -> None:
        try:
            self.pending.put_nowait(event)
        except queue.Full:
            # Losing event ordering requires a fresh inspect. Do not silently
            # treat overflow as a healthy, fully observed deployment.
            while not self.pending.empty():
                try:
                    self.pending.get_nowait()
                except queue.Empty:
                    break
            self.pending.put_nowait(ContainerEvent("", "stream_disconnected"))
            self.closed.set()
            self.command.release_owner()

    def read_events(self) -> None:
        stdout = self.command.process.stdout
        if stdout is None:
            self.enqueue(ContainerEvent("", "stream_disconnected"))
            return
        try:
            for line in stdout:
                if self.closed.is_set():
                    break
                try:
                    data = json.loads(line)
                    container_id = data["Actor"]["ID"]
                    action = data["Action"]
                    if not isinstance(container_id, str) or not isinstance(action, str):
                        raise ValueError("invalid event fields")
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    self.enqueue(ContainerEvent("", "stream_disconnected"))
                    self.command.release_owner()
                    break
                self.enqueue(ContainerEvent(container_id, action))
        finally:
            if not self.closed.is_set():
                self.enqueue(ContainerEvent("", "stream_disconnected"))

    def poll(self, timeout_seconds: float = 0) -> ContainerEvent | None:
        try:
            return self.pending.get(timeout=max(0, timeout_seconds))
        except queue.Empty:
            return None

    def close(self) -> None:
        self.closed.set()
        self.command.close()
        self.reader.join(timeout=2)
        if self.reader.is_alive():
            raise ContainerCommandError("Docker events reader did not stop")
        for stream in (self.command.process.stdout, self.command.process.stderr):
            if stream is not None:
                stream.close()
