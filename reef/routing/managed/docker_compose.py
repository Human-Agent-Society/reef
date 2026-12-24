"""Local Docker CLI and Compose runtime for managed routing deployments."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from collections.abc import Buffer, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from reef.routing.managed.containers import (
    BUILD_CONFIG_DIGEST_KEY,
    BUILD_IMAGE_DIGEST_KEY,
    BUILD_RECIPE_LABEL,
    IMAGE_BUILD_RECIPE,
    IMAGE_CACHE_TAG,
    IMAGE_ID,
    IMAGE_IDENTITY_FORMAT,
    REVISION_LABEL,
    SEMANTIC_ROUTER_REVISION,
    ContainerCommandError,
    ContainerEventStream,
    ContainerInventory,
    ContainerRuntime,
    ContainerState,
    DockerEventStream,
    GuardedCommand,
    image_build_arguments,
)
from reef.routing.managed.registry import DeploymentOwnership, RoutingOwnershipError
from reef.storage.durable_files import fsync_dir


class DeadlineUnixSocket(socket.socket):
    """A Unix stream socket whose every send and receive ends by one absolute deadline.

    Values: ``deadline`` is a finite ``time.monotonic()`` end time. Before each send or receive, the socket sets its
    timeout to the time that remains, or raises ``TimeoutError`` when no time remains. A slow peer that sends a
    response in small parts thus cannot keep the exchange open after ``deadline``.
    Purpose: ``DockerUnixHTTPConnection`` connects with it, and ``http.client`` reads and writes through it.
    """

    def __init__(self, deadline: float) -> None:
        super().__init__(socket.AF_UNIX, socket.SOCK_STREAM)
        self.deadline = deadline

    def wait_until_deadline(self) -> None:
        remaining_seconds = self.deadline - time.monotonic()
        if remaining_seconds <= 0:
            raise TimeoutError("Docker operation exceeded its deadline")
        self.settimeout(remaining_seconds)

    def recv_into(self, buffer: Buffer, nbytes: int = 0, flags: int = 0, /) -> int:
        self.wait_until_deadline()
        return super().recv_into(buffer, nbytes, flags)

    def sendall(self, data: Buffer, flags: int = 0, /) -> None:
        self.wait_until_deadline()
        super().sendall(data, flags)


class DockerUnixHTTPConnection(http.client.HTTPConnection):
    """One keep-alive HTTP connection to a local Docker daemon Unix socket, bounded by one deadline.

    Values: ``socket_path`` is the Unix socket path; ``deadline`` is the finite ``time.monotonic()`` end time of
    every request on the connection. ``http.client`` closes the socket when a response asks for it; the next
    request then connects again.
    Purpose: ``DockerComposeRuntime.inspect`` reads container and network inventory without spawning CLI
    subprocesses.
    """

    def __init__(self, socket_path: Path, deadline: float) -> None:
        super().__init__("docker")
        self.socket_path = socket_path
        self.deadline = deadline

    def connect(self) -> None:
        connection = DeadlineUnixSocket(self.deadline)
        try:
            connection.wait_until_deadline()
            connection.connect(str(self.socket_path))
        except OSError as exc:
            connection.close()
            raise ContainerCommandError("could not connect to local Docker daemon socket") from exc
        self.sock = connection

    def get_json(self, path: str, *, allow_not_found: bool = False) -> object:
        try:
            self.request("GET", path, headers={"Host": "docker"})
            response = self.getresponse()
            body = response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise ContainerCommandError("Docker daemon HTTP request failed") from exc
        if allow_not_found and response.status == 404:
            return None
        if response.status != 200:
            raise ContainerCommandError(f"Docker HTTP request failed with status {response.status}")
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ContainerCommandError("invalid Docker HTTP JSON response") from None


def parse_inventory(
    resources_by_kind: dict[str, list[dict[str, object]]], ownership: DeploymentOwnership
) -> ContainerInventory:
    """Validate ownership labels and build a ``ContainerInventory`` from raw Docker inspect objects."""
    resources: dict[str, list[dict[str, object]]] = {}
    expected = {**ownership.labels, "com.docker.compose.project": ownership.project_name}
    for kind in ("container", "network"):
        inspected: list[dict[str, object]] = []
        for resource in resources_by_kind[kind]:
            if kind == "container":
                config = resource.get("Config")
                if not isinstance(config, dict):
                    raise ContainerCommandError("invalid Docker container configuration")
                labels = config.get("Labels")
            else:
                labels = resource.get("Labels")
            if not isinstance(labels, dict) or any(labels.get(key) != value for key, value in expected.items()):
                raise RoutingOwnershipError(f"refusing to adopt or change a foreign routing {kind}")
            inspected.append(resource)
        resources[kind] = inspected
    containers: list[ContainerState] = []
    for resource in resources["container"]:
        state = resource.get("State")
        config = resource.get("Config")
        if not isinstance(state, dict) or not isinstance(config, dict):
            raise ContainerCommandError("invalid Docker container state")
        labels = config.get("Labels")
        if not isinstance(labels, dict):
            raise ContainerCommandError("invalid Docker container labels")
        health = state.get("Health", {})
        if not isinstance(health, dict):
            raise ContainerCommandError("invalid Docker health state")
        resource_id = resource.get("Id")
        service = labels.get("com.docker.compose.service")
        running = state.get("Running")
        paused = state.get("Paused", False)
        health_status = health.get("Status")
        if (
            not isinstance(resource_id, str)
            or service != "semantic-router"
            or not isinstance(running, bool)
            or not isinstance(paused, bool)
            or (health_status is not None and not isinstance(health_status, str))
        ):
            raise ContainerCommandError("unexpected managed routing container")
        containers.append(ContainerState(resource_id, service, running, health_status, paused))
    networks: list[str] = []
    for network in resources["network"]:
        resource_id = network.get("Id")
        if not isinstance(resource_id, str):
            raise ContainerCommandError("invalid Docker network identity")
        networks.append(resource_id)
    return ContainerInventory(tuple(containers), tuple(networks))


class DockerComposeRuntime(ContainerRuntime):
    """The local Docker CLI and its Compose plugin, run through ``GuardedCommand``.

    ``docker_command`` is a non-empty executable name or path. Making the runtime starts nothing.
    ``run(arguments)`` returns the CLI's UTF-8 stdout or raises ``ContainerCommandError``, whose outcome is
    unknown for a mutation. ``mutate`` writes a marker file before a mutation and removes it only after the
    mutation succeeds; while it exists, ``start`` refuses, until ``acknowledge_unknown`` clears it. An image
    build is no mutation of owned resources: it writes no marker, and stopping it can leave at most a built,
    labeled image that a later startup checks before it reuses it.
    """

    def __init__(self, docker_command: str = "docker") -> None:
        if not isinstance(docker_command, str) or not docker_command:
            raise ValueError("the Docker command must be a non-empty executable name or path")
        self.docker_command = docker_command
        self.compose_environment = {}

    def run(self, arguments: Sequence[str], timeout_seconds: float = 5, *, mutation: bool = False) -> str:
        if timeout_seconds <= 0:
            raise ContainerCommandError("Docker operation exceeded its deadline", outcome_unknown=mutation)
        try:
            command = GuardedCommand(
                [self.docker_command, *arguments], timeout_seconds, environment=self.compose_environment
            )
        except OSError as exc:
            raise ContainerCommandError("could not start Docker CLI") from exc
        try:
            try:
                stdout = command.process.communicate(timeout=timeout_seconds + 5)[0]
            except subprocess.TimeoutExpired as exc:
                raise ContainerCommandError("Docker CLI deadline expired", outcome_unknown=mutation) from exc
            if command.process.returncode != 0:
                # Docker output may contain expanded configuration or secrets.
                # The operation and status suffice; never interpolate stderr.
                raise ContainerCommandError(
                    f"Docker {arguments[0]} failed with status {command.process.returncode}", outcome_unknown=mutation
                )
            try:
                return stdout.decode("utf-8")
            except UnicodeDecodeError:
                raise ContainerCommandError("Docker CLI returned invalid UTF-8", outcome_unknown=mutation) from None
        finally:
            command.close()

    def ensure_available(self) -> None:
        if sys.platform != "linux":
            raise ContainerCommandError("managed routing requires Linux and a local Docker daemon")
        host = os.environ.get("DOCKER_HOST")
        if os.environ.get("DOCKER_CONTEXT") or not host:
            try:
                host = json.loads(self.run(["context", "inspect", "--format", "{{json .Endpoints.docker.Host}}"]))
            except json.JSONDecodeError as exc:
                raise ContainerCommandError("invalid Docker context response") from exc
        if not isinstance(host, str) or not host.startswith("unix://"):
            raise ContainerCommandError("managed routing requires a local unix:// Docker daemon")
        self.run(["info", "--format", "{{.ServerVersion}}"])
        self.run(["compose", "version", "--short"])

    def resolve_image(self, build_log: Path, timeout_seconds: float, stop_requested: Callable[[], bool]) -> str:
        # A successful listing, not a failed inspection, shows that no image has the tag: an inspection fails
        # for daemon and permission errors too.
        listed = self.run(["image", "ls", "--quiet", "--no-trunc", "--filter", f"reference={IMAGE_CACHE_TAG}"])
        if listed.strip():
            return self.checked_image(IMAGE_CACHE_TAG, None)
        try:
            self.run(["buildx", "version"])
        except ContainerCommandError as exc:
            raise ContainerCommandError(
                "building the Semantic Router image needs Docker Buildx, and `docker buildx version` failed"
            ) from exc
        image_id = self.built_image_id(self.build_image(build_log, timeout_seconds, stop_requested), build_log)
        return self.checked_image(image_id, image_id)

    def built_image_id(self, digests: frozenset[str], build_log: Path) -> str:
        """The local ID of the image that a build loaded: the one of its ``digests`` that names a local image.

        A complete listing of local image IDs separates an absent image from a failed daemon. The shared cache tag
        is never read, since another startup's build may have moved it.

        Raises:
            ContainerCommandError: The listing failed or is malformed, or none or more than one of ``digests``
                names a local image.
        """
        local_ids = set(self.run(["image", "ls", "--all", "--quiet", "--no-trunc"]).split())
        if not all(IMAGE_ID.fullmatch(local_id) for local_id in local_ids):
            raise ContainerCommandError("invalid Docker image listing")
        found = sorted(digests & local_ids)
        if not found:
            raise ContainerCommandError(
                f"the Semantic Router image build succeeded, but no local image has its digests; see {build_log}"
            )
        if len(found) > 1:
            raise ContainerCommandError(
                "both the config digest and the image digest of the Semantic Router image build name local "
                f"images, so Reef cannot tell which one the build loaded; see {build_log}"
            )
        return found[0]

    def checked_image(self, reference: str, built_id: str | None) -> str:
        """The ID of image ``reference`` once one inspection shows the pinned revision and this build recipe.

        ``built_id`` is None for a cached image, else the local ID of this build's image, which it must have.

        Raises:
            ContainerCommandError: The inspection failed or is malformed, or the image has another ID or labels.
        """
        try:
            identity = json.loads(self.run(["image", "inspect", "--format", IMAGE_IDENTITY_FORMAT, reference]))
        except json.JSONDecodeError:
            raise ContainerCommandError("invalid Docker image identity") from None
        image_id = identity.get("id") if isinstance(identity, dict) else None
        labels = identity.get("labels") if isinstance(identity, dict) else None
        if not isinstance(image_id, str) or not IMAGE_ID.fullmatch(image_id) or not isinstance(labels, dict | None):
            raise ContainerCommandError("invalid Docker image identity")
        if built_id is not None and image_id != built_id:
            raise ContainerCommandError("the built Semantic Router image does not have the ID that its build reported")
        labels = labels or {}
        if (
            labels.get(REVISION_LABEL) != SEMANTIC_ROUTER_REVISION
            or labels.get(BUILD_RECIPE_LABEL) != IMAGE_BUILD_RECIPE
        ):
            raise ContainerCommandError(
                f"image {reference} does not carry this Reef version's source revision and build recipe labels; "
                f"Reef does not replace it. Remove it with `docker image rm {reference}` and start again"
            )
        return image_id

    def build_image(
        self, build_log: Path, timeout_seconds: float, stop_requested: Callable[[], bool]
    ) -> frozenset[str]:
        """Build the router image and return the digests that its private metadata file holds.

        The image digest is required; the config digest is optional for older Docker exporters. Each present
        digest is ``sha256:<64 hex>``; one is the image's local ID (``built_image_id``). The build gets the owner's
        environment, never ``compose_environment``. Its plain progress goes to ``build_log``, created with mode
        0600 (it can still show Docker or proxy details); errors name the file.

        Raises:
            ContainerCommandError: The build could not start, failed, timed out or wrote no valid digests.
            InterruptedError: ``stop_requested`` returned true; the build's process group was stopped.
        """
        # A private directory (mode 0700) for the metadata file, which the build itself writes.
        with tempfile.TemporaryDirectory(prefix="reef-sr-build-") as temporary:
            metadata_file = Path(temporary) / "metadata.json"
            arguments = image_build_arguments(str(metadata_file), IMAGE_BUILD_RECIPE, IMAGE_CACHE_TAG)
            try:
                log = os.open(build_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            except OSError as exc:
                raise ContainerCommandError(f"cannot write the image build log {build_log}: {exc.strerror}") from None
            try:
                os.fchmod(log, 0o600)
                command = GuardedCommand([self.docker_command, *arguments], timeout_seconds, output=log)
            except OSError as exc:
                raise ContainerCommandError("could not start the Docker image build") from exc
            finally:
                os.close(log)
            started = time.monotonic()
            try:
                deadline = started + timeout_seconds + 5
                while command.process.poll() is None:
                    if stop_requested():
                        raise InterruptedError("the Semantic Router image build was stopped")
                    if time.monotonic() >= deadline:
                        raise ContainerCommandError(f"the Semantic Router image build did not end; see {build_log}")
                    time.sleep(0.2)
            finally:
                # Ends the build's whole process group unless it already exited.
                command.close()
            if command.process.returncode != 0:
                # At its timeout the guard kills the build's process group, itself included.
                if time.monotonic() - started >= timeout_seconds:
                    raise ContainerCommandError(
                        f"the Semantic Router image build did not finish within {timeout_seconds} seconds "
                        f"(reef.routing-deployment.image-build-timeout-seconds); see {build_log}"
                    )
                raise ContainerCommandError(
                    f"the Semantic Router image build failed with status {command.process.returncode}; see {build_log}"
                )
            try:
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                metadata = None
        values = [metadata.get(BUILD_IMAGE_DIGEST_KEY)] if isinstance(metadata, dict) else [None]
        if isinstance(metadata, dict) and BUILD_CONFIG_DIGEST_KEY in metadata:
            values.append(metadata[BUILD_CONFIG_DIGEST_KEY])
        digests: set[str] = set()
        for value in values:
            if not isinstance(value, str) or not IMAGE_ID.fullmatch(value):
                raise ContainerCommandError(
                    f"the Semantic Router image build wrote no valid image digests to its metadata; see {build_log}"
                )
            digests.add(value)
        return frozenset(digests)

    def inspect_socket_path(self) -> Path | None:
        """The Docker daemon socket that the CLI uses, or None when inspection must run the CLI.

        A replaced ``run``, on the instance or on a class, or a Docker command other than ``docker``, keeps
        inspection on ``run``: that command can reach another daemon. A Docker context that
        ``DOCKER_CONTEXT`` selects, or without ``DOCKER_HOST`` the current context of the CLI configuration, can
        name another daemon, so inspection then also runs the CLI, as mutations do.
        """
        if type(self).run is not CLI_RUN or "run" in self.__dict__ or self.docker_command != "docker":
            return None
        if os.environ.get("DOCKER_CONTEXT") or self.compose_environment.get("DOCKER_CONTEXT"):
            return None
        host = self.compose_environment.get("DOCKER_HOST") or os.environ.get("DOCKER_HOST")
        if not host:
            config_directory = self.compose_environment.get("DOCKER_CONFIG") or os.environ.get("DOCKER_CONFIG")
            config_path = Path(config_directory or Path.home() / ".docker") / "config.json"
            try:
                config = json.loads(config_path.read_bytes())
            except FileNotFoundError:
                config = {}
            except (OSError, ValueError):
                return None
            if not isinstance(config, dict) or config.get("currentContext", "default") not in ("", "default"):
                return None
            host = "unix:///var/run/docker.sock"
        if not host.startswith("unix://"):
            return None
        socket_path = Path(host.removeprefix("unix://"))
        if not socket_path.exists():
            return None
        return socket_path

    def inspect_via_unix_socket(
        self, socket_path: Path, ownership: DeploymentOwnership, deadline: float
    ) -> ContainerInventory:
        labels = (
            f"com.docker.compose.project={ownership.project_name}",
            f"io.reef.routing.deployment={ownership.deployment_id}",
        )
        ids_by_kind: dict[str, set[str]] = {"container": set(), "network": set()}
        connection = DockerUnixHTTPConnection(socket_path, deadline)
        try:
            for kind in ("container", "network"):
                base = "/containers/json?all=1&filters=" if kind == "container" else "/networks?filters="
                for label in labels:
                    encoded = urllib.parse.quote(json.dumps({"label": [label]}), safe="")
                    listed = connection.get_json(f"{base}{encoded}")
                    if not isinstance(listed, list):
                        raise ContainerCommandError("invalid Docker list response")
                    for entry in listed:
                        if not isinstance(entry, dict) or not isinstance(entry.get("Id"), str):
                            raise ContainerCommandError("invalid Docker resource identity")
                        ids_by_kind[kind].add(entry["Id"])
            resources_by_kind: dict[str, list[dict[str, object]]] = {"container": [], "network": []}
            for kind in ("container", "network"):
                prefix = "/containers/" if kind == "container" else "/networks/"
                suffix = "/json" if kind == "container" else ""
                for resource_id in sorted(ids_by_kind[kind]):
                    quoted_id = urllib.parse.quote(resource_id, safe="")
                    payload = connection.get_json(f"{prefix}{quoted_id}{suffix}", allow_not_found=True)
                    if payload is None:
                        continue
                    if not isinstance(payload, dict):
                        raise ContainerCommandError("invalid Docker resource response")
                    resources_by_kind[kind].append(payload)
        finally:
            connection.close()
        return parse_inventory(resources_by_kind, ownership)

    def inspect(self, ownership: DeploymentOwnership, timeout_seconds: float = 5) -> ContainerInventory:
        deadline = time.monotonic() + timeout_seconds
        socket_path = self.inspect_socket_path()
        if socket_path is not None:
            return self.inspect_via_unix_socket(socket_path, ownership, deadline)
        list_specs: list[tuple[str, list[str]]] = []
        for kind in ("container", "network"):
            for label in (
                f"com.docker.compose.project={ownership.project_name}",
                f"io.reef.routing.deployment={ownership.deployment_id}",
            ):
                arguments = [kind, "ls", "--quiet", "--no-trunc", "--filter", f"label={label}"]
                if kind == "container":
                    arguments.append("--all")
                list_specs.append((kind, arguments))
        ids_by_kind: dict[str, set[str]] = {"container": set(), "network": set()}
        with ThreadPoolExecutor(max_workers=4) as pool:
            list_futures = [
                (kind, pool.submit(self.run, arguments, deadline - time.monotonic())) for kind, arguments in list_specs
            ]
            for kind, future in list_futures:
                ids_by_kind[kind].update(future.result().split())
        inspect_specs = [
            (kind, [kind, "inspect", *sorted(ids_by_kind[kind])])
            for kind in ("container", "network")
            if ids_by_kind[kind]
        ]
        raw_by_kind: dict[str, str] = {}
        if inspect_specs:
            with ThreadPoolExecutor(max_workers=2) as pool:
                inspect_futures = [
                    (kind, pool.submit(self.run, arguments, deadline - time.monotonic()))
                    for kind, arguments in inspect_specs
                ]
                for kind, future in inspect_futures:
                    raw_by_kind[kind] = future.result()
        resources_by_kind: dict[str, list[dict[str, object]]] = {"container": [], "network": []}
        for kind in ("container", "network"):
            if kind not in raw_by_kind:
                continue
            try:
                data = json.loads(raw_by_kind[kind])
            except json.JSONDecodeError:
                raise ContainerCommandError("invalid Docker inspect JSON") from None
            if not isinstance(data, list):
                raise ContainerCommandError("invalid Docker inspect response")
            for resource in data:
                if not isinstance(resource, dict):
                    raise ContainerCommandError("invalid Docker resource response")
                resources_by_kind[kind].append(resource)
        return parse_inventory(resources_by_kind, ownership)

    def pending_operation_id(self, ownership: DeploymentOwnership) -> str | None:
        path = ownership.configuration_directory / "docker-mutation.json"
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        with os.fdopen(descriptor, encoding="utf-8") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
                raise RoutingOwnershipError("Docker mutation state must be private and owned by the current user")
            try:
                record = json.load(stream)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RoutingOwnershipError(
                    "invalid Docker mutation state; refusing to forget the unknown result"
                ) from None
        if not isinstance(record, dict) or any(record.get(key) != value for key, value in ownership.labels.items()):
            raise RoutingOwnershipError("Docker mutation state does not match routing ownership")
        operation_id = record.get("operation_id")
        if not isinstance(operation_id, str) or not re.fullmatch(r"[a-f0-9]{32}", operation_id):
            raise RoutingOwnershipError("invalid Docker mutation identity")
        return operation_id

    def mutation_pending(self, ownership: DeploymentOwnership) -> bool:
        return self.pending_operation_id(ownership) is not None

    def mutate(self, arguments: Sequence[str], ownership: DeploymentOwnership, timeout_seconds: float = 5) -> None:
        """Preserve uncertainty across parent death, including a lost CLI reply.

        A previous marker is never cleared by cleanup. An empty inspect is not
        proof that an earlier, interrupted create cannot still reach the daemon.
        """
        already_pending = self.mutation_pending(ownership)
        path = ownership.configuration_directory / "docker-mutation.json"
        operation_id = uuid.uuid4().hex
        if not already_pending:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump({**ownership.labels, "operation_id": operation_id, "operation": arguments[0]}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            fsync_dir(ownership.configuration_directory)
        self.run(arguments, timeout_seconds, mutation=True)
        if not already_pending:
            # Successful return belongs to this serialized command. Failed and
            # interrupted commands leave their marker for explicit reconciliation.
            path.unlink()
            fsync_dir(ownership.configuration_directory)

    def acknowledge_unknown(self, ownership: DeploymentOwnership, operation_id: str) -> None:
        """Clear an unknown operation only after an explicit operator decision.

        Callers must first establish that the daemon has finished prior requests
        (for example, during controlled daemon maintenance). Resource absence
        alone is insufficient; this method must never be an automatic retry.
        """
        if self.pending_operation_id(ownership) != operation_id:
            raise ContainerCommandError("unknown Docker operation changed; inspect and confirm its current identity")
        inventory = self.inspect(ownership)
        if inventory.containers or inventory.network_ids:
            raise ContainerCommandError("remove observed owned resources before acknowledging an unknown operation")
        if self.pending_operation_id(ownership) != operation_id:
            raise ContainerCommandError("unknown Docker operation changed during acknowledgement")
        (ownership.configuration_directory / "docker-mutation.json").unlink()
        fsync_dir(ownership.configuration_directory)

    def start(self, compose_file: Path, ownership: DeploymentOwnership, timeout_seconds: float) -> None:
        if self.mutation_pending(ownership):
            raise ContainerCommandError("prior Docker mutation is unresolved; refusing to start", outcome_unknown=True)
        inventory = self.inspect(ownership)
        if inventory.containers or inventory.network_ids:
            raise ContainerCommandError("routing resources already exist; reconcile before creating a new group")
        # The private Compose file comes from our renderer and already has a validated digest reference.
        image = yaml.safe_load(compose_file.read_text())["services"]["semantic-router"]["image"]
        try:
            labels = json.loads(self.run(["image", "inspect", "--format", "{{json .Config.Labels}}", image]))
        except json.JSONDecodeError:
            raise ContainerCommandError("invalid Docker image revision metadata") from None
        if not isinstance(labels, dict) or labels.get("org.opencontainers.image.revision") != SEMANTIC_ROUTER_REVISION:
            raise ContainerCommandError(
                f"SR image revision must match the pinned upstream commit {SEMANTIC_ROUTER_REVISION}"
            )
        self.mutate(
            [
                "compose",
                "--project-name",
                ownership.project_name,
                "--file",
                str(compose_file),
                "up",
                "--detach",
                "--no-build",
                "--pull",
                "never",
            ],
            ownership,
            timeout_seconds,
        )
        self.inspect(ownership)

    def remove(self, ownership: DeploymentOwnership, stop_timeout_seconds: float) -> None:
        # Verify the entire group before changing any resource. Re-inspect on
        # each iteration so cleanup is repeatable after partial failure.
        inventory = self.inspect(ownership)
        for container in inventory.containers:
            current = self.inspect(ownership)
            live = next((item for item in current.containers if item.resource_id == container.resource_id), None)
            if live is None:
                continue
            if live.paused:
                self.mutate(["unpause", live.resource_id], ownership)
            if live.running:
                self.mutate(
                    ["stop", "--time", str(math.ceil(stop_timeout_seconds)), live.resource_id],
                    ownership,
                    stop_timeout_seconds + 5,
                )
            # The router image declares an anonymous /app/models volume; --volumes removes this container's
            # anonymous volumes only, so restarts do not accumulate them. Named volumes are never removed.
            self.mutate(["container", "rm", "--force", "--volumes", live.resource_id], ownership)
        current = self.inspect(ownership)
        for resource_id in current.network_ids:
            self.mutate(["network", "rm", resource_id], ownership)
        remaining = self.inspect(ownership)
        if remaining.containers or remaining.network_ids:
            raise ContainerCommandError("routing cleanup incomplete; ownership state retained", outcome_unknown=True)
        if self.mutation_pending(ownership):
            raise ContainerCommandError(
                "observed resources removed, but a prior Docker mutation remains unresolved; "
                "operator must establish daemon quiescence before acknowledging cleanup",
                outcome_unknown=True,
            )

    def events(self, ownership: DeploymentOwnership) -> ContainerEventStream:
        return DockerEventStream(
            [
                self.docker_command,
                "events",
                "--format",
                "{{json .}}",
                "--filter",
                "type=container",
                "--filter",
                f"label=com.docker.compose.project={ownership.project_name}",
                "--filter",
                f"label=io.reef.routing.owner={ownership.owner_id}",
                # A healthcheck creates several exec events per second. Keep
                # the startup queue for lifecycle transitions, not probe noise.
                "--filter",
                "event=die",
                "--filter",
                "event=destroy",
                "--filter",
                "event=pause",
                "--filter",
                "event=health_status",
            ]
        )


#: The CLI ``run`` of ``DockerComposeRuntime``, kept so that ``inspect_socket_path`` sees a replacement of it.
CLI_RUN = DockerComposeRuntime.run
