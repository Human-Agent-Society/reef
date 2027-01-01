"""Single-owner state machine for the REEF-managed Semantic Router container and its REEF child.

The child starts closed, with no router runtime. Before every opening the
controller verifies the router's actual runtime (``active == generated``,
``activation_status`` active, ``/ready``, and the committed document), publishes
that verified hash to the child while it is closed, and asks the child to open;
the child previews one message per Scenario first. The router re-encodes the
documents it stores, so a restored policy can have a new runtime hash: the
verified hash is published again whenever it differs from the child's.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import secrets
import stat
import sys
import tempfile
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

from reef.routing.managed.containers import (
    ContainerCommandError,
    ContainerEventStream,
    ContainerInventory,
    ContainerRuntime,
)
from reef.routing.managed.deployment_controller_policy import (
    ACTIVATION_ACTIVE,
    DeploymentPolicy,
    DeploymentPolicyHost,
    RoutingDeploymentError,
    RoutingReadinessTimeoutError,
)
from reef.routing.managed.policy import (
    CommittedPolicy,
    PolicyStateStore,
    RouterManagementClient,
    RouterPolicyError,
    RouterRuntime,
)
from reef.routing.managed.reef_lifecycle_client import (
    MAX_SOCKET_PATH_BYTES,
    LifecycleStatus,
    ReefLifecycleClient,
    RoutingControlError,
    RoutingControlTimeoutError,
)
from reef.routing.managed.registry import DeploymentOwnership, DeploymentRegistry
from reef.routing.managed.renderer import (
    MANAGEMENT_TOKEN_ENV,
    SELECTION_TOKEN_ENV,
    ManagedRoutingRender,
    check_domain_classifier,
    generate,
    router_configuration,
    write_private_document,
)
from reef.routing.managed.settings import RoutedServiceSettings, RoutingDeploymentSettings
from reef.routing.manifest import MAX_READINESS_TIMEOUT_SECONDS, RoutingSnapshot
from reef.routing.preview import RESPONSE_WRITE_ALLOWANCE_SECONDS

logger = logging.getLogger(__name__)
#: Consecutive failed router readiness checks before the router counts as failed.
READINESS_FAILURE_LIMIT = 3
#: Consecutive failed periodic Docker inspections before the container counts as failed.
INSPECT_FAILURE_LIMIT = 3
#: aiohttp moves a deadline of five seconds or more up to the next whole second of loop time.
AIOHTTP_DEADLINE_ROUNDING_SECONDS = 1.0
#: Time for the child's reply to an ``open`` after its last readiness check.
OPEN_REPLY_ALLOWANCE_SECONDS = 5.0
#: The private log of the latest router image build, in the deployment's registry directory.
IMAGE_BUILD_LOG = "semantic-router-build.log"


class RoutingDeploymentController(DeploymentPolicyHost):
    """Serialize startup, observation, bounded recovery, policy updates and shutdown mutations.

    One owner process holds the registry lock and is the only caller of the mutating methods. Signal handlers
    only set stop intent. No monitor thread may mutate the container deployment. The startup future is joined
    before cleanup.

    ``policy`` holds the router's settings. ``service`` holds the settings of the Reef server that the controller
    reads.

    A new controller is not prepared: ``ownership``, ``control``, ``management``, ``event_stream`` and
    ``semantic_router_image`` are None, ``snapshot_version`` is empty and ``directory`` is a placeholder.
    A stop during image resolution lets ``prepare`` return with those initial values. A preparation error can
    leave a partial generation for shutdown. On success the controller owns the generation directory, its
    control socket and both clients. ``snapshot_version`` names the rendered snapshot, then the last snapshot
    the child confirmed active, even if the final journal write failed. ``semantic_router_image`` is the image
    the generation runs: the startup manifest's, or the one ``prepare`` resolved, under the registry lock and
    before any token or resource exists, when that manifest omits it. Every render of the generation uses it
    for a source that omits the image, so a policy update never resolves or builds one, and recovery reuses
    the frozen Compose file. ``begin_start`` subscribes ``event_stream``. Restoring lost observation and
    recovery replace it, and shutdown closes it.

    ``state`` is ``"new"`` or the last state given to ``event``, except the diagnostics ``policy_rejected``,
    ``policy_unchanged``, ``status_timeout`` and ``inspect_failed``, which leave it unchanged. The other states are ``prepared``,
    ``starting``, ``runtime_published``, ``ready``, ``observation_lost``, ``draining``, ``finalizing``, the
    ``policy_*`` update and rollback states, ``pending_policy_recovered``, ``unready``, ``recovering``,
    ``recovery_failed``, ``stopping``, ``stopped``, or a shutdown failure such as ``forced_shutdown`` or
    ``cleanup_incomplete``. ``tick`` acts only in ``ready``. A timed-out periodic status read only records
    ``status_timeout``. A reply that arrives is still checked. Status reads in startup, policy updates,
    drains and recovery keep their deadlines. Fewer than ``INSPECT_FAILURE_LIMIT`` consecutive
    ``ContainerCommandError`` or ``OSError`` failures on periodic inspection only record ``inspect_failed``
    and retry after one second; reaching the limit starts recovery, and ``RoutingOwnershipError`` stays
    fatal immediately. ``stop_requested`` and ``force_stop_requested`` only become
    true. ``closed`` means shutdown has begun and makes it run once. ``failed`` means some step failed.
    ``restart_count`` (≥ 0) never resets and is bounded by ``policy.max_restarts``. ``reload_requested`` is
    intent that ``tick`` consumes.

    ``runtime`` operates on the containers owned by the deployment in ``registry``. The set
    ``container_ids`` is empty or contains the string resource ID of the single router from the last
    successful readiness inspection. Recovery clears it before restart. ``control_directory`` is None
    until allocation, then the private socket directory until the owner releases it after child exit.
    ``start_pool`` and ``start_future`` track the initial start until joined, otherwise both
    are None. ``ready_deadline``, ``next_probe`` and ``next_inspect`` are monotonic times in
    seconds, initially zero. ``probe_failures`` counts consecutive failed readiness probes, and
    ``inspect_failures`` counts consecutive failed periodic Docker inspections.
    ``policy_updates`` uses this controller and its registry's ``policy_store`` for changes.
    ``policy_count`` counts staging attempts. ``cleanup_complete`` starts false and becomes
    true only after container removal succeeds during shutdown.

    Once prepared, ``drain`` closes admission and returns only after the child reports idle.
    It cancels outstanding work on force or timeout and refuses recovery if finalization expires.
    ``close_for_policy`` waits only for pending selections, without cancelling provider work.
    It returns the unchanged control revision when all routes are bound, or None on a stop
    or a selection timeout. A superseded revision or invalid child status fails the operation.
    ``recover`` drains before each bounded restart. ``shutdown`` joins startup, attempts each
    cleanup step once and releases the registry lock. The owner calls ``release_control_directory``
    after the child exits.
    """

    def __init__(
        self,
        policy: RoutingDeploymentSettings,
        service: RoutedServiceSettings,
        runtime: ContainerRuntime,
        *,
        registry_root: Path | None = None,
    ) -> None:
        self.policy = policy
        self.service = service
        self.runtime = runtime
        self.registry = DeploymentRegistry(policy.require_identity(), root=registry_root)
        self.ownership: DeploymentOwnership | None = None
        self.semantic_router_image: str | None = None
        self.snapshot_version = ""
        self.directory = Path()
        #: Short private directory holding the child's control socket, outside long state paths.
        self.control_directory: Path | None = None
        self.control: ReefLifecycleClient | None = None
        self.event_stream: ContainerEventStream | None = None
        self.container_ids: set[str] = set()
        self.start_pool: ThreadPoolExecutor | None = None
        self.start_future: Future[None] | None = None
        self.restart_count = 0
        self.stop_requested = False
        self.force_stop_requested = False
        self.closed = False
        self.failed = False
        self.state = "new"
        self.next_probe = 0.0
        self.next_inspect = 0.0
        self.probe_failures = 0
        self.inspect_failures = 0
        self.cleanup_complete = False
        self.ready_deadline = 0.0
        self.reload_requested = False
        self.policy_store = PolicyStateStore(self.registry.directory / "policy-state.json")
        self.management: RouterManagementClient | None = None
        self.policy_count = 0
        self.policy_updates = DeploymentPolicy(self)

    def request_stop(self, *, force: bool = False) -> None:
        self.stop_requested = True
        self.force_stop_requested = self.force_stop_requested or force

    def request_reload(self) -> None:
        """Signal-safe: record intent only; ``tick`` applies it between other lifecycle steps."""
        self.reload_requested = True

    def event(self, state: str, **details: str | int | float | bool) -> None:
        # These outcomes leave the committed policy serving. Keep monitoring it
        # and accepting later reloads instead of treating the diagnostic as a phase.
        if state not in {"policy_rejected", "policy_unchanged", "status_timeout", "inspect_failed"}:
            self.state = state
        data = {"monotonic_seconds": time.monotonic(), "state": state, "restarts": self.restart_count, **details}
        line = json.dumps(data, sort_keys=True)
        # The event file and stderr are diagnostics. Failing to write them must not stop a healthy deployment.
        if self.ownership is not None:
            path = self.directory / "lifecycle-events.jsonl"
            try:
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
                path.chmod(0o600)
            except OSError as exc:
                # The fallback can also fail to open its file or write to a closed stream.
                with contextlib.suppress(OSError, ValueError):
                    logger.warning("routing lifecycle event %s was not written to %s: %s", state, path, exc)
        # A broken stderr raises OSError and a closed one ValueError. Nothing reports either; the event file
        # keeps the line.
        with contextlib.suppress(OSError, ValueError):
            print("[reef-routing] " + line, file=sys.stderr, flush=True)

    def render(self, source: Path, output: Path, ownership: DeploymentOwnership) -> RoutingSnapshot:
        return generate(
            source,
            output,
            ManagedRoutingRender(
                self.policy,
                ownership.deployment_id,
                ownership.owner_id,
                ownership.generation,
                self.semantic_router_image,
            ),
        )

    def prepare(self) -> None:
        """Make one new generation ready to start.

        The startup manifest is read once, under the registry lock, and that document is both the one whose
        image is decided and the one the generation renders: a change to the file during a long build reaches
        the deployment only as a later policy update. A manifest that omits the router image gets the image
        ``ContainerRuntime.resolve_image`` resolves, building it if no cached one exists. That happens before
        the previous generation's resources are removed and before any router token exists, so the build never
        receives one. A stop requested by then makes ``prepare`` return at once, before it creates or removes
        anything; the caller checks ``stop_requested`` and does not start.
        """
        if sys.platform != "linux":
            raise ValueError("managed routing requires a local Linux Docker host")
        self.validate_manifest(recover=True)
        self.registry.acquire()
        try:
            self.runtime.ensure_available()
            # Decided under the lock: an interrupted update restarts from its committed pair.
            source = self.startup_source()
            try:
                startup = yaml.safe_load(source.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                raise ValueError(f"invalid routing manifest YAML in {source}") from exc
            image = RoutingSnapshot.from_mapping(startup).semantic_router_image
            if image is None:
                try:
                    image = self.runtime.resolve_image(
                        self.registry.directory / IMAGE_BUILD_LOG,
                        self.policy.image_build_timeout_seconds,
                        lambda: self.stop_requested,
                    )
                except InterruptedError:
                    if not self.stop_requested:
                        raise
                    return
            if self.stop_requested:
                # The caller stops before any Compose command; no resource was created or removed.
                return
            self.semantic_router_image = image
            previous = self.registry.load()
            if previous is not None:
                self.runtime.remove(previous, self.policy.container_stop_timeout_seconds)
                remaining = self.runtime.inspect(previous)
                if remaining.containers or remaining.network_ids:
                    raise RoutingDeploymentError("previous routing generation did not clean up")
            generation = uuid.uuid4().hex
            self.directory = self.registry.directory / "generations" / generation
            self.directory.mkdir(mode=0o700, parents=True)
            self.directory.chmod(0o700)
            # Save before rendering or creating resources, including a partial startup.
            self.ownership = self.registry.prepare(generation, self.directory)
            control_directory = self.control_directory = Path(tempfile.mkdtemp(prefix="reef-ctl-"))
            control_directory.chmod(0o700)
            control_socket = control_directory / "control.sock"
            if len(os.fsencode(control_socket)) > MAX_SOCKET_PATH_BYTES:
                raise RoutingDeploymentError("the control socket path is too long; set a shorter TMPDIR")
            # Distinct credentials for every generation; none of them is a client, model or control token.
            management_token, selection_token = secrets.token_urlsafe(48), secrets.token_urlsafe(48)
            self.runtime.use_environment(
                {MANAGEMENT_TOKEN_ENV: management_token, SELECTION_TOKEN_ENV: selection_token}
            )
            self.management = RouterManagementClient(self.policy.sr_management_port, management_token)
            # The generation renders the document read above, never the file again.
            with tempfile.TemporaryDirectory(prefix="startup-", dir=self.registry.directory) as temporary:
                frozen = Path(temporary) / "manifest.yaml"
                write_private_document(frozen, startup)
                rendered = self.render(frozen, self.directory, self.ownership)
            self.snapshot_version = rendered.version
            control_token = secrets.token_urlsafe(48)
            control_data = {
                "deployment_id": self.ownership.deployment_id,
                "generation": generation,
                "control_token": control_token,
                "snapshot_version": rendered.version,
                "finalization_timeout_seconds": self.policy.finalization_timeout_seconds,
                "selection_token": selection_token,
                "control_socket": str(control_socket),
            }
            descriptor = os.open(self.directory / "control.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(control_data, stream)
            self.control = ReefLifecycleClient(
                control_socket,
                self.ownership.deployment_id,
                generation,
                control_token,
                open_timeout_seconds=self.open_timeout_seconds(rendered),
            )
            # The resolved image and the version it gives the generation; neither is a secret.
            self.event("prepared", semantic_router_image=image, snapshot_version=rendered.version)
        except BaseException:
            # The caller's finally invokes shutdown while this owner still
            # holds the lock, including partially rendered generations.
            self.failed = True
            raise

    def open_timeout_seconds(self, snapshot: RoutingSnapshot) -> float:
        """The longest one ``open`` of ``snapshot`` takes when every readiness check is healthy but slow.

        The child checks the providers one after another, then previews each Scenario. It checks each
        distinct provider URL and credential once, so the enabled-target count bounds those checks
        without resolving credentials here. Each check gets the child's own timeout.
        """
        provider_check_seconds = min(self.service.inference_timeout_seconds, MAX_READINESS_TIMEOUT_SECONDS)
        preview_seconds = self.policy.selection_timeout_seconds + RESPONSE_WRITE_ALLOWANCE_SECONDS
        enabled_targets = sum(target.enabled for target in snapshot.targets.values())
        return (
            enabled_targets * (provider_check_seconds + AIOHTTP_DEADLINE_ROUNDING_SECONDS)
            + len(snapshot.scenarios) * (preview_seconds + AIOHTTP_DEADLINE_ROUNDING_SECONDS)
            + OPEN_REPLY_ALLOWANCE_SECONDS
        )

    def validate_candidate(self) -> str | None:
        """Check the candidate privately, without Docker or any ownership change, and return its snapshot version.

        The version is None when the source omits the router image: the version names the image, which only
        startup resolves. The source, the settings and a domain classifier are checked as a render checks them.
        """
        return self.validate_manifest(recover=False)

    def validate_manifest(self, *, recover: bool) -> str | None:
        """Startup can recover a committed pair even when the operator's candidate is invalid."""
        service = self.service
        if service.routing_manifest is None or not service.has_tokens or service.host != "127.0.0.1":
            raise ValueError("managed routing requires routing_manifest, tokens and reef.host=127.0.0.1")
        if service.port == self.policy.sr_management_port:
            raise ValueError("reef.port must differ from routing sr_management_port")
        source = self.startup_source() if recover else Path(service.routing_manifest)
        snapshot = RoutingSnapshot.load(source)
        if snapshot.semantic_router_image is None:
            check_domain_classifier(snapshot)
            router_configuration(snapshot, self.policy)
            return None
        with tempfile.TemporaryDirectory(prefix="reef-routing-validate-") as temporary:
            directory = Path(temporary)
            directory.chmod(0o700)
            candidate = generate(
                source,
                directory / "candidate",
                ManagedRoutingRender(self.policy, self.registry.deployment_id, "validation", "validation"),
            )
            return candidate.version

    def require_clients(self) -> tuple[DeploymentOwnership, ReefLifecycleClient]:
        if self.ownership is None or self.control is None:
            raise RoutingDeploymentError("routing deployment has not been prepared")
        return self.ownership, self.control

    def begin_start(self) -> None:
        ownership, _ = self.require_clients()
        self.ready_deadline = time.monotonic() + self.policy.ready_timeout_seconds
        self.event("starting")
        self.event_stream = self.runtime.events(ownership)
        self.start_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reef-routing-start")
        self.start_future = self.start_pool.submit(
            self.runtime.start, self.directory / "compose.yaml", ownership, self.policy.ready_timeout_seconds
        )

    def join_start(self) -> None:
        if self.start_pool is not None:
            self.start_pool.shutdown(wait=True, cancel_futures=True)
            self.start_pool = None
        if self.start_future is not None:
            future = self.start_future
            self.start_future = None
            future.result()

    def check_status(self, status: LifecycleStatus) -> None:
        ownership, _ = self.require_clients()
        if (
            status.deployment_id != ownership.deployment_id
            or status.generation != ownership.generation
            or status.snapshot_version != self.snapshot_version
        ):
            raise RoutingDeploymentError("REEF generation or routing snapshot mismatch")
        if status.stopping:
            raise RoutingDeploymentError("REEF is terminally stopping")

    def inspect_ready(self, inventory: ContainerInventory) -> None:
        if len(inventory.containers) != 1 or inventory.containers[0].service != "semantic-router":
            raise RoutingControlError("the routing container is missing or not the only one")
        router = inventory.containers[0]
        if not router.running or router.paused:
            raise RoutingControlError("the routing container is not running")
        if router.health != "healthy":
            raise RoutingControlError("Semantic Router is not healthy")
        self.container_ids = {router.resource_id}

    def committed_policy(self) -> CommittedPolicy:
        committed = self.policy_store.load().committed
        if committed is None:
            raise RoutingDeploymentError("routing policy state has no committed pair")
        return committed

    def wait_ready(
        self, *, initial: bool = True, policy_close_revision: int | None = None, abort_policy: bool = False
    ) -> None:
        """Verify the committed pair before opening. A pre-PUT abort may only reopen the unchanged pair."""
        ownership, control = self.require_clients()
        deadline = self.ready_deadline
        command = (
            control.request
            if policy_close_revision is None
            else partial(control.request, policy_close_revision=policy_close_revision)
        )
        attempted_policy_opens: set[int] = set()
        while not self.stop_requested and time.monotonic() < deadline:
            if not initial:
                # The existing REEF child must survive every routing replacement.
                try:
                    status = self.status_before(control, deadline)
                except RoutingControlError as exc:
                    raise RoutingDeploymentError("REEF lifecycle unavailable during recovery") from exc
                if status is None:
                    break
                self.check_status(status)
            try:
                self.inspect_ready(self.runtime.inspect(ownership))
                status = control.request(deadline=deadline)
                self.check_status(status)
                # A lost OPEN reply may have already reopened this policy cycle. Verify the pair again,
                # but never issue another command for a cycle that the child has finished.
                opened = status.accepting and status.control_revision in attempted_policy_opens
                if policy_close_revision is not None and not opened and not status.policy_closed:
                    raise RoutingDeploymentError("the policy close ended before the router was verified")
                if policy_close_revision is None and status.drain_pending_writes != 0:
                    raise RoutingControlError("request records are still finalizing")
                # Every open, including startup, rollback and container recovery, checks the router runtime.
                runtime_hash = self.policy_updates.check_router_policy(deadline)
                if status.router_config_hash != runtime_hash:
                    if opened or abort_policy:
                        raise RoutingDeploymentError("the child does not have the verified routing runtime")
                    if self.stop_requested:
                        break
                    command(
                        "activate",
                        publication={
                            "manifest_path": self.committed_policy().manifest,
                            "snapshot_version": self.snapshot_version,
                            "router_config_hash": runtime_hash,
                            "expected_snapshot_version": self.snapshot_version,
                        },
                        deadline=deadline,
                    )
                    self.event("runtime_published", router_config_hash=runtime_hash)
            except RoutingControlError as exc:
                if not exc.retryable:
                    raise RoutingDeploymentError(str(exc)) from exc
                time.sleep(0.2)
                continue
            if self.stop_requested:
                break
            event_failure = self.observe_events()
            if event_failure is not None:
                raise RoutingDeploymentError("routing observation failed before opening acceptance")
            if self.stop_requested:
                break
            try:
                # The child checks every provider and previews one message per Scenario under the published
                # runtime before it opens. It never opens after this call's first attempt has ended.
                if not opened:
                    command("abort_policy" if abort_policy else "open", deadline=deadline)
            except RoutingControlError as exc:
                if policy_close_revision is not None:
                    attempted_policy_opens.add(control.revision)
                if not exc.retryable:
                    raise RoutingDeploymentError(str(exc)) from exc
                # A final write submitted after our status snapshot (409), or a readiness preview that failed
                # (503). Recheck identity, the router and terminal state before trying again.
                time.sleep(0.2)
                continue
            if self.stop_requested:
                control.request("close")
                raise InterruptedError("routing stop arrived while opening acceptance")
            self.event("ready")
            self.next_probe = time.monotonic() + 1
            self.next_inspect = time.monotonic() + 5
            self.probe_failures = 0
            self.inspect_failures = 0
            return
        if self.stop_requested:
            raise InterruptedError("routing startup stopped")
        raise RoutingReadinessTimeoutError("routing deployment did not become ready before its deadline")

    def complete_start(self) -> None:
        self.join_start()
        self.wait_ready()

    def observe_events(self) -> str | None:
        if self.event_stream is None:
            return "stream_disconnected"
        while True:
            event = self.event_stream.poll()
            if event is None:
                return None
            if event.action == "stream_disconnected":
                return event.action
            if event.container_id in self.container_ids and event.action in {
                "die",
                "destroy",
                "pause",
                "health_status: unhealthy",
            }:
                return "container_failure"

    def reconnect_events(self) -> str | None:
        """Restore observation and reopen admission, or return the router failure the new inventory shows.

        Only a failed router in a trusted owned inventory, seen through a new event stream that has not
        disconnected, is returned for recovery. A failure to restore observation or to read the inventory,
        an ownership conflict, or lost REEF control propagates.
        """
        ownership, control = self.require_clients()
        control.request("close")
        self.event("observation_lost")
        if self.event_stream is not None:
            self.event_stream.close()
        self.event_stream = self.runtime.events(ownership)
        # Re-inspection is mandatory; Docker's bounded event history is not a log.
        inventory = self.runtime.inspect(ownership)
        try:
            self.inspect_ready(inventory)
        except RoutingControlError:
            # Recovery needs a working observer. Read every event the new stream already queued: one call
            # stops at a container failure, which can precede a disconnect.
            observed = self.observe_events()
            while observed == "container_failure":
                observed = self.observe_events()
            if observed == "stream_disconnected":
                raise RoutingControlError("the restored Docker event stream disconnected again") from None
            return "container_health"
        self.ready_deadline = time.monotonic() + self.policy.ready_timeout_seconds
        self.wait_ready(initial=False)
        return None

    def router_failure(self) -> str | None:
        """The router's failure, if its readiness or active runtime no longer matches the committed pair.

        Periodic checks read ``/ready`` and ``/api/v1/config/hash`` only; they never send selection previews.
        """
        management = self.management
        if management is None:
            return None
        committed = self.policy_store.load().committed
        runtime: RouterRuntime | None
        try:
            runtime = management.runtime_hashes()
            ready = management.ready()
        except RouterPolicyError:
            runtime, ready = None, False
        if (
            runtime is not None
            and committed is not None
            and (
                runtime.activation_status != ACTIVATION_ACTIVE or runtime.active_runtime_hash != committed.runtime_hash
            )
        ):
            return "router_runtime_changed"
        if ready and runtime is not None:
            self.probe_failures = 0
            return None
        self.probe_failures += 1
        return "router_health" if self.probe_failures >= READINESS_FAILURE_LIMIT else None

    def tick(self) -> None:
        if self.stop_requested or self.state != "ready":
            return
        if self.reload_requested:
            self.policy_updates.update_policy()
            return
        ownership, control = self.require_clients()
        event = self.observe_events()
        if event == "stream_disconnected":
            try:
                failure = self.reconnect_events()
            except InterruptedError:
                if not self.stop_requested:
                    raise
                return
            except (RoutingControlError, ContainerCommandError) as exc:
                raise RoutingDeploymentError("routing observation could not be restored") from exc
            if failure is not None:
                # Observation is restored; the same bounded recovery as a periodic inspection applies.
                self.recover(failure)
            return
        failure = event
        now = time.monotonic()
        if now >= self.next_probe and failure is None:
            self.next_probe = now + 1
            try:
                self.check_status(control.request())
            except RoutingControlTimeoutError:
                # A child event loop busy with a large request can miss this read. The orchestrator's watchdog
                # stops the stack when the child exits, so only a reply is checked here; the router checks go on.
                self.event("status_timeout")
            except RoutingControlError as exc:
                # Losing the REEF control boundary cannot be repaired by restarting SR.
                raise RoutingDeploymentError("REEF lifecycle unavailable") from exc
            failure = self.router_failure()
        if now >= self.next_inspect and failure is None:
            self.next_inspect = now + 5
            try:
                inventory = self.runtime.inspect(ownership)
            except (ContainerCommandError, OSError) as exc:
                self.inspect_failures += 1
                self.event("inspect_failed", reason=str(exc)[:300], failures=self.inspect_failures)
                if self.inspect_failures >= INSPECT_FAILURE_LIMIT:
                    failure = "container_health"
                else:
                    self.next_inspect = time.monotonic() + 1
            else:
                self.inspect_failures = 0
                try:
                    self.inspect_ready(inventory)
                except RoutingControlError:
                    failure = "container_health"
        if failure is not None:
            self.recover(failure)

    @staticmethod
    def status_before(control: ReefLifecycleClient, deadline: float) -> LifecycleStatus | None:
        """The child's status, or None when the phase ending at ``deadline`` ran out during the read.

        Raises:
            RoutingControlError: The read failed, or it timed out while the phase still had time.
        """
        try:
            return control.request(deadline=deadline)
        except RoutingControlTimeoutError:
            if time.monotonic() < deadline:
                raise
            return None

    def drain(self, *, recovery: bool) -> None:
        """Close admission and wait for idle. ``recovery`` labels the drain and finalization events.

        On force or expiry of the drain timeout, cancel active requests and wait for finalization.
        An invalid status or a child still busy at the final deadline raises ``RoutingDeploymentError``.
        A failed lifecycle request propagates its control error. Neither failure permits removal
        during recovery. Shutdown records the failure and continues cleanup.
        """
        ownership, control = self.require_clients()
        closed = control.request("close")
        # Close supersedes the activation revision. Its reply settles a lost activation reply.
        if self.policy_updates.pending_activation is not None:
            if closed.deployment_id != ownership.deployment_id or closed.generation != ownership.generation:
                raise RoutingDeploymentError("REEF generation or routing snapshot mismatch")
            if closed.snapshot_version == self.policy_updates.pending_activation:
                self.snapshot_version = closed.snapshot_version
            self.check_status(closed)
            self.policy_updates.pending_activation = None
        self.event("draining", recovery=recovery)
        deadline = time.monotonic() + self.policy.drain_timeout_seconds
        while time.monotonic() < deadline and not self.force_stop_requested:
            status = self.status_before(control, deadline)
            if status is None:
                break
            self.check_status(status)
            if status.idle:
                return
            time.sleep(0.05)
        # The forced close and every status read after it share the finalization deadline.
        deadline = time.monotonic() + self.policy.finalization_timeout_seconds
        control.request("close", cancel_active=True, deadline=deadline)
        self.event("finalizing", recovery=recovery)
        while time.monotonic() < deadline:
            status = self.status_before(control, deadline)
            if status is None:
                break
            self.check_status(status)
            if status.idle:
                return
            time.sleep(0.05)
        raise RoutingDeploymentError("request or record finalization exceeded its deadline; recovery prohibited")

    def close_for_policy(self) -> int | None:
        """Return the policy close revision once all admitted routes are bound. Never cancel provider work.

        On a selection timeout, verify and reopen the unchanged policy before returning None.
        A stop returns None and leaves admission closed for shutdown. A superseding close or
        invalid status raises ``RoutingDeploymentError``. Control and readiness errors propagate.
        """
        _, control = self.require_clients()
        status = control.request("close_policy")
        revision = status.control_revision
        self.event("draining", recovery=False)
        deadline = time.monotonic() + self.policy.drain_timeout_seconds
        while not self.stop_requested:
            self.check_status(status)
            if not status.policy_closed or status.control_revision != revision:
                raise RoutingDeploymentError("policy close was superseded before all routes were bound")
            if status.pending_selections == 0:
                return revision
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            updated = self.status_before(control, deadline)
            if updated is None:
                break
            status = updated
            if status.pending_selections:
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        if not self.stop_requested:
            self.event("policy_rejected", reason="timed out waiting for routing selection")
            self.ready_deadline = time.monotonic() + self.policy.ready_timeout_seconds
            self.wait_ready(initial=False, policy_close_revision=revision, abort_policy=True)
        return None

    def startup_source(self) -> Path:
        """The manifest a new generation renders.

        Normally the configured source. After an owner stopped during an update,
        the committed manifest instead: the source may hold the uncommitted
        candidate. Without that copy, startup stays closed for an operator.
        """
        if self.service.routing_manifest is None:
            raise ValueError("managed routing requires routing_manifest")
        state = self.policy_store.load()
        if state.pending is None:
            return Path(self.service.routing_manifest)
        source = None if state.committed is None else Path(state.committed.source)
        if source is None or not source.is_file():
            raise RoutingDeploymentError(
                "an interrupted policy update has no committed manifest copy; recover the deployment explicitly"
            )
        return source

    def recover(self, reason: str) -> None:
        """Mark the prepared deployment unready for ``reason``. Fail immediately under fail-stop policy.

        Bounded recovery drains before each removal and charges one restart before removing
        containers. Retry known start failures and readiness timeouts until ready or stopped.
        Exhaustion, an unknown mutation outcome or loss of lifecycle control raises a deployment
        error. A stop request ends recovery without opening another generation.
        """
        ownership, control = self.require_clients()
        self.event("unready", reason=reason)
        if self.policy.restart_policy != "bounded":
            raise RoutingDeploymentError("routing dependency failed; fail_stop policy")
        while not self.stop_requested:
            # Drain before every removal. An OPEN whose reply came too late may have reopened admission during
            # the last attempt, so a request admitted since then must finish, or be cancelled, first.
            self.drain(recovery=True)
            if self.stop_requested:
                break
            if self.restart_count >= self.policy.max_restarts:
                raise RoutingDeploymentError("routing restart budget exhausted")
            self.restart_count += 1
            self.event("recovering", reason=reason)
            if self.event_stream is not None:
                self.event_stream.close()
                self.event_stream = None
            self.runtime.remove(ownership, self.policy.container_stop_timeout_seconds)
            self.container_ids.clear()
            backoff = self.policy.restart_backoff_seconds[
                min(self.restart_count - 1, len(self.policy.restart_backoff_seconds) - 1)
            ]
            deadline = time.monotonic() + backoff
            while time.monotonic() < deadline and not self.stop_requested:
                time.sleep(0.05)
            if self.stop_requested:
                return
            try:
                try:
                    self.check_status(control.request())
                except RoutingControlError as exc:
                    raise RoutingDeploymentError("REEF lifecycle unavailable during recovery") from exc
                self.ready_deadline = time.monotonic() + self.policy.ready_timeout_seconds
                self.probe_failures = 0
                self.inspect_failures = 0
                self.event_stream = self.runtime.events(ownership)
                self.runtime.start(self.directory / "compose.yaml", ownership, self.policy.ready_timeout_seconds)
                self.wait_ready(initial=False)
                return
            except InterruptedError:
                if not self.stop_requested:
                    raise
                return
            except ContainerCommandError as exc:
                # Unknown mutations must not race a replacement container.
                if exc.outcome_unknown:
                    raise RoutingDeploymentError(
                        "routing mutation outcome unknown; manual reconciliation required"
                    ) from exc
                self.event("recovery_failed")
            except RoutingReadinessTimeoutError:
                self.event("recovery_failed")
        self.event("stopping")

    def shutdown_failure(self, state: str) -> None:
        self.failed = True
        try:
            self.event(state)
        except Exception:
            # Broken diagnostics must not skip container or native teardown.
            self.state = state

    def release_control_directory(self) -> None:
        """Remove the private control directory once the child has exited, and only its socket inside.

        The child unlinks its own socket when it stops; one left by a crashed
        child is removed only if it is still a socket in this private directory.
        """
        directory = self.control_directory
        if directory is None:
            return
        socket_path = directory / "control.sock"
        try:
            metadata = os.lstat(socket_path)
        except FileNotFoundError:
            metadata = None
        if metadata is not None:
            if not stat.S_ISSOCK(metadata.st_mode):
                raise RoutingDeploymentError("the control directory holds an unexpected file; left in place")
            socket_path.unlink()
        directory.rmdir()
        self.control_directory = None

    def shutdown(self) -> None:
        """Stop once and release the registry lock even if cleanup fails.

        Join startup first. With ownership, drain the child when present, close observation,
        remove containers and request child stop. Record each failure and continue cleanup.
        The owner releases the socket directory separately after the child exits.
        """
        if self.closed:
            return
        self.closed = True
        self.stop_requested = True
        try:
            try:
                self.join_start()
            except Exception:
                self.shutdown_failure("startup_join_failed")
            if self.ownership is None:
                return
            control = self.control
            if control is not None:
                try:
                    self.drain(recovery=False)
                except Exception:
                    self.shutdown_failure("forced_shutdown")
            if self.event_stream is not None:
                try:
                    self.event_stream.close()
                except Exception:
                    self.shutdown_failure("observer_cleanup_failed")
                self.event_stream = None
            try:
                self.runtime.remove(self.ownership, self.policy.container_stop_timeout_seconds)
                self.cleanup_complete = True
            except Exception:
                self.shutdown_failure("cleanup_incomplete")
            if control is not None:
                try:
                    control.request("stop", cancel_active=True)
                except Exception:
                    self.shutdown_failure("terminal_stop_failed")
            try:
                self.event("stopped", cleanup_complete=self.cleanup_complete)
            except Exception:
                self.shutdown_failure("shutdown_diagnostics_failed")
        finally:
            self.registry.release()
