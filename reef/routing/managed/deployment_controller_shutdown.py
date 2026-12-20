"""Drain, recovery, and shutdown lifecycle for ``RoutingDeploymentController``."""

from __future__ import annotations

import os
import stat
import time
from abc import ABC, abstractmethod
from pathlib import Path

from reef.routing.managed.containers import ContainerCommandError, ContainerEventStream, ContainerRuntime
from reef.routing.managed.deployment_controller_policy import (
    PolicyCloseGate,
    RoutingDeploymentError,
    RoutingReadinessTimeoutError,
)
from reef.routing.managed.policy import PolicyStateStore
from reef.routing.managed.reef_lifecycle_client import (
    LifecycleStatus,
    ReefLifecycleClient,
    RoutingControlError,
    RoutingControlTimeoutError,
)
from reef.routing.managed.registry import DeploymentOwnership, DeploymentRegistry
from reef.routing.managed.settings import RoutedServiceSettings, RoutingDeploymentSettings


class RoutingDeploymentShutdownHost(ABC):
    """Host attributes and hooks that ``RoutingDeploymentShutdown`` reads and updates.

    Purpose: decouples drain, bounded recovery, and shutdown from
    ``RoutingDeploymentController`` without a mixin or ``TYPE_CHECKING`` import cycle.
    """

    cleanup_complete: bool
    closed: bool
    container_ids: set[str]
    control: ReefLifecycleClient | None
    control_directory: Path | None
    directory: Path
    event_stream: ContainerEventStream | None
    failed: bool
    force_stop_requested: bool
    ownership: DeploymentOwnership | None
    policy: RoutingDeploymentSettings
    policy_store: PolicyStateStore
    probe_failures: int
    ready_deadline: float
    registry: DeploymentRegistry
    restart_count: int
    runtime: ContainerRuntime
    service: RoutedServiceSettings
    state: str
    stop_requested: bool

    @abstractmethod
    def check_status(self, status: LifecycleStatus) -> None:
        """Verify that ``status`` matches the prepared deployment generation."""

    @abstractmethod
    def event(self, state: str, **details: str | int | float | bool) -> None:
        """Record a lifecycle event."""

    @abstractmethod
    def join_start(self) -> None:
        """Join any in-flight startup task before cleanup."""

    @abstractmethod
    def require_clients(self) -> tuple[DeploymentOwnership, ReefLifecycleClient]:
        """Return the prepared deployment ownership and lifecycle client."""

    @abstractmethod
    def wait_ready(
        self, *, initial: bool = True, policy_close_revision: int | None = None, abort_policy: bool = False
    ) -> None:
        """Verify the committed pair and wait until the deployment is ready."""


class RoutingDeploymentShutdown(PolicyCloseGate):
    """Drain, bounded recovery, policy close, and shutdown operations.

    Purpose: runs drain, bounded container recovery, policy-close gating, control-directory
    cleanup, and idempotent shutdown for a ``RoutingDeploymentController``.
    """

    def __init__(self, host: RoutingDeploymentShutdownHost) -> None:
        self._host = host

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
        """Close REEF admission and wait for its work; cancel what remains after the drain deadline."""
        _, control = self._host.require_clients()
        control.request("close")
        self._host.event("draining", recovery=recovery)
        deadline = time.monotonic() + self._host.policy.drain_timeout_seconds
        while time.monotonic() < deadline and not self._host.force_stop_requested:
            status = self.status_before(control, deadline)
            if status is None:
                break
            self._host.check_status(status)
            if status.idle:
                return
            time.sleep(0.05)
        # The forced close and every status read after it share the finalization deadline.
        deadline = time.monotonic() + self._host.policy.finalization_timeout_seconds
        control.request("close", cancel_active=True, deadline=deadline)
        self._host.event("finalizing", recovery=recovery)
        while time.monotonic() < deadline:
            status = self.status_before(control, deadline)
            if status is None:
                break
            self._host.check_status(status)
            if status.idle:
                return
            time.sleep(0.05)
        raise RoutingDeploymentError("request or record finalization exceeded its deadline; recovery prohibited")

    def close_for_policy(self) -> int | None:
        """Return the policy close revision once all admitted routes are bound. Never cancel provider work.

        On a selection timeout no SR mutation has begun. Verify the unchanged pair and reopen it, then
        return None. A stop also returns None and leaves admission closed for shutdown.
        """
        _, control = self._host.require_clients()
        status = control.request("close_policy")
        revision = status.control_revision
        self._host.event("draining", recovery=False)
        deadline = time.monotonic() + self._host.policy.drain_timeout_seconds
        while not self._host.stop_requested:
            self._host.check_status(status)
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
        if not self._host.stop_requested:
            self._host.event("policy_rejected", reason="timed out waiting for routing selection")
            self._host.ready_deadline = time.monotonic() + self._host.policy.ready_timeout_seconds
            self._host.wait_ready(initial=False, policy_close_revision=revision, abort_policy=True)
        return None

    def startup_source(self) -> Path:
        """The manifest a new generation renders.

        Normally the configured source. After an owner stopped during an update,
        the committed manifest instead: the source may hold the uncommitted
        candidate. Without that copy, startup stays closed for an operator.
        """
        if self._host.service.routing_manifest is None:
            raise ValueError("managed routing requires routing_manifest")
        state = self._host.policy_store.load()
        if state.pending is None:
            return Path(self._host.service.routing_manifest)
        source = None if state.committed is None else Path(state.committed.source)
        if source is None or not source.is_file():
            raise RoutingDeploymentError(
                "an interrupted policy update has no committed manifest copy; recover the deployment explicitly"
            )
        return source

    def recover(self, reason: str) -> None:
        ownership, control = self._host.require_clients()
        self._host.event("unready", reason=reason)
        if self._host.policy.restart_policy != "bounded":
            raise RoutingDeploymentError("routing dependency failed; fail_stop policy")
        while not self._host.stop_requested:
            # Drain before every removal. An OPEN whose reply came too late may have reopened admission during
            # the last attempt, so a request admitted since then must finish, or be cancelled, first.
            self.drain(recovery=True)
            if self._host.stop_requested:
                break
            if self._host.restart_count >= self._host.policy.max_restarts:
                raise RoutingDeploymentError("routing restart budget exhausted")
            self._host.restart_count += 1
            self._host.event("recovering", reason=reason)
            if self._host.event_stream is not None:
                self._host.event_stream.close()
                self._host.event_stream = None
            self._host.runtime.remove(ownership, self._host.policy.container_stop_timeout_seconds)
            self._host.container_ids.clear()
            backoff = self._host.policy.restart_backoff_seconds[
                min(self._host.restart_count - 1, len(self._host.policy.restart_backoff_seconds) - 1)
            ]
            deadline = time.monotonic() + backoff
            while time.monotonic() < deadline and not self._host.stop_requested:
                time.sleep(0.05)
            if self._host.stop_requested:
                return
            try:
                try:
                    self._host.check_status(control.request())
                except RoutingControlError as exc:
                    raise RoutingDeploymentError("REEF lifecycle unavailable during recovery") from exc
                self._host.ready_deadline = time.monotonic() + self._host.policy.ready_timeout_seconds
                self._host.probe_failures = 0
                self._host.event_stream = self._host.runtime.events(ownership)
                self._host.runtime.start(
                    self._host.directory / "compose.yaml", ownership, self._host.policy.ready_timeout_seconds
                )
                self._host.wait_ready(initial=False)
                return
            except InterruptedError:
                if not self._host.stop_requested:
                    raise
                return
            except ContainerCommandError as exc:
                # Unknown mutations must not race a replacement container.
                if exc.outcome_unknown:
                    raise RoutingDeploymentError(
                        "routing mutation outcome unknown; manual reconciliation required"
                    ) from exc
                self._host.event("recovery_failed")
            except RoutingReadinessTimeoutError:
                self._host.event("recovery_failed")
        self._host.event("stopping")

    def shutdown_failure(self, state: str) -> None:
        self._host.failed = True
        try:
            self._host.event(state)
        except Exception:
            # Broken diagnostics must not skip container or native teardown.
            self._host.state = state

    def release_control_directory(self) -> None:
        """Remove the private control directory once the child has exited, and only its socket inside.

        The child unlinks its own socket when it stops; one left by a crashed
        child is removed only if it is still a socket in this private directory.
        """
        directory = self._host.control_directory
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
        self._host.control_directory = None

    def shutdown(self) -> None:
        if self._host.closed:
            return
        self._host.closed = True
        self._host.stop_requested = True
        try:
            try:
                self._host.join_start()
            except Exception:
                self.shutdown_failure("startup_join_failed")
            if self._host.ownership is None:
                return
            control = self._host.control
            if control is not None:
                try:
                    self.drain(recovery=False)
                except Exception:
                    self.shutdown_failure("forced_shutdown")
            if self._host.event_stream is not None:
                try:
                    self._host.event_stream.close()
                except Exception:
                    self.shutdown_failure("observer_cleanup_failed")
                self._host.event_stream = None
            try:
                self._host.runtime.remove(self._host.ownership, self._host.policy.container_stop_timeout_seconds)
                self._host.cleanup_complete = True
            except Exception:
                self.shutdown_failure("cleanup_incomplete")
            if control is not None:
                try:
                    control.request("stop", cancel_active=True)
                except Exception:
                    self.shutdown_failure("terminal_stop_failed")
            try:
                self._host.event("stopped", cleanup_complete=self._host.cleanup_complete)
            except Exception:
                self.shutdown_failure("shutdown_diagnostics_failed")
        finally:
            self._host.registry.release()
