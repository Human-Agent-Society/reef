"""Drain, recovery, and shutdown lifecycle for ``RoutingDeploymentController``."""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path

from reef.routing.managed.containers import ContainerCommandError, ContainerEventStream, ContainerRuntime
from reef.routing.managed.deployment_controller_policy import RoutingDeploymentError, RoutingReadinessTimeoutError
from reef.routing.managed.policy import PolicyStateStore
from reef.routing.managed.reef_lifecycle_client import (
    LifecycleStatus,
    ReefLifecycleClient,
    RoutingControlError,
    RoutingControlTimeoutError,
)
from reef.routing.managed.registry import DeploymentOwnership, DeploymentRegistry
from reef.routing.managed.settings import RoutedServiceSettings, RoutingDeploymentSettings


class _RoutingDeploymentShutdownBase:
    """Host attributes and lifecycle hooks required by ``RoutingDeploymentShutdownMixin``."""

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

    def check_status(self, status: LifecycleStatus) -> None:
        raise NotImplementedError

    def event(self, state: str, **details: str | int | float | bool) -> None:
        raise NotImplementedError

    def join_start(self) -> None:
        raise NotImplementedError

    def require_clients(self) -> tuple[DeploymentOwnership, ReefLifecycleClient]:
        raise NotImplementedError

    def wait_ready(
        self, *, initial: bool = True, policy_close_revision: int | None = None, abort_policy: bool = False
    ) -> None:
        raise NotImplementedError


class RoutingDeploymentShutdownMixin(_RoutingDeploymentShutdownBase):
    """Drain, bounded recovery, policy close, and shutdown operations."""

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
        _, control = self.require_clients()
        control.request("close")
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

        On a selection timeout no SR mutation has begun. Verify the unchanged pair and reopen it, then
        return None. A stop also returns None and leaves admission closed for shutdown.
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
