"""In-place policy verification, rendering, replacement, and rollback for managed routing."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path

import yaml

from reef.core.errors import InternalError
from reef.routing.managed.policy import (
    CommittedPolicy,
    PendingPolicy,
    PolicyState,
    PolicyStateStore,
    RouterManagementClient,
    RouterPolicyError,
    document_etag,
)
from reef.routing.managed.reef_lifecycle_client import ReefLifecycleClient, RoutingControlError
from reef.routing.managed.registry import DeploymentOwnership
from reef.routing.managed.settings import RoutedServiceSettings, RoutingDeploymentSettings
from reef.routing.manifest import RoutingSnapshot, check_policy_change

#: The router's activation states (``pkg/apiserver/config_activation.go`` at the pinned commit).
ACTIVATION_ACTIVE = "active"
ACTIVATION_FAILED = "failed"


class RoutingDeploymentError(InternalError):
    """A managed routing operation cannot complete safely. An unhandled error stops the stack."""


class RoutingReadinessTimeoutError(RoutingDeploymentError):
    """The router or the REEF child did not become ready before the readiness deadline.

    Unlike other deployment errors, bounded recovery may follow it with another restart, as it does a failed
    container command whose outcome is known. It does not show that the configuration is valid.
    """


class DeploymentPolicyHost(ABC):
    """Host attributes and hooks that ``DeploymentPolicy`` reads and updates.

    The controller supplies the routing and service settings, working directory, policy store
    and management client for one deployment. The client is absent before preparation.
    ``snapshot_version`` starts empty and tracks the selected snapshot. ``policy_count`` counts
    staging attempts from zero, including failures before directory creation. ``ready_deadline``
    is a monotonic deadline in seconds, initially zero. Stop and reload requests are flags. The controller that closes admission
    also checks readiness before reopening it at the returned revision.
    """

    policy: RoutingDeploymentSettings
    service: RoutedServiceSettings
    directory: Path
    snapshot_version: str
    stop_requested: bool
    ready_deadline: float
    reload_requested: bool
    policy_store: PolicyStateStore
    management: RouterManagementClient | None
    policy_count: int

    @abstractmethod
    def close_for_policy(self) -> int | None:
        """Return the policy close revision when admitted routes are bound, or None to abort."""

    @abstractmethod
    def event(self, state: str, **details: str | int | float | bool) -> None:
        """Record a lifecycle or policy event."""

    @abstractmethod
    def render(self, source: Path, output: Path, ownership: DeploymentOwnership) -> RoutingSnapshot:
        """Render ``source`` into ``output`` for ``ownership``."""

    @abstractmethod
    def open_timeout_seconds(self, snapshot: RoutingSnapshot) -> float:
        """Return the maximum duration for opening ``snapshot``."""

    @abstractmethod
    def require_clients(self) -> tuple[DeploymentOwnership, ReefLifecycleClient]:
        """Return the prepared deployment ownership and lifecycle client."""

    @abstractmethod
    def committed_policy(self) -> CommittedPolicy:
        """Return the committed routing policy pair."""

    @abstractmethod
    def wait_ready(
        self, *, initial: bool = True, policy_close_revision: int | None = None, abort_policy: bool = False
    ) -> None:
        """Verify the committed pair and wait until the deployment is ready."""


class DeploymentPolicy:
    """Policy verification, staged rendering, atomic replacement, and rollback.

    The controller supplies one host for the lifetime of the deployment. It closes
    admission and reports the revision that the update must use to reopen routing.
    If the router rejects or fails to activate a candidate before the deadline, the handler
    attempts to restore the committed policy. A publication or persistence error raises
    ``RoutingDeploymentError`` and leaves admission closed. A stop interrupts the update
    and leaves any pending journal entry for the next startup. ``pending_activation`` is None
    except while the outcome of a child activation request is unknown. It names the candidate
    until the child confirms activation or its close response identifies the active snapshot.
    """

    def __init__(self, host: DeploymentPolicyHost) -> None:
        self._host = host
        self.pending_activation: str | None = None

    def check_router_policy(self, deadline: float | None = None) -> str:
        """Confirm the router runs the committed policy, and return its verified runtime hash.

        The source ETag alone is not enough: the runtime hash, the router's
        ``active`` status and its readiness must match too. A generation's first
        check records its own committed pair, which ends crash recovery. A pending
        update whose candidate is not running is resolved as not applied. Each
        management call ends before ``deadline``, the caller's phase end, if given.

        Raises:
            RoutingControlError: Retryable while activation or readiness is in
                progress; not retryable when the router runs another document.
        """
        management = self._host.management
        if management is None:
            raise RoutingDeploymentError("router management is unavailable")
        ownership, _ = self._host.require_clients()
        try:
            router_etag = management.config_etag(deadline=deadline)
            runtime = management.runtime_hashes(deadline=deadline)
            ready = management.ready(deadline=deadline)
        except RouterPolicyError as exc:
            raise RoutingControlError("router management API is not ready") from exc
        active = runtime.active_runtime_hash
        if (
            runtime.activation_status != ACTIVATION_ACTIVE
            or active is None
            or active != runtime.generated_runtime_hash
            or not ready
        ):
            raise RoutingControlError("router runtime is not active and ready")
        state = self._host.policy_store.load()
        committed = state.committed
        if committed is None or committed.generation != ownership.generation:
            manifest, document = self._host.directory / "manifest.yaml", self._host.directory / "router.yaml"
            if router_etag != document_etag(document.read_bytes()):
                raise RoutingControlError("router does not run this generation's configuration", retryable=False)
            source = self._host.policy_store.keep_source(manifest, self._host.snapshot_version)
            self._host.policy_store.write(
                PolicyState(
                    CommittedPolicy(
                        ownership.generation,
                        self._host.snapshot_version,
                        str(source),
                        str(manifest),
                        str(document),
                        router_etag,
                        active,
                    )
                )
            )
            if state.pending is not None:
                self._host.event("pending_policy_recovered", snapshot_version=self._host.snapshot_version)
            return active
        if router_etag != committed.router_etag or active != committed.runtime_hash:
            raise RoutingControlError("router does not run the committed policy", retryable=False)
        if state.pending is not None:
            self._host.policy_store.write(PolicyState(committed))
            self._host.event("policy_rolled_back")
        return active

    def render_policy(self) -> tuple[Path, RoutingSnapshot]:
        """Render the configured source manifest beside this generation without changing anything running."""
        ownership, _ = self._host.require_clients()
        if self._host.service.routing_manifest is None:
            raise ValueError("managed routing has no source manifest")
        current_manifest = Path(self._host.committed_policy().manifest)
        self._host.policy_count += 1
        directory = self._host.directory / "policies" / f"{self._host.policy_count:04d}"
        directory.parent.mkdir(mode=0o700, exist_ok=True)
        candidate = self._host.render(Path(self._host.service.routing_manifest), directory, ownership)
        check_policy_change(RoutingSnapshot.load(current_manifest), candidate)
        deployment = yaml.safe_load((directory / "manifest.yaml").read_text())["deployment"]
        if deployment != yaml.safe_load(current_manifest.read_text())["deployment"]:
            raise ValueError("the router image or deployment settings changed; restart the deployment")
        return directory, candidate

    def update_policy(self) -> None:
        """Consume a reload request and apply the manifest's targets, rules and defaults in place.

        Before closing admission, reject an invalid candidate or a failed provider check and keep
        serving the old policy. After closing, attempt rollback if activation fails. On success,
        persist the active candidate before publishing it to the child and reopening admission.
        Publication or persistence errors raise ``RoutingDeploymentError`` and leave admission closed.
        The journal may already name the candidate as committed. A stop can interrupt the update
        before reopening, leaving recovery to the next startup.
        """
        self._host.reload_requested = False
        _, control = self._host.require_clients()
        management = self._host.management
        if management is None:
            self._host.event("policy_rejected", reason="router management is unavailable")
            return
        try:
            directory, candidate = self.render_policy()
            document = (directory / "router.yaml").read_text(encoding="utf-8")
            current_etag, candidate_etag = management.plan(document)
        except (ValueError, OSError, KeyError, RouterPolicyError) as exc:
            # Nothing has closed or changed: the serving snapshot stays in place.
            self._host.event("policy_rejected", reason=str(exc)[:300])
            return
        committed = self._host.committed_policy()
        if candidate.version == self._host.snapshot_version:
            self._host.event("policy_unchanged")
            return
        if current_etag != committed.router_etag:
            raise RoutingDeploymentError("another writer changed the router configuration; update refused")
        manifest, router_document = directory / "manifest.yaml", directory / "router.yaml"
        # The check gets the time an open of the candidate could take, within the readiness deadline.
        check_seconds = min(self._host.policy.ready_timeout_seconds, self._host.open_timeout_seconds(candidate))
        try:
            control.check_candidate(
                str(manifest),
                candidate.version,
                self._host.snapshot_version,
                deadline=time.monotonic() + check_seconds,
            )
        except RoutingControlError as exc:
            self._host.event("policy_rejected", reason=str(exc)[:300])
            return
        if self._host.stop_requested:
            # Stop came during the check: nothing has closed or changed, and shutdown drains as usual.
            return
        self._host.event("policy_updating", snapshot_version=candidate.version)
        policy_close_revision = self._host.close_for_policy()
        if policy_close_revision is None or self._host.stop_requested:
            return
        pending = PendingPolicy(
            phase="replacing",
            from_etag=current_etag,
            to_etag=candidate_etag,
            snapshot_version=candidate.version,
            manifest=str(manifest),
            router_document=str(router_document),
        )
        try:
            # Journal before the router mutation, so a crash at any point finds the committed pair.
            self._host.policy_store.write(PolicyState(committed, pending))
            outcome = self.replace_router_document(
                management, document, current_etag, candidate_etag, current_runtime_hash=committed.runtime_hash
            )
            if self._host.stop_requested:
                # Stop came during the last call. The pending journal stays, so the next start inspects the update.
                raise InterruptedError("routing stop arrived during the policy update")
            if outcome == "active":
                runtime_hash = management.runtime_hashes().active_runtime_hash
                if runtime_hash is None:
                    raise RoutingDeploymentError("router runtime hash is unavailable after activation")
                activated = CommittedPolicy(
                    committed.generation,
                    candidate.version,
                    str(self._host.policy_store.keep_source(manifest, candidate.version)),
                    str(manifest),
                    str(router_document),
                    candidate_etag,
                    runtime_hash,
                )
                # The router runs the candidate: it is the committed pair before the child publishes it.
                self._host.policy_store.write(PolicyState(activated, replace(pending, phase="publishing")))
                if self._host.stop_requested:
                    raise InterruptedError("routing stop arrived before policy publication")
                self.pending_activation = candidate.version
                control.request(
                    "activate",
                    publication={
                        "manifest_path": str(manifest),
                        "snapshot_version": candidate.version,
                        "router_config_hash": runtime_hash,
                        "expected_snapshot_version": self._host.snapshot_version,
                    },
                    policy_close_revision=policy_close_revision,
                )
                # Shutdown must drain the active child even if clearing the pending journal entry fails.
                self._host.snapshot_version = candidate.version
                self.pending_activation = None
                self._host.policy_store.write(PolicyState(activated))
                # Opening checks each enabled target, so the committed catalog sets how long an open may take.
                # A rollback keeps the committed policy, and with it this allowance.
                control.open_timeout_seconds = self._host.open_timeout_seconds(candidate)
                self._host.event("policy_committed", snapshot_version=candidate.version)
            else:
                # The restored policy may run under a new runtime hash; wait_ready publishes it before opening.
                self.restore_committed(management, committed, outcome, candidate_etag)
        except InterruptedError:
            # Stop intent wins; InterruptedError is also an OSError.
            raise
        except (OSError, RoutingControlError) as exc:
            raise RoutingDeploymentError("routing policy publication or persistence failed; staying closed") from exc
        if self._host.stop_requested:
            return
        self._host.ready_deadline = time.monotonic() + self._host.policy.ready_timeout_seconds
        self._host.wait_ready(initial=False, policy_close_revision=policy_close_revision)

    def replace_router_document(
        self,
        management: RouterManagementClient,
        document: str,
        current_etag: str,
        candidate_etag: str,
        *,
        current_runtime_hash: str | None = None,
    ) -> str:
        """PUT the candidate once, then inspect: ``active``, ``rejected`` (unchanged), ``failed`` or ``timeout``.

        The PUT and every inspection share one deadline, ``policy.ready_timeout_seconds`` from the PUT.
        A 4xx reply with the ETag still at ``current_etag`` returns ``"rejected"`` immediately. A 5xx reply
        with the ETag still at ``current_etag`` also returns ``"rejected"`` immediately once the router
        reports an active, consistent runtime that does not match a returned candidate hash and matches
        ``current_runtime_hash`` when provided. A lost reply (no HTTP status) or an ETag at
        ``candidate_etag`` keeps inspecting until the outcome is settled or the deadline passes.
        """
        if self._host.stop_requested:
            raise InterruptedError("routing stop arrived before the policy update")
        deadline = time.monotonic() + self._host.policy.ready_timeout_seconds
        status: int | None
        try:
            status, body = management.replace(document, current_etag, deadline=deadline)
        except RouterPolicyError:
            # The reply was lost or late; the router may or may not have applied it. Inspect, never replay.
            status, body = None, {}
        if status == 412:
            raise RoutingDeploymentError("another writer changed the router configuration during the update")
        expected = body.get("generated_runtime_hash")
        expected_hash = expected if isinstance(expected, str) and expected else None
        while time.monotonic() < deadline:
            if self._host.stop_requested:
                raise InterruptedError("routing stop arrived during the policy update")
            try:
                etag = management.config_etag(deadline=deadline)
                runtime = management.runtime_hashes(deadline=deadline)
            except RouterPolicyError:
                time.sleep(0.1)
                continue
            if etag not in {current_etag, candidate_etag}:
                raise RoutingDeploymentError("an unknown writer changed the router configuration")
            if etag == current_etag and status is not None and status >= 400:
                if status < 500:
                    return "rejected"
                runtime_unchanged = (
                    (expected_hash is None or runtime.generated_runtime_hash != expected_hash)
                    and runtime.activation_status == ACTIVATION_ACTIVE
                    and runtime.active_runtime_hash is not None
                    and runtime.active_runtime_hash == runtime.generated_runtime_hash
                    and (current_runtime_hash is None or runtime.active_runtime_hash == current_runtime_hash)
                )
                if runtime_unchanged:
                    return "rejected"
            if etag == candidate_etag:
                generated, active = runtime.generated_runtime_hash, runtime.active_runtime_hash
                activation_status = runtime.activation_status
                if expected_hash is not None and generated != expected_hash:
                    return "failed"
                if activation_status == ACTIVATION_ACTIVE and active is not None and active == generated:
                    try:
                        ready = management.ready(deadline=deadline)
                    except RouterPolicyError:
                        # A lost readiness reply is read again on the next pass, after the writer check; the PUT
                        # is never sent again.
                        ready = False
                    if ready:
                        return "active"
                # "pending" and "unknown" keep waiting until the deadline.
                if status == 503 or activation_status == ACTIVATION_FAILED:
                    return "failed"
            time.sleep(0.1)
        return "timeout"

    def restore_committed(
        self, management: RouterManagementClient, committed: CommittedPolicy, outcome: str, candidate_etag: str
    ) -> None:
        """Return the router to the committed document, which only this owner's candidate may replace.

        The router re-encodes every document it stores, so the restored bytes,
        their ETag and the runtime hash can differ from the startup document's.
        The rollback is planned natively: the plan must start from our
        candidate, and its ETag identifies the only acceptable result. Once that
        exact document is active and ready, its identities are recorded for the
        same committed Reef snapshot. The pending journal stays until
        ``check_router_policy`` confirms it, immediately before reopening.

        Raises:
            RoutingDeploymentError: Another writer changed the document, or the
                rollback could not be confirmed; the journal is kept for recovery.
        """
        self._host.event("policy_restoring", reason=outcome)
        if outcome == "rejected":
            return
        etag = management.config_etag()
        if etag == committed.router_etag:
            # The candidate was never stored; the committed document is unchanged.
            return
        if etag != candidate_etag:
            raise RoutingDeploymentError("an unknown writer changed the router configuration")
        document = Path(committed.router_document).read_text(encoding="utf-8")
        try:
            planned_from, restore_etag = management.plan(document)
        except RouterPolicyError as exc:
            raise RoutingDeploymentError("routing policy rollback could not be planned; staying closed") from exc
        if planned_from != candidate_etag:
            raise RoutingDeploymentError("an unknown writer changed the router configuration")
        pending = self._host.policy_store.load().pending or PendingPolicy()
        # Journal the rollback target first: a lost reply or a crash is inspected against it.
        self._host.policy_store.write(
            PolicyState(committed, replace(pending, phase="restoring", restore_etag=restore_etag))
        )
        if self.replace_router_document(management, document, candidate_etag, restore_etag) != "active":
            raise RoutingDeploymentError("routing policy rollback could not be confirmed; staying closed")
        runtime_hash = management.runtime_hashes().active_runtime_hash
        if runtime_hash is None:
            raise RoutingDeploymentError("router runtime hash is unavailable after rollback")
        restored = replace(committed, router_etag=restore_etag, runtime_hash=runtime_hash)
        self._host.policy_store.write(PolicyState(restored, replace(pending, phase="restored")))
