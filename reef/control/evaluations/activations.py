"""Artifact activation tracking, retry scheduling, and pending-activation recovery for evaluations."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import NamedTuple

from sqlalchemy.exc import SQLAlchemyError

from reef.control.evaluations.reruns import PENDING_RERUNS
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.serving import ScenarioServing
from reef.core.errors import CommitPendingError, InternalError, ScenarioDeletedError, ScenarioNotFoundError
from reef.core.evaluation.requests import ArtifactEvaluationRequest, harness_item
from reef.protocol.base import ReefError
from reef.storage.scenario.evaluations import EvaluationSource, EvaluationStore, StoredEvaluation
from reef.storage.scenario.store import ScenarioStorage

logger = logging.getLogger(__name__)

#: How often Reef tries to activate an artifact that passed its evaluation while training results wait to commit,
#: and the seconds it waits after the first attempt, growing with each.
ACTIVATION_ATTEMPTS = 5
ACTIVATION_RETRY_SECONDS = 1.0
#: Once the fast attempts end, check only the affected scenarios for durable markers at this interval.
ACTIVATION_RECONCILE_SECONDS = 30.0


class StorageEvaluationSource(EvaluationSource):
    """Read-only evaluation-store source backed directly by ``ScenarioStorage`` without loading scenarios.

    Values: ``storage`` is the deployment's ``ScenarioStorage``.
    Purpose: startup checks in ``EvaluationResults.fail_stopped`` and ``EvaluationActivations.reconcile_pending_activations``
    inspect active evaluations and pending markers without loading idle scenarios into ``ScenarioRegistry``.
    """

    def __init__(self, storage: ScenarioStorage) -> None:
        self.storage = storage

    @contextmanager
    def evaluation_store(self, scenario: str) -> Iterator[EvaluationStore]:
        with closing(self.storage.open(scenario)) as session:
            yield session.evaluations

    def scenario_owner(self, scenario: str) -> str:
        return self.storage.read_settings(scenario).owner or scenario


class ActivationRetry(NamedTuple):
    """One scheduled activation and the exact evaluation finishes that authorized it.

    The request, attempts made, retry time, completion order and optional commit number have
    the meanings in EvaluationActivations. Markers can be empty for a request without a durable
    evaluation. A reader's popped retry keeps its snapshot when a sibling changes the live markers.
    """

    request: ArtifactEvaluationRequest
    tries: int
    due_at: float
    order: int
    commit_number: int | None
    markers: tuple[tuple[str, float | None], ...]


class EvaluationActivations:
    """Tracks pending and retried artifact activations for one ``EvaluationResults`` instance.

    Values:
    - The ScenarioAccess in access locks and lists scenarios. The ScenarioServing in serving activates
      the selected artifact. EvaluationResults supplies both from one dispatcher. Construction requires
      ``access.registry is serving.registry`` so the lock covers the scenario that serving changes.
    - ``due_settles_lock``: ``threading.Lock`` shared with ``EvaluationResults``; guards the mutable fields below.
    - ``reconcile_at``: monotonic deadline per scenario whose activation markers need another read.
    - ``due_activations``: dict (may be empty) mapping ``(scenario, component, artifact_id)`` to
      an ``ActivationRetry`` where ``request.component == component``,
      ``request.artifact_id == artifact_id``, ``tries`` is an ``int`` with ``1 <= tries < ACTIVATION_ATTEMPTS``
      (attempts already made), ``due_at`` is a ``float`` Unix timestamp (seconds) for the next retry, ``order`` is an
      ``int`` with ``1 <= order <= activation_count`` when assigned by ``activate`` (or a caller-supplied positive
      ``int``), and ``commit_number`` is an ``int`` creation commit number or ``None`` when unavailable.
    - ``pending_activation_evaluations``: dict (may be empty) mapping ``(scenario, component, artifact_id)`` to a
      non-empty list of unique ``(evaluation_id, finished_at)`` pairs (``str``, ``float | None``) in insertion order
      with durable pending-activation markers. Keys with no remaining pairs are removed.
    - ``activation_count``: non-negative ``int`` (``>= 0``), monotonically non-decreasing; incremented by ``1`` each
      time ``activate`` assigns an order (when called with ``order=0``).
    - ``activated_orders``: dict (may be empty) mapping ``(scenario, component)`` to the highest ``order``
      (``int >= 0``) of a completed activation for that scenario and component. Used as the fallback supersession
      check when ``commit_number`` is ``None``. Bounded above by ``activation_count`` when all orders are assigned
      by ``activate``.
    - ``activation_commit_numbers``: dict (may be empty) mapping ``(scenario, component, artifact_id)`` to the
      artifact's creation commit number (``int``) for the next ``activate`` call with that key. Passing ``None`` to
      ``remember_activation_commit`` removes the key instead of storing ``None``.

    Purpose:
    ``EvaluationResults`` records activation commit numbers, durable pending markers, and activation requests;
    ``EvaluationResults.read_results`` pops due retries and runs ``activate_due``; startup recovery calls
    ``reconcile_pending_activations``. On construction, all dicts are empty and ``activation_count`` is ``0``.

    Locking:
    ``pop_due`` requires the caller to hold ``due_settles_lock``. All other public methods acquire
    ``due_settles_lock`` internally around reads and updates of the guarded fields and release it before
    locking a scenario or ``clear_pending_activation``. ``activate_due`` requires
    the component and artifact of ``activation_key`` to match ``retry.request``.
    """

    def __init__(self, access: ScenarioAccess, serving: ScenarioServing, lock: threading.Lock) -> None:
        if access.registry is not serving.registry:
            raise ValueError("activation and serving must use the same scenario registry")
        self.access = access
        self.serving = serving
        self.due_settles_lock = lock
        #: The activations that found a training result waiting for its commit (``activate``): the request, the
        #: tries made, the time of the next try, the request order, and the artifact's commit number (or ``None``).
        #: By scenario, component and evaluated artifact ID; ``EvaluationResults.read_results`` runs them.
        self.due_activations: dict[tuple[str, str, str], ActivationRetry] = {}
        #: Evaluation IDs and finish times with durable pending-activation markers, keyed like ``due_activations``
        #: so ``activate`` keeps its existing signature. ``due_settles_lock`` guards this dict.
        self.pending_activation_evaluations: dict[tuple[str, str, str], list[tuple[str, float | None]]] = {}
        #: The count of activation requests made, and the order of the last activation of each scenario and component
        #: (used as the fallback check when an activation has no commit number).
        #: ``due_settles_lock`` guards these values.
        self.activation_count = 0
        self.activated_orders: dict[tuple[str, str], int] = {}
        #: Commit numbers for activations keyed like ``pending_activation_evaluations`` so ``activate`` keeps its
        #: existing signature. ``due_settles_lock`` guards this dict.
        self.activation_commit_numbers: dict[tuple[str, str, str], int] = {}
        self.reconcile_at: dict[str, float] = {}

    def reconcile_later(self, scenario: str) -> None:
        """Retry this scenario's pending markers without delaying an earlier retry or scanning idle scenarios."""
        with self.due_settles_lock:
            self.reconcile_at.setdefault(scenario, time.monotonic() + ACTIVATION_RECONCILE_SECONDS)

    def reconcile_due(self, stopped: threading.Event) -> None:
        """Take the due scenarios before any I/O. A failure can schedule the next check immediately."""
        if stopped.is_set():
            return
        now = time.monotonic()
        with self.due_settles_lock:
            due = tuple(scenario for scenario, deadline in self.reconcile_at.items() if deadline <= now)
            for scenario in due:
                self.reconcile_at.pop(scenario)
        if due:
            self.reconcile_pending_activations(scenarios=due, stopped=stopped)

    def pop_due(self, now: float) -> dict[tuple[str, str, str], ActivationRetry]:
        """Take the retries with ``retry.due_at <= now`` and their current marker snapshots.

        The caller holds ``due_settles_lock``. Later retries remain in the queue.
        """
        activations = {
            activation_key: retry for activation_key, retry in self.due_activations.items() if retry.due_at <= now
        }
        for activation_key in activations:
            self.due_activations.pop(activation_key)
        return activations

    def remember_activation_commit(
        self,
        scenario: str,
        request: ArtifactEvaluationRequest,
        commit_number: int | None,
    ) -> None:
        """Record the artifact's creation commit number for ``activate`` without changing its signature."""
        artifact_id, component = request.evaluated_artifact()
        activation_key = (scenario, component, artifact_id)
        with self.due_settles_lock:
            if commit_number is None:
                self.activation_commit_numbers.pop(activation_key, None)
            else:
                self.activation_commit_numbers[activation_key] = commit_number

    def current_active_commit(self, scenario: str, component: str | None) -> int | None:
        """Return the active artifact's creation commit number for ``component``, or ``None`` if unavailable."""
        try:
            with self.access.locked(scenario) as current:
                return current.artifact_catalog.active_commit_number(component)
        except (ReefError, ValueError, SQLAlchemyError, OSError, RuntimeError) as exc:
            logger.warning("could not read active commit for %s/%s: %s", scenario, component, exc)
            return None

    def remember_pending_activation(
        self,
        scenario: str,
        request: ArtifactEvaluationRequest,
        evaluation_id: str,
        finished_at: float | None,
    ) -> None:
        """Track a durable pending-activation marker so ``activate`` can clear it without extra arguments."""
        artifact_id, component = request.evaluated_artifact()
        activation_key = (scenario, component, artifact_id)
        entry = (evaluation_id, finished_at)
        with self.due_settles_lock:
            entries = self.pending_activation_evaluations.setdefault(activation_key, [])
            if entry not in entries:
                entries.append(entry)
                # A sibling can join a queued retry, but cannot change one already in the reader's batch.
                retry = self.due_activations.get(activation_key)
                if retry is not None:
                    self.due_activations[activation_key] = retry._replace(markers=tuple(entries))

    def finish_marker(
        self, scenario: str, request: ArtifactEvaluationRequest, evaluation_id: str
    ) -> tuple[str, float | None] | None:
        """Capture this end's marker before releasing the settlement lock, even on a repeated finish."""
        artifact_id, component = request.evaluated_artifact()
        with self.due_settles_lock:
            entries = self.pending_activation_evaluations.get((scenario, component, artifact_id), [])
            return next((entry for entry in reversed(entries) if entry[0] == evaluation_id), None)

    def ready_markers(self, current: Scenario) -> tuple[StoredEvaluation, ...]:
        """Under the scenario lock, defer markers whose scores an accepted rerun can still replace.

        A failed reopen leaves the old marker intact. Keep it for recovery, including when another
        evaluation of the same artifact is eligible to activate or clear superseded markers.
        """
        pending = current.store.evaluations.pending_activations()
        if not pending:
            return ()
        reruns = set(current.store.states.open(PENDING_RERUNS).state_document_keys())
        ready = tuple(stored for stored in pending if stored.evaluation_id not in reruns)
        if len(ready) != len(pending):
            self.reconcile_later(current.name)
        return ready

    def clear_pending_activation(
        self, scenario: str, evaluation_id: str | None, finished_at: float | None = None
    ) -> None:
        """Clear a durable pending activation marker outside ``due_settles_lock``."""
        if evaluation_id is None:
            return
        try:
            with self.access.locked(scenario) as current:
                if current.store.states.open(PENDING_RERUNS).state_document(evaluation_id) is not None:
                    self.reconcile_later(scenario)
                    return
                current.store.evaluations.clear_activation_pending(evaluation_id, finished_at)
        except InternalError:
            raise
        except (ReefError, ScenarioNotFoundError, ValueError) as exc:
            logger.warning(
                "could not clear pending activation of evaluation %s in %s: %s", evaluation_id, scenario, exc
            )

    def validate_markers(
        self, current: Scenario, activation_key: tuple[str, str, str]
    ) -> list[tuple[str, float | None]]:
        """Under the scenario lock, keep only tracked markers still eligible for this artifact."""
        pending = {(stored.evaluation_id, stored.finished_at) for stored in self.ready_markers(current)}
        with self.due_settles_lock:
            entries = self.pending_activation_evaluations.get(activation_key, [])
            kept = [entry for entry in entries if entry in pending]
            if kept:
                self.pending_activation_evaluations[activation_key] = kept
            else:
                self.pending_activation_evaluations.pop(activation_key, None)
                self.activation_commit_numbers.pop(activation_key, None)
                self.due_activations.pop(activation_key, None)
        return kept

    def activate_finished(
        self, scenario: str, request: ArtifactEvaluationRequest, marker: tuple[str, float | None]
    ) -> None:
        """Validate the exact end again after settlement, holding the lock through the serving change.

        Even without an artifact commit number, a retry can have reopened the evaluation or journaled
        its intent. Another eligible evaluation of this artifact can still activate on its own behalf.
        """
        artifact_id, component = request.evaluated_artifact()
        try:
            with self.access.locked(scenario) as current:
                if marker in self.validate_markers(current, (scenario, component, artifact_id)):
                    self.activate(scenario, request)
        except (ReefError, SQLAlchemyError, OSError, RuntimeError, ValueError):
            # A failed marker read leaves a finished evaluation that rollout settlement will skip.
            self.reconcile_later(scenario)
            raise

    def activate_due(
        self,
        activation_key: tuple[str, str, str],
        retry: ActivationRetry,
    ) -> None:
        """Run a queued activation retry after checking that its durable evaluation marker is still pending."""
        scenario = activation_key[0]
        component_key = (scenario, activation_key[1])
        commit_number = retry.commit_number
        if not retry.markers:
            with self.due_settles_lock:
                # Only requests originally scheduled without a marker use completion order alone.
                if retry.order < self.activated_orders.get(component_key, 0):
                    return
            if commit_number is not None:
                self.remember_activation_commit(scenario, retry.request, commit_number)
            self.activate(scenario, retry.request, tries=retry.tries, order=retry.order)
            return
        validated = False
        try:
            with self.access.locked(scenario) as current:
                kept = self.validate_markers(current, activation_key)
                if not any(entry in kept for entry in retry.markers):
                    if kept:
                        # A later finish needs its own attempt if it joined while this retry was in flight.
                        self.reconcile_later(scenario)
                    return
                if commit_number is not None:
                    self.remember_activation_commit(scenario, retry.request, commit_number)
                validated = True
                self.activate(scenario, retry.request, tries=retry.tries, order=retry.order)
        except ScenarioNotFoundError:
            with self.due_settles_lock:
                self.pending_activation_evaluations.pop(activation_key, None)
        except InternalError:
            self.reconcile_later(scenario)
            raise
        except Exception:
            if not validated:
                # Requeue on a temporary marker-read failure so activation resumes without a Control restart.
                logger.exception("could not validate pending activation %s of %s", activation_key[2], scenario)
                with self.due_settles_lock:
                    # A known-commit retry may legitimately have an older completion order than an older commit that
                    # activated later; requeue it so the next attempt checks the live active commit.
                    not_superseded = commit_number is not None or retry.order >= self.activated_orders.get(
                        component_key, 0
                    )
                    if activation_key not in self.due_activations and not_superseded:
                        self.due_activations[activation_key] = retry._replace(
                            due_at=time.time() + ACTIVATION_RETRY_SECONDS
                        )
                return
            raise

    def activate(
        self,
        scenario: str,
        request: ArtifactEvaluationRequest,
        *,
        tries: int = 0,
        order: int = 0,
    ) -> None:
        """Activate the evaluated artifact. While a training result waits for its commit, the activation is refused:
        ``read_results`` then tries again after ``ACTIVATION_RETRY_SECONDS`` times the tries made, up to
        ``ACTIVATION_ATTEMPTS`` tries in all. The caller does not wait for those tries, so the thread that ends
        evaluations goes on with the other evaluations meanwhile. ``tries`` is the number of tries made before,
        and ``order`` the completion order fallback when no commit number was recorded via
        ``remember_activation_commit``. A request superseded by a newer commit (or a later fallback request) of
        the same component does not activate.

        Durable pending-activation markers tracked in ``pending_activation_evaluations`` are cleared on success,
        supersession, or permanent failure. They stay stored when ``ACTIVATION_ATTEMPTS`` is exhausted so
        reconciliation retries them."""
        artifact_id, component = request.evaluated_artifact()
        component_key = (scenario, component)
        activation_key = (scenario, component, artifact_id)
        # Give the request its order. Without a commit number, a later completed activation supersedes it.
        superseded_by_order = False
        superseded_entries: list[tuple[str, float | None]] = []
        with self.due_settles_lock:
            commit_number = self.activation_commit_numbers.get(activation_key)
            if not order:
                self.activation_count += 1
                order = self.activation_count
            if commit_number is None and order < self.activated_orders.get(component_key, 0):
                self.due_activations.pop(activation_key, None)
                superseded_entries = self.pending_activation_evaluations.pop(activation_key, [])
                superseded_by_order = True
        if superseded_by_order:
            for evaluation_id, finished_at in superseded_entries:
                self.clear_pending_activation(scenario, evaluation_id, finished_at)
            return

        # Activate, then clear the markers that the activation ends.
        try:
            if commit_number is None:
                self.serving.activate(scenario, artifact_id, component)
            else:
                ended_markers = self.activate_unless_older(scenario, request, order, commit_number)
        except CommitPendingError:
            self.retry_later(scenario, request, tries + 1, order, commit_number)
        except (InternalError, SQLAlchemyError, OSError, RuntimeError):
            self.reconcile_later(scenario)
            raise
        except (ReefError, ValueError) as exc:
            if isinstance(exc, ReefError) and exc.retryable:
                self.reconcile_later(scenario)
                return
            logger.warning("could not activate artifact %s of %s: %s", artifact_id, scenario, exc)
            with self.due_settles_lock:
                failed_entries = self.pending_activation_evaluations.pop(activation_key, [])
                self.activation_commit_numbers.pop(activation_key, None)
            for evaluation_id, finished_at in failed_entries:
                self.clear_pending_activation(scenario, evaluation_id, finished_at)
        else:
            if commit_number is None:
                ended_markers = self.record_activation(scenario, request, order, None)
            for evaluation_id, finished_at in ended_markers:
                self.clear_pending_activation(scenario, evaluation_id, finished_at)

    def activate_unless_older(
        self, scenario: str, request: ArtifactEvaluationRequest, order: int, commit_number: int
    ) -> list[tuple[str, float | None]]:
        """Activate the artifact of ``request``, made by the commit ``commit_number``, unless the scenario's active
        artifact of the component comes from a later commit. ``order`` is the request's completion order.

        Return the ``(evaluation_id, finished_at)`` markers that the caller must clear outside the scenario's lock.
        When a later commit is active, the request is dropped from the tracked fields, and the result is all of its
        markers. Else ``record_activation`` gives the result. ``dispatcher`` errors propagate, such as
        ``CommitPendingError`` while a training result waits for its commit.
        """
        artifact_id, component = request.evaluated_artifact()
        activation_key = (scenario, component, artifact_id)
        # Hold the scenario lock across check, activate, and supersession cleanup so a concurrent restore cannot let
        # delayed cleanup drop a newly eligible intermediate commit.
        with self.access.locked(scenario) as current:
            active_commit = current.artifact_catalog.active_commit_number(component)
            if active_commit is not None and commit_number < active_commit:
                with self.due_settles_lock:
                    self.due_activations.pop(activation_key, None)
                    self.activation_commit_numbers.pop(activation_key, None)
                    return self.pending_activation_evaluations.pop(activation_key, [])
            self.serving.activate(scenario, artifact_id, component)
            return self.record_activation(scenario, request, order, commit_number)

    def record_activation(
        self, scenario: str, request: ArtifactEvaluationRequest, order: int, commit_number: int | None
    ) -> list[tuple[str, float | None]]:
        """Record that the artifact of ``request`` is now active, with the completion order ``order`` and its
        commit number ``commit_number`` (None: unknown).

        Raise the fallback order of the component to ``order``, so that an older retry with no commit number cannot
        replace this activation. Drop the waiting retries of the component that this activation supersedes, and the
        request itself, from the tracked fields. A waiting retry is superseded when both commit numbers are known
        and its commit number is at most ``commit_number``. Else it is superseded when its order is at most
        ``order``. Then clear the stored markers of the component that finished at
        or before the latest dropped marker (``clear_older_pending_activations``).

        Return the dropped markers with no finish time, in first-seen order without repeats: that clear does not
        reach them, so the caller clears them.
        """
        artifact_id, component = request.evaluated_artifact()
        component_key = (scenario, component)
        activation_key = (scenario, component, artifact_id)
        dropped: list[tuple[str, float | None]] = []
        with self.due_settles_lock:
            self.activated_orders[component_key] = max(order, self.activated_orders.get(component_key, 0))
            superseded = [
                key
                for key, waiting in self.due_activations.items()
                if key[0] == scenario
                and key[1] == component
                and (
                    waiting.order <= order
                    if commit_number is None or waiting.commit_number is None
                    else waiting.commit_number <= commit_number
                )
            ]
            for key in superseded:
                self.due_activations.pop(key)
                self.activation_commit_numbers.pop(key, None)
                dropped.extend(self.pending_activation_evaluations.pop(key, []))
            self.activation_commit_numbers.pop(activation_key, None)
            dropped.extend(self.pending_activation_evaluations.pop(activation_key, []))
        latest_finished_at = max((finished_at for _, finished_at in dropped if finished_at is not None), default=None)
        if latest_finished_at is not None:
            # Clear older markers before the winning marker (ascending finished_at) so a partial failure never
            # leaves an older superseded artifact pending without the newer winner.
            self.clear_older_pending_activations(scenario, component, latest_finished_at, commit_number=commit_number)
        return [entry for entry in dict.fromkeys(dropped) if entry[1] is None]

    def retry_later(
        self, scenario: str, request: ArtifactEvaluationRequest, tries: int, order: int, commit_number: int | None
    ) -> None:
        """Schedule the next try of an activation that found a training result waiting for its commit, after
        ``tries`` tries in all. ``order`` and ``commit_number`` are those of the request.

        Below ``ACTIVATION_ATTEMPTS`` tries, put the request in ``due_activations``, due after
        ``ACTIVATION_RETRY_SECONDS * tries``, unless a later commit (or, with no commit number, a later order) of the
        component is active. Else drop its tracked markers and commit number and log a warning: the stored markers
        stay, so ``reconcile_pending_activations`` tries again.
        """
        artifact_id, component = request.evaluated_artifact()
        component_key = (scenario, component)
        activation_key = (scenario, component, artifact_id)
        if tries >= ACTIVATION_ATTEMPTS:
            with self.due_settles_lock:
                pending = self.pending_activation_evaluations.pop(activation_key, None)
                self.activation_commit_numbers.pop(activation_key, None)
            if pending:
                self.reconcile_later(scenario)
            logger.warning(
                "artifact %s of %s passed its evaluation but stayed inactive: training kept committing",
                artifact_id,
                scenario,
            )
            return
        due_at = time.time() + ACTIVATION_RETRY_SECONDS * tries
        active_commit = self.current_active_commit(scenario, component) if commit_number is not None else None
        with self.due_settles_lock:
            if commit_number is not None:
                not_superseded = active_commit is None or commit_number >= active_commit
            else:
                not_superseded = order >= self.activated_orders.get(component_key, 0)
            if not_superseded:
                markers = tuple(self.pending_activation_evaluations.get(activation_key, ()))
                self.due_activations[activation_key] = ActivationRetry(
                    request, tries, due_at, order, commit_number, markers
                )

    def clear_older_pending_activations(
        self,
        scenario: str,
        component: str,
        finished_at: float,
        *,
        commit_number: int | None = None,
    ) -> None:
        """Clear durable pending activations of ``component`` superseded by an activation."""
        try:
            with self.access.locked(scenario) as current:
                if commit_number is not None:
                    active_commit = current.artifact_catalog.active_commit_number(component)
                    if active_commit is not None and active_commit != commit_number:
                        return
                evaluations = current.store.evaluations
                for stored in self.ready_markers(current):
                    artifact_id, stored_component = stored.request.evaluated_artifact()
                    if stored_component != component or stored.finished_at is None:
                        continue
                    stored_commit = (
                        current.artifact_catalog.artifact_commit_number(artifact_id, component)
                        if commit_number is not None
                        else None
                    )
                    if commit_number is not None and stored_commit is not None:
                        superseded = stored_commit < commit_number or (
                            stored_commit == commit_number and stored.finished_at <= finished_at
                        )
                    else:
                        superseded = stored.finished_at <= finished_at
                    if superseded:
                        evaluations.clear_activation_pending(stored.evaluation_id, stored.finished_at)
        except InternalError:
            raise
        except (ReefError, ScenarioNotFoundError, ValueError) as exc:
            if isinstance(exc, ReefError) and exc.retryable:
                self.reconcile_later(scenario)
            logger.warning("could not clear superseded pending activations of %s/%s: %s", scenario, component, exc)

    def reconcile_pending_activations(
        self,
        *,
        source: EvaluationSource | None = None,
        scenarios: tuple[str, ...] | None = None,
        stopped: threading.Event | None = None,
    ) -> None:
        """Retry durable pending artifact activations across scenarios, newest commit first.

        Re-checks each pending marker and its ``finished_at`` under the scenario lock before invoking activation so
        a retried evaluation cannot be activated from a stale snapshot. When ``source`` is given, scenarios without
        pending activations are skipped without loading them into ``ScenarioRegistry``. A scheduled check
        supplies ``scenarios`` and makes one attempt per marker without restarting the fast retry sequence.
        """
        startup_source = (
            StorageEvaluationSource(self.access.registry.storage)
            if source is None and isinstance(self.access.registry, ScenarioRegistry)
            else source
        )
        names = self.access.registry.directory.names() if scenarios is None else scenarios
        for scenario in names:
            if stopped is not None and stopped.is_set():
                return
            to_activate: list[tuple[int | None, float | None, str, ArtifactEvaluationRequest]] = []
            try:
                if startup_source is not None:
                    try:
                        # The lock waits for an evaluation end that writes its marker, so the read does not miss it.
                        with self.access.registry.lock_for(scenario):
                            if scenarios is not None and not self.access.registry.directory.has(scenario):
                                continue
                            with startup_source.evaluation_store(scenario) as evaluations:
                                if not evaluations.pending_activations():
                                    continue
                    except ScenarioDeletedError:
                        continue
                with self.access.locked(scenario) as current:
                    evaluations = current.store.evaluations
                    for stored in self.ready_markers(current):
                        artifact_id, component = stored.request.evaluated_artifact()
                        if current.artifact_catalog.isolated_artifact(artifact_id) or (
                            harness_item(stored.request.harness) is not None
                        ):
                            evaluations.clear_activation_pending(stored.evaluation_id, stored.finished_at)
                            continue
                        commit_number = current.artifact_catalog.artifact_commit_number(artifact_id, component)
                        active_commit = current.artifact_catalog.active_commit_number(component)
                        if commit_number is not None and active_commit is not None and commit_number < active_commit:
                            evaluations.clear_activation_pending(stored.evaluation_id, stored.finished_at)
                            continue
                        to_activate.append((commit_number, stored.finished_at, stored.evaluation_id, stored.request))
            except Exception:
                logger.exception("could not read pending activations of %s", scenario)
                self.reconcile_later(scenario)
                continue
            by_component: dict[str, list[tuple[int | None, float | None, str, ArtifactEvaluationRequest]]] = {}
            for entry in to_activate:
                by_component.setdefault(entry[3].evaluated_artifact()[1], []).append(entry)
            ordered: list[tuple[int | None, float | None, str, ArtifactEvaluationRequest]] = []
            for entries in by_component.values():
                if all(entry[0] is not None for entry in entries):
                    entries.sort(key=lambda entry: (entry[0] or 0, entry[1] or 0.0), reverse=True)
                else:
                    # Mixed known and unknown commit numbers cannot be compared: preserve oldest-finished-first order.
                    entries.sort(key=lambda entry: entry[1] or 0.0)
                ordered.extend(entries)
            for commit_number, finished_at, evaluation_id, request in ordered:
                if stopped is not None and stopped.is_set():
                    return
                try:
                    with self.access.locked(scenario) as current:
                        still_pending = any(
                            stored.evaluation_id == evaluation_id and stored.finished_at == finished_at
                            for stored in self.ready_markers(current)
                        )
                        if stopped is not None and stopped.is_set():
                            return
                        if not still_pending:
                            continue
                        self.remember_pending_activation(scenario, request, evaluation_id, finished_at)
                        # Several evaluations of one artifact can share a retry. Track each valid marker
                        # so reopening one run cannot detach the others from their outstanding retry.
                        artifact_id, component = request.evaluated_artifact()
                        with self.due_settles_lock:
                            if (scenario, component, artifact_id) in self.due_activations:
                                continue
                        self.remember_activation_commit(scenario, request, commit_number)
                        if scenarios is None:
                            self.activate(scenario, request)
                        else:
                            self.activate(scenario, request, tries=ACTIVATION_ATTEMPTS - 1)
                except Exception:
                    self.reconcile_later(scenario)
                    logger.exception(
                        "could not reconcile pending activation of evaluation %s in %s", evaluation_id, scenario
                    )


__all__ = [
    "ACTIVATION_ATTEMPTS",
    "ACTIVATION_RETRY_SECONDS",
    "EvaluationActivations",
]
