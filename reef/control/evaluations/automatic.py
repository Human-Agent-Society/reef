"""The automatic evaluations of ``ArtifactEvaluations``: evaluate each new artifact, and track those evaluations."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
from contextlib import nullcontext
from dataclasses import replace

from sqlalchemy.exc import SQLAlchemyError

from reef.control.evaluation_progress import CANCELLED_ERROR, evaluation_stop_reason
from reef.control.evaluations.admission import EvaluationAdmission, MissingEvaluationTasksError, ModelNotReadyError
from reef.core.errors import RequestStatusError, ServiceUnavailableError
from reef.core.evaluation.requests import ArtifactEvaluationSettings
from reef.core.work.evaluation import preparation_id
from reef.core.work.inference import SERVING_QUEUE
from reef.protocol.base import ReefError
from reef.storage.scenario.automatic import AUTOMATIC_START_PREFIX, PENDING_EVALUATIONS, NewArtifact
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import KeyedEvaluationStore, StoredEvaluation
from reef.storage.scenario.observer import CommitObserver

logger = logging.getLogger(__name__)

#: The wait before a new artifact whose scenario has not loaded its model yet is tried again, in seconds.
MODEL_RETRY_SECONDS = 10.0
RELEASED_AUTOMATIC = "released-automatic-evaluations"


class NewArtifacts(CommitObserver):
    """Reports each artifact that a committed training step published, for the automatic evaluations.

    Values: ``queue`` holds a ``NewArtifact`` for each training step that published a non-isolated checkpoint, in
    commit order, a scenario name to check its journal after an uncertain commit, and None once the observer
    closes. Purpose: the service gives it to its scenario storage as an observer
    (``open_scenario_storage``), so a commit reports here without the committer knowing,
    and ``ArtifactEvaluations`` reads ``queue`` on its own thread.
    """

    def __init__(self) -> None:
        self.closed = threading.Event()
        self.queue: queue.SimpleQueue[NewArtifact | str | None] = queue.SimpleQueue()

    def reopen(self) -> None:
        """Start a fresh reader after shutdown. Durable notifications are recovered from the journal."""
        if self.closed.is_set():
            self.queue = queue.SimpleQueue()
            self.closed.clear()

    def reconcile_commits(self, scenario: str) -> None:
        self.queue.put(scenario)

    def record_committed(self, commit: CommitRecord) -> None:
        for new in NewArtifact.published(commit):
            self.queue.put(new)

    def close(self) -> None:
        self.closed.set()
        self.queue.put(None)


class AutomaticEvaluations:
    """Evaluates each new artifact with its scenario's settings, cancels superseded automatic evaluations, and
    finishes queue cleanup for those cancels.

    The EvaluationAdmission in admission accepts new evaluations. Its ScenarioAccess, stored as access,
    supplies the settings store and locks the scenario during catalog reads.

    Values: ``automatic_lock`` guards the three maps that follow. Each map's keys are ``(scenario, component)``, and
    its values are sets of evaluation IDs. ``automatic_evaluations`` holds the automatic evaluations that may still
    run. ``pending_cancel_cleanup`` holds the cancelled ones whose queue items may still need a cancel.
    ``unresolved_cancels`` holds the ones whose cancel failed and whose state Reef could not read afterwards. A key
    can map to an empty set.

    Purpose: ``ArtifactEvaluations`` runs ``read_new_artifacts`` on its reader thread, and calls
    ``release_automatic_ownership`` when an operator resumes or retries an evaluation.
    """

    def __init__(self, admission: EvaluationAdmission) -> None:
        self.admission = admission
        self.access = admission.access
        self.automatic_lock = threading.Lock()
        self.automatic_evaluations: dict[tuple[str, str], set[str]] = {}
        self.pending_cancel_cleanup: dict[tuple[str, str], set[str]] = {}
        self.unresolved_cancels: dict[tuple[str, str], set[str]] = {}

    def pending(self, scenario: str) -> list[NewArtifact]:
        """Read one journal without loading its scenario. A damaged entry cannot hide later entries."""
        registry = self.access.registry
        with registry.lock_for(scenario):
            if not registry.directory.has(scenario):
                return []
            with registry.storage.state_reads(scenario) as states:
                documents = states.open(PENDING_EVALUATIONS).state_documents()
        events = []
        for key, document in documents.items():
            try:
                new = NewArtifact(**json.loads(document)["new"])
                if new.component is not None and not isinstance(new.component, str):
                    raise ValueError("invalid component of pending publication")
                if new.scenario != scenario or new.key != key:
                    raise ValueError("publication does not match its journal key")
                events.append(new)
            except (KeyError, TypeError, ValueError):
                logger.exception("invalid pending automatic evaluation %s of %s", key, scenario)
        return events

    def recover_and_read(self, new_artifacts: NewArtifacts) -> None:
        """Discover the names once. Only scenarios that could not be read need another scan."""
        registry = self.access.registry
        scenarios: tuple[str, ...] = ()
        if registry.storage.journals_automatic_evaluations:
            while True:
                try:
                    scenarios = registry.directory.names()
                    break
                except (SQLAlchemyError, ReefError, OSError, RuntimeError):
                    logger.exception("could not list scenarios with pending automatic evaluations")
                    if new_artifacts.closed.wait(MODEL_RETRY_SECONDS):
                        return
        self.read_new_artifacts(new_artifacts, scenarios, drain=False)

    def read_new_artifacts(
        self, new_artifacts: NewArtifacts, scenarios: tuple[str, ...] = (), *, drain: bool = True
    ) -> None:
        """Deliver the journal before live notifications for each scenario.

        A failed journal read defers only its scenario. Its next read includes any live publications skipped
        meanwhile. A missing model or task defers just that component, so supersession follows commit order.
        A service shutting down stops between deliveries. A standalone reader drains through its sentinel.
        """
        waiting: list[NewArtifact] = []
        unread = dict.fromkeys(scenarios, 0.0)
        retry_at = 0.0
        while True:
            due: list[NewArtifact] = []
            if unread and time.monotonic() >= retry_at:
                for scenario, due_at in tuple(unread.items()):
                    if due_at > time.monotonic():
                        continue
                    if new_artifacts.closed.is_set():
                        return
                    try:
                        due.extend(self.pending(scenario))
                    except (SQLAlchemyError, ReefError, OSError, RuntimeError):
                        logger.exception("could not read pending automatic evaluations of %s", scenario)
                        unread[scenario] = time.monotonic() + MODEL_RETRY_SECONDS
                    else:
                        unread.pop(scenario)
                retry_at = min(unread.values(), default=0.0)
            timeout = MODEL_RETRY_SECONDS if waiting else None
            if unread:
                timeout = max(0.0, retry_at - time.monotonic())
            try:
                new = new_artifacts.queue.get(timeout=0.0 if due else timeout)
            except queue.Empty:
                pass
            else:
                if new is None:
                    for artifact in waiting:
                        logger.warning(
                            "artifact %s of %s gets no automatic evaluation: control stopped before its model loaded",
                            artifact.artifact_id,
                            artifact.scenario,
                        )
                    return
                if isinstance(new, str):
                    # Only this scenario could have lost a commit notification. Its durable journal
                    # contains every outstanding publication in commit order, including earlier retries.
                    if new not in unread and self.access.registry.storage.journals_automatic_evaluations:
                        unread[new] = 0.0
                        retry_at = 0.0
                        due = [item for item in due if item.scenario != new]
                        waiting = [item for item in waiting if item.scenario != new]
                elif new.scenario not in unread:
                    due.append(new)
            due = [*waiting, *due]
            waiting = []
            blocked: set[tuple[str, str | None]] = set()
            for artifact in due:
                if not drain and new_artifacts.closed.is_set():
                    return
                key = (artifact.scenario, artifact.component)
                if key not in blocked:
                    try:
                        self.deliver(artifact)
                    except (ModelNotReadyError, MissingEvaluationTasksError):
                        blocked.add(key)
                    except (ServiceUnavailableError, SQLAlchemyError, OSError, RuntimeError):
                        logger.warning("will retry automatic evaluation of %s", artifact.artifact_id, exc_info=True)
                        blocked.add(key)
                    except Exception:
                        logger.exception(
                            "could not queue the evaluation of artifact %s of %s",
                            artifact.artifact_id,
                            artifact.scenario,
                        )
                if key in blocked:
                    waiting.append(artifact)

    def deliver(self, new: NewArtifact) -> None:
        """A duplicate wakeup costs a document read and no scenario load."""
        registry = self.access.registry
        if new.commit_number is None or not registry.storage.journals_automatic_evaluations:
            self.evaluate_new(new)
            return
        with registry.lock_for(new.scenario):
            if not registry.directory.has(new.scenario):
                return
            with registry.storage.state_reads(new.scenario) as states:
                document = states.open(PENDING_EVALUATIONS).state_document(new.key)
        if document is None:
            return
        saved = json.loads(document)
        if new != NewArtifact(**saved["new"]):
            raise ValueError("the queued publication differs from its durable record")
        fingerprint = hashlib.sha256(document.encode()).hexdigest()
        start = (AUTOMATIC_START_PREFIX + fingerprint, fingerprint)
        try:
            self.evaluate_with_settings(new, ArtifactEvaluationSettings.from_json(saved["settings"]), start)
        except RequestStatusError as exc:
            if exc.code not in (
                "evaluation_inputs_required",
                "evaluation_inputs_changed",
                "evaluation_collection_changed",
                "evaluation_collection_not_held",
            ):
                raise
            # The publication cannot be retargeted. Leaving it pending would start stale work after a later edit.
            logger.warning("Skipped automatic evaluation of %s in %s: %s", new.artifact_id, new.scenario, exc)
        with self.access.locked(new.scenario) as current:
            current.store.states.open(PENDING_EVALUATIONS).delete_state_document(key=new.key)

    def evaluate_new(self, new: NewArtifact) -> StoredEvaluation | None:
        """Evaluate an in-memory notification with the scenario's settings."""
        stored = self.access.registry.storage.read_settings(new.scenario).artifact_evaluation
        if stored is None:
            return None
        return self.evaluate_with_settings(new, ArtifactEvaluationSettings.from_json(stored), None)

    def evaluate_with_settings(
        self, new: NewArtifact, settings: ArtifactEvaluationSettings, start: tuple[str, str] | None
    ) -> StoredEvaluation | None:
        """Evaluate a new artifact once, skipping components carried from an earlier snapshot."""
        if settings.component is None and new.component is not None:
            settings = replace(settings, component=new.component)
        elif settings.component is not None and new.component not in (None, settings.component):
            # Another component's trainer published the artifact: these settings evaluate their own component.
            return None
        with self.access.locked(new.scenario) as current:
            # SQL can be ahead while the trainer retries completion of the commit. In that case the
            # catalog can still be cached for the previous commit, even after the observer reported this one.
            if start is not None and new.commit_number is not None and current.commit_number < new.commit_number:
                raise ServiceUnavailableError("the trainer has not finished publishing the artifact")
            revisions = {
                row["snapshot"].revision
                for row in current.artifact_catalog.artifact_rows()
                if row["artifact_id"] == new.artifact_id
            }
        if not revisions and start is not None:
            raise ServiceUnavailableError("the published artifact is not in the catalog yet")
        if new.revision not in revisions:
            return None
        if start is None:
            with self.access.locked(new.scenario) if self.admission.pins(settings) else nullcontext():
                accepted = self.admission.accept(new.scenario, new.artifact_id, settings, state="queued")
        else:
            with self.access.locked(new.scenario) as current:
                evaluations = current.store.evaluations
                if not isinstance(evaluations, KeyedEvaluationStore):
                    raise ValueError("durable automatic evaluations require keyed starts")
                previous = evaluations.read_started(*start)
                if previous is not None:
                    accepted, work = previous
                    # A lost queue acknowledgement can arrive after the replacement finished.
                    # Skip work publication in that case, but still supersede the older evaluations.
                    if accepted.state in ("queued", "running") and work is not None:
                        accepted = self.admission.results.publish_start(evaluations, accepted, work)
                else:
                    accepted = self.admission.accept(
                        new.scenario, new.artifact_id, settings, state="queued", start=start
                    )
            if accepted.state in ("queued", "running"):
                self.admission.results.settle(new.scenario, accepted.evaluation_id)
        if accepted is None:
            return None
        _, component = accepted.request.evaluated_artifact()
        key = (new.scenario, component)
        # Admission and replay both register automatic ownership. An operator may already have resumed
        # the run between the queue write and this point, including in a previous control process.
        with self.access.locked(new.scenario) as current:
            if start is not None:
                released = current.store.states.open(RELEASED_AUTOMATIC)
                if released.state_document(accepted.evaluation_id) is not None:
                    return accepted
            if accepted.state in ("queued", "running"):
                with self.automatic_lock:
                    self.automatic_evaluations.setdefault(key, set()).add(accepted.evaluation_id)
        if settings.supersede_older:
            try:
                self.supersede_older_automatic(new.scenario, accepted)
            except Exception:
                logger.exception("could not supersede older automatic evaluations of %s", new.scenario)
        else:
            try:
                self.retry_pending_cancel_cleanup(new.scenario, component)
                self.prune_automatic_evaluations(new.scenario, component)
            except Exception:
                logger.exception("could not prune tracked automatic evaluations of %s", new.scenario)
        return accepted

    def prune_automatic_evaluations(self, scenario: str, component: str) -> None:
        """Drop terminal or deleted IDs from ``automatic_evaluations`` even when supersession is disabled."""
        key = (scenario, component)
        with self.automatic_lock:
            tracked = set(self.automatic_evaluations.get(key, ()))
            pending_cleanup = set(self.pending_cancel_cleanup.get(key, ()))
        if not tracked:
            return
        tracked_ids = list(tracked)
        active_ids: set[str] = set()
        with self.access.locked(scenario) as current:
            for start in range(0, len(tracked_ids), 500):
                for item in current.store.evaluations.read_for_list(tracked_ids[start : start + 500]):
                    if item.state in ("queued", "running"):
                        active_ids.add(item.evaluation_id)
        with self.automatic_lock:
            current_tracked = self.automatic_evaluations.get(key)
            if current_tracked is not None:
                stale = tracked - active_ids - pending_cleanup
                self.automatic_evaluations[key] = current_tracked - stale

    def retry_cancel_cleanup(self, scenario: str, evaluation_id: str) -> None:
        """Retry remaining queue cleanup for an evaluation already marked failed/cancelled.

        Never calls ``cancel`` on a running evaluation so a resumed run cannot be revoked by a stale cleanup entry.
        """
        with self.access.locked(scenario) as current:
            stored = current.store.evaluations.read(evaluation_id)
            if stored is None or stored.state != "failed" or evaluation_stop_reason(stored) != "cancelled":
                return
            self.admission.queue.cancel(SERVING_QUEUE, preparation_id(evaluation_id), CANCELLED_ERROR)
            self.admission.results.cancel_rollouts(scenario, current.store.evaluations, stored)

    def retry_pending_cancel_cleanup(self, scenario: str, component: str) -> tuple[set[str], set[str]]:
        """Retry unfinished cancellation cleanup and resolve pending state inspections."""
        key = (scenario, component)
        with self.automatic_lock:
            unresolved = set(self.unresolved_cancels.get(key, ()))
            pending_cleanup = set(self.pending_cancel_cleanup.get(key, ()))
        resolved_unresolved: set[str] = set()
        promoted_cleanup: set[str] = set()
        for evaluation_id in unresolved:
            try:
                with self.access.locked(scenario) as current:
                    stored = current.store.evaluations.read(evaluation_id)
            except Exception:
                logger.exception(
                    "could not inspect unresolved cancellation state for evaluation %s of %s",
                    evaluation_id,
                    scenario,
                )
            else:
                resolved_unresolved.add(evaluation_id)
                if stored is not None and stored.state == "failed" and evaluation_stop_reason(stored) == "cancelled":
                    promoted_cleanup.add(evaluation_id)
                    pending_cleanup.add(evaluation_id)
        cleaned_up: set[str] = set()
        for evaluation_id in pending_cleanup:
            try:
                self.retry_cancel_cleanup(scenario, evaluation_id)
            except Exception:
                logger.exception(
                    "could not retry cancellation cleanup for automatic evaluation %s of %s",
                    evaluation_id,
                    scenario,
                )
            else:
                cleaned_up.add(evaluation_id)
        if resolved_unresolved or promoted_cleanup or cleaned_up:
            with self.automatic_lock:
                unresolved_set = self.unresolved_cancels.get(key)
                if unresolved_set is not None:
                    unresolved_set.difference_update(resolved_unresolved)
                    if not unresolved_set:
                        self.unresolved_cancels.pop(key, None)
                cleanup_set = self.pending_cancel_cleanup.setdefault(key, set())
                cleanup_set.update(promoted_cleanup)
                cleanup_set.difference_update(cleaned_up)
                if not cleanup_set:
                    self.pending_cancel_cleanup.pop(key, None)
                # Retire cleaned/resumed IDs from automatic_evaluations immediately so disabled paths and
                # failed active() scans cannot lose the resumed-run exclusion.
                tracked_set = self.automatic_evaluations.get(key)
                if tracked_set is not None:
                    tracked_set.difference_update(cleaned_up)
                    if not tracked_set:
                        self.automatic_evaluations.pop(key, None)
        return pending_cleanup, cleaned_up

    def release_automatic_ownership(self, scenario: str, component: str, evaluation_id: str) -> None:
        """Drop ``evaluation_id`` from automatic tracking once an operator explicitly resumes or retries it."""
        key = (scenario, component)
        with self.automatic_lock:
            for mapping in (self.automatic_evaluations, self.pending_cancel_cleanup, self.unresolved_cancels):
                entries = mapping.get(key)
                if entries is not None:
                    entries.discard(evaluation_id)
                    if not entries:
                        mapping.pop(key, None)

    def supersede_older_automatic(self, scenario: str, accepted: StoredEvaluation) -> None:
        """Cancel older queued or running automatic evaluations of the same component."""
        _, component = accepted.request.evaluated_artifact()
        key = (scenario, component)
        with self.automatic_lock:
            tracked = set(self.automatic_evaluations.get(key, ()))
        pending_cleanup, cleaned_up = self.retry_pending_cancel_cleanup(scenario, component)
        recovered: set[str] = set()
        with self.access.locked(scenario) as current:
            store = current.store.evaluations
            active = store.active()
            # An acknowledged start has no pending journal entry to replay after a restart. Its reserved
            # start ID still distinguishes it from a manual run. Inspect only untracked active peers.
            if isinstance(store, KeyedEvaluationStore) and self.access.registry.storage.journals_automatic_evaluations:
                peers = [
                    item.evaluation_id
                    for item in active
                    if item.request.component == component and item.evaluation_id not in tracked
                ]
                for evaluation_id, start_id in store.start_ids(peers).items():
                    if start_id.startswith(AUTOMATIC_START_PREFIX):
                        recovered.add(evaluation_id)
        active_tracked = {item.evaluation_id for item in active if item.evaluation_id == accepted.evaluation_id}
        to_cancel: list[str] = []
        for other in active:
            if other.evaluation_id == accepted.evaluation_id:
                continue
            if other.evaluation_id in pending_cleanup:
                # Never re-cancel an evaluation that was pending cleanup (e.g. resumed by an operator).
                continue
            if other.evaluation_id in tracked:
                active_tracked.add(other.evaluation_id)
            if other.recipe_call is not None:
                continue
            if other.request.component != component:
                continue
            if other.created_at > accepted.created_at:
                continue
            if other.state == "queued" or other.evaluation_id in tracked or other.evaluation_id in recovered:
                to_cancel.append(other.evaluation_id)
        cancelled: set[str] = set()
        failed_cancel: set[str] = set()
        needs_cleanup: set[str] = set()
        uninspected_cancels: set[str] = set()
        for evaluation_id in to_cancel:
            try:
                with self.access.locked(scenario) as current:
                    with self.automatic_lock:
                        still_tracked = evaluation_id in self.automatic_evaluations.get(key, ())
                        still_pending_cleanup = evaluation_id in self.pending_cancel_cleanup.get(key, ())
                    if still_pending_cleanup:
                        continue
                    candidate = current.store.evaluations.read(evaluation_id)
                    if candidate is None or candidate.state not in ("queued", "running"):
                        continue
                    if candidate.recipe_call is not None or candidate.request.component != component:
                        continue
                    if candidate.created_at > accepted.created_at:
                        continue
                    if (
                        self.access.registry.storage.journals_automatic_evaluations
                        and current.store.states.open(RELEASED_AUTOMATIC).state_document(evaluation_id) is not None
                    ):
                        continue
                    if candidate.state != "queued" and not still_tracked and evaluation_id not in recovered:
                        continue
                    self.admission.results.cancel_active(scenario, current.store.evaluations, evaluation_id)
            except Exception:
                failed_cancel.add(evaluation_id)
                logger.exception(
                    "could not cancel superseded automatic evaluation %s of %s",
                    evaluation_id,
                    scenario,
                )
                try:
                    with self.access.locked(scenario) as current:
                        after = current.store.evaluations.read(evaluation_id)
                    if after is not None and after.state == "failed" and evaluation_stop_reason(after) == "cancelled":
                        needs_cleanup.add(evaluation_id)
                except Exception:
                    # Keep unresolved cancellations separate from confirmed failed/cancelled cleanup so a
                    # still-running evaluation is not mistaken for a resumed run after storage recovers.
                    uninspected_cancels.add(evaluation_id)
                    logger.exception(
                        "could not inspect failed cancellation state for evaluation %s of %s",
                        evaluation_id,
                        scenario,
                    )
            else:
                cancelled.add(evaluation_id)
        with self.automatic_lock:
            if needs_cleanup:
                self.pending_cancel_cleanup.setdefault(key, set()).update(needs_cleanup)
            if uninspected_cancels:
                self.unresolved_cancels.setdefault(key, set()).update(uninspected_cancels)
            current_tracked = self.automatic_evaluations.get(key)
            if current_tracked is not None:
                # Keep IDs added after ``tracked`` was read, exclude IDs released since the snapshot,
                # and retry IDs whose cancel failed unless they were released.
                seen_inactive = tracked - active_tracked
                released = tracked - current_tracked
                restored = (active_tracked | failed_cancel) - released
                updated = ((current_tracked - seen_inactive - cleaned_up) | restored) - cancelled
                if updated:
                    self.automatic_evaluations[key] = updated
                else:
                    self.automatic_evaluations.pop(key, None)
