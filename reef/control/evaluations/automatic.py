"""The automatic evaluations of ``ArtifactEvaluations``: evaluate each new artifact, and track those evaluations."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
from dataclasses import replace

from sqlalchemy.exc import SQLAlchemyError

from reef.control.evaluation_progress import CANCELLED_ERROR, evaluation_stop_reason
from reef.control.evaluations.admission import EvaluationAdmission, ModelNotReadyError
from reef.core.errors import ServiceUnavailableError
from reef.core.evaluation.requests import ArtifactEvaluationSettings
from reef.core.work.evaluation import preparation_id
from reef.core.work.inference import SERVING_QUEUE
from reef.protocol.base import ReefError
from reef.storage.scenario.automatic import PENDING_EVALUATIONS, NewArtifact
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import KeyedEvaluationStore, StoredEvaluation
from reef.storage.scenario.observer import CommitObserver

logger = logging.getLogger(__name__)

#: The wait before a new artifact whose scenario has not loaded its model yet is tried again, in seconds.
MODEL_RETRY_SECONDS = 10.0
AUTOMATIC_START_PREFIX = "reef-automatic:"


class NewArtifacts(CommitObserver):
    """Reports each artifact that a committed training step published, for the automatic evaluations.

    Values: ``queue`` holds a ``NewArtifact`` for each training step that published a non-isolated checkpoint, in
    commit order, and None once the observer closes. Purpose: the service gives it to its scenario storage as an observer
    (``open_scenario_storage``), so a commit reports here without the committer knowing,
    and ``ArtifactEvaluations`` reads ``queue`` on its own thread.
    """

    def __init__(self) -> None:
        self.closed = threading.Event()
        self.queue: queue.SimpleQueue[NewArtifact | None] = queue.SimpleQueue()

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

    def pending(self) -> list[NewArtifact]:
        """Read only the journal, without loading scenarios or opening inference engines."""
        registry = self.access.registry
        events: list[NewArtifact] = []
        if registry.storage.journals_automatic_evaluations:
            for name in registry.directory.names():
                with registry.lock_for(name):
                    if not registry.directory.has(name):
                        continue
                    with registry.storage.state_reads(name) as states:
                        documents = states.open(PENDING_EVALUATIONS).state_documents()
                    events.extend(NewArtifact(**json.loads(document)["new"]) for document in documents.values())
        return events

    def recover_and_read(self, new_artifacts: NewArtifacts) -> None:
        """Drain older commits before their live notifications, retrying interrupted startup reads."""
        while True:
            try:
                pending = self.pending()
            except (SQLAlchemyError, ReefError, OSError):
                logger.exception("could not read pending automatic evaluations")
                if new_artifacts.closed.wait(MODEL_RETRY_SECONDS):
                    return
            else:
                self.read_new_artifacts(new_artifacts, pending)
                return

    def read_new_artifacts(self, new_artifacts: NewArtifacts, pending: list[NewArtifact] | None = None) -> None:
        """Queue the evaluation of each new artifact that ``new_artifacts`` reports, until it reports None. An artifact
        whose scenario has not loaded its model yet (``ModelNotReadyError``) waits, and is tried again every
        ``MODEL_RETRY_SECONDS`` and with each new artifact. The later artifacts of the same component wait behind it, so
        that their evaluations start in commit order: ``supersede_older_automatic`` cancels the ones that started first.
        Those that still wait at the end are not evaluated, and the log names each."""
        waiting = pending or []
        timeout = 0.0 if waiting else None
        while True:
            try:
                new = new_artifacts.queue.get(timeout=timeout)
            except queue.Empty:
                due = waiting
            else:
                if new is None:
                    for artifact in waiting:
                        logger.warning(
                            "artifact %s of %s gets no automatic evaluation: control stopped before its model loaded",
                            artifact.artifact_id,
                            artifact.scenario,
                        )
                    return
                due = [*waiting, new]
            waiting = []
            for artifact in due:
                if any((each.scenario, each.component) == (artifact.scenario, artifact.component) for each in waiting):
                    waiting.append(artifact)
                    continue
                try:
                    self.deliver(artifact)
                except ModelNotReadyError:
                    waiting.append(artifact)
                except (ServiceUnavailableError, SQLAlchemyError, OSError):
                    logger.warning("will retry automatic evaluation of %s", artifact.artifact_id, exc_info=True)
                    waiting.append(artifact)
                except Exception:
                    logger.exception(
                        "could not queue the evaluation of artifact %s of %s", artifact.artifact_id, artifact.scenario
                    )

            timeout = MODEL_RETRY_SECONDS if waiting else None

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
        self.evaluate_with_settings(new, ArtifactEvaluationSettings.from_json(saved["settings"]), start)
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
        with self.access.locked(new.scenario) as current:
            made = any(
                row["artifact_id"] == new.artifact_id and row["snapshot"].revision == new.revision
                for row in current.artifact_catalog.artifact_rows()
            )
        if not made:
            return None
        if settings.component is None and new.component is not None:
            settings = replace(settings, component=new.component)
        elif settings.component is not None and new.component not in (None, settings.component):
            # Another component's trainer published the artifact: these settings evaluate their own component.
            return None
        if start is None:
            accepted = self.admission.accept(new.scenario, new.artifact_id, settings, state="queued")
        else:
            with self.access.locked(new.scenario) as current:
                evaluations = current.store.evaluations
                if not isinstance(evaluations, KeyedEvaluationStore):
                    raise ValueError("durable automatic evaluations require keyed starts")
                previous = evaluations.read_started(*start)
                if previous is not None:
                    existing, work = previous
                    if work is not None and existing.state in ("queued", "running"):
                        existing = self.admission.results.publish_start(evaluations, existing, work)
            if previous is not None:
                self.admission.results.settle(new.scenario, existing.evaluation_id)
                return existing
            accepted = self.admission.accept(new.scenario, new.artifact_id, settings, state="queued", start=start)
            self.admission.results.settle(new.scenario, accepted.evaluation_id)
        if accepted is None:
            return None
        _, component = accepted.request.evaluated_artifact()
        key = (new.scenario, component)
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
        with self.access.locked(scenario) as current:
            active = current.store.evaluations.active()
        active_tracked: set[str] = {accepted.evaluation_id}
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
            if other.state == "queued" or other.evaluation_id in tracked:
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
                    if candidate.state != "queued" and not still_tracked:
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
