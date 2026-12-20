"""Automatic evaluation observer and tracking mixin for ``ArtifactEvaluations``."""

from __future__ import annotations

import logging
import queue
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_progress import CANCELLED_ERROR, evaluation_stop_reason
from reef.control.operations.evaluation_results import EvaluationResults
from reef.core.evaluation import ArtifactEvaluationSettings
from reef.core.values import JsonValue
from reef.core.work.evaluation import EVALUATIONS_QUEUE, preparation_id
from reef.core.work.inference import SERVING_QUEUE
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import EvaluationRecipeCall, StoredEvaluation
from reef.storage.scenario.observer import RecordObserver

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NewArtifact:
    """An artifact that a training commit published: the scenario, the artifact's ID, the component whose artifact
    it is (None for a scenario with one component), and ``revision``, the storage revision of the commit's snapshot.

    ``NewArtifacts`` makes it. ``ArtifactEvaluations`` evaluates it with the scenario's settings when the commit
    made the artifact, and skips a component that the snapshot carried from an earlier commit.
    """

    scenario: str
    artifact_id: str
    component: str | None
    revision: str


class NewArtifacts(RecordObserver):
    """Reports each artifact that a committed training step published, for the automatic evaluations.

    Values: ``queue`` holds a ``NewArtifact`` for each training step that published a non-isolated checkpoint, in
    commit order, and None once the observer closes. Purpose: the service wraps its scenario storage with
    ``ObservedScenarioStorage(storage, new_artifacts)``, so a commit reports here without the committer knowing,
    and ``ArtifactEvaluations`` reads ``queue`` on its own thread.
    """

    def __init__(self) -> None:
        self.queue: queue.SimpleQueue[NewArtifact | None] = queue.SimpleQueue()

    def record_committed(self, commit: CommitRecord) -> None:
        # Only training makes the artifacts that Reef evaluates on its own: an activation or a new training start
        # names one that exists, and a person who imports an artifact decides what to do with it.
        if not commit.trained_artifact or commit.isolated:
            return
        revision = commit.snapshot.revision
        selected = commit.artifact_ids
        if selected is None:
            raise ValueError(f"commit {commit.commit_number} made an artifact and names no artifact ID")
        names = tuple(selected) if commit.component is None else (commit.component,)
        for name in names:
            component = None if len(selected) == 1 and commit.component is None else name
            self.queue.put(NewArtifact(commit.scenario, selected[name], component, revision))

    def close(self) -> None:
        self.queue.put(None)


class AutomaticEvaluationsMixin(ABC):
    """The methods of ``ArtifactEvaluations`` that evaluate each new artifact with its scenario's settings, cancel
    the older automatic evaluations that a new one supersedes, and finish the queue cleanup of those cancels.

    Values: ``dispatcher``, ``queue``, ``results`` and ``new_artifacts`` are those of ``ArtifactEvaluations``.
    ``automatic_lock`` guards the three maps that follow. Each map's keys are ``(scenario, component)``, and its
    values are sets of evaluation IDs. ``automatic_evaluations`` holds the automatic evaluations that may still
    run. ``pending_cancel_cleanup`` holds the cancelled ones whose queue items may still need a cancel.
    ``unresolved_cancels`` holds the ones whose cancel failed and whose state Reef could not read afterwards. A key
    can map to an empty set.

    Purpose: ``ArtifactEvaluations`` runs ``read_new_artifacts`` on its reader thread, and calls
    ``release_automatic_ownership`` when an operator resumes or retries an evaluation. A subclass implements
    ``accept`` and ``cancel``.
    """

    dispatcher: Dispatcher
    queue: WorkQueue
    results: EvaluationResults
    new_artifacts: NewArtifacts | None
    automatic_lock: threading.Lock
    automatic_evaluations: dict[tuple[str, str], set[str]]
    pending_cancel_cleanup: dict[tuple[str, str], set[str]]
    unresolved_cancels: dict[tuple[str, str], set[str]]

    @abstractmethod
    def accept(
        self,
        scenario: str,
        artifact_id: str,
        settings: ArtifactEvaluationSettings,
        *,
        state: Literal["queued", "running"],
        recipe_call: EvaluationRecipeCall | None = None,
        start: tuple[str, str] | None = None,
        override: Mapping[str, JsonValue] | None = None,
    ) -> StoredEvaluation:
        """Check and store the evaluation of ``artifact_id`` of ``scenario`` with ``settings``, queue its first
        work, and return it (``EvaluationAdmissionMixin.accept``)."""

    @abstractmethod
    def cancel(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None:
        """Cancel the evaluation ``evaluation_id`` of ``scenario`` and its queue items, and return it, or None when
        the scenario stores no such evaluation (``ArtifactEvaluations.cancel``)."""

    def read_new_artifacts(self) -> None:
        """Queue the evaluation of each new artifact that ``new_artifacts`` reports, until it reports None."""
        if self.new_artifacts is None:
            return
        while (new := self.new_artifacts.queue.get()) is not None:
            try:
                self.evaluate_new(new)
            except Exception:
                logger.exception("could not queue the evaluation of artifact %s of %s", new.artifact_id, new.scenario)

    def evaluate_new(self, new: NewArtifact) -> StoredEvaluation | None:
        """Queue the evaluation of ``new`` with its scenario's settings.

        Return None when the scenario has no settings, or when the artifact catalog lists ``new`` at an earlier
        snapshot: the commit carried that component, and it was evaluated when it was made.
        """
        stored = self.dispatcher.stored_settings(new.scenario).artifact_evaluation
        if stored is None:
            return None
        with self.dispatcher.locked_scenario(new.scenario) as current:
            made = any(
                row["artifact_id"] == new.artifact_id and row["snapshot"].revision == new.revision
                for row in current.artifact_rows()
            )
        if not made:
            return None
        settings = ArtifactEvaluationSettings.from_json(stored)
        if settings.component is None and new.component is not None:
            settings = replace(settings, component=new.component)
        elif settings.component is not None and new.component not in (None, settings.component):
            # Another component's trainer published the artifact: these settings evaluate their own component.
            return None
        accepted = self.accept(new.scenario, new.artifact_id, settings, state="queued")
        if accepted is None:
            return None
        key = (new.scenario, accepted.request.component)
        with self.automatic_lock:
            self.automatic_evaluations.setdefault(key, set()).add(accepted.evaluation_id)
        if settings.supersede_older:
            try:
                self.supersede_older_automatic(new.scenario, accepted)
            except Exception:
                logger.exception("could not supersede older automatic evaluations of %s", new.scenario)
        else:
            try:
                self.retry_pending_cancel_cleanup(new.scenario, accepted.request.component)
                self.prune_automatic_evaluations(new.scenario, accepted.request.component)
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
        with self.dispatcher.locked_scenario(scenario) as current:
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
        with self.dispatcher.locked_scenario(scenario) as current:
            stored = current.store.evaluations.read(evaluation_id)
            if stored is None or stored.state != "failed" or evaluation_stop_reason(stored) != "cancelled":
                return
            self.queue.cancel(SERVING_QUEUE, preparation_id(evaluation_id), CANCELLED_ERROR)
            items = self.results.rollouts(evaluation_id, scenario, payload=False)
            templates = self.results.templates(evaluation_id, scenario, payload=False)
            self.queue.cancel_items(
                EVALUATIONS_QUEUE, [item.id for item in (*items, *templates.values())], CANCELLED_ERROR
            )
            self.results.clear_wait_marks(scenario, evaluation_id, CANCELLED_ERROR)
            self.results.keep_progress(scenario, current.store.evaluations, stored)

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
                with self.dispatcher.locked_scenario(scenario) as current:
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
        key = (scenario, accepted.request.component)
        with self.automatic_lock:
            tracked = set(self.automatic_evaluations.get(key, ()))
        pending_cleanup, cleaned_up = self.retry_pending_cancel_cleanup(scenario, accepted.request.component)
        with self.dispatcher.locked_scenario(scenario) as current:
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
            if other.request.component != accepted.request.component:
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
                with self.dispatcher.locked_scenario(scenario) as current:
                    with self.automatic_lock:
                        still_tracked = evaluation_id in self.automatic_evaluations.get(key, ())
                        still_pending_cleanup = evaluation_id in self.pending_cancel_cleanup.get(key, ())
                    if still_pending_cleanup:
                        continue
                    candidate = current.store.evaluations.read(evaluation_id)
                    if candidate is None or candidate.state not in ("queued", "running"):
                        continue
                    if candidate.recipe_call is not None or candidate.request.component != accepted.request.component:
                        continue
                    if candidate.created_at > accepted.created_at:
                        continue
                    if candidate.state != "queued" and not still_tracked:
                        continue
                    self.cancel(scenario, evaluation_id)
            except Exception:
                failed_cancel.add(evaluation_id)
                logger.exception(
                    "could not cancel superseded automatic evaluation %s of %s",
                    evaluation_id,
                    scenario,
                )
                try:
                    with self.dispatcher.locked_scenario(scenario) as current:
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
                # Keep IDs added after ``tracked`` was read and retry IDs whose cancel failed.
                seen_inactive = tracked - active_tracked
                updated = ((current_tracked - seen_inactive - cleaned_up) | active_tracked | failed_cancel) - cancelled
                if updated:
                    self.automatic_evaluations[key] = updated
                else:
                    self.automatic_evaluations.pop(key, None)
