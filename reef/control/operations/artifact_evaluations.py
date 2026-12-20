"""Transport-independent handling of the artifact evaluations of a scenario.

A client asks Reef to evaluate one artifact: a component of one of the scenario's artifacts, with the other side
of its policy configured (RFC #959). A scenario can also hold settings that Reef evaluates each new artifact with:
when a commit publishes a checkpoint as a new artifact, Reef queues its evaluation. ``ArtifactEvaluations``
checks each request against the scenario and stores it in the scenario's evaluation store. For a dedicated
evaluation, control first sends a single serving request. Once inference reports readiness, control adds one
``evaluation_rollout`` item for each rollout to the ``evaluations`` work queue, where the evaluation service's
workers run them (``reef.evaluation.service.worker``). With ``max_concurrent_rollouts``, it keeps at most that many
rollouts that are not final in the queue, and adds the next ones as rollouts end (RFC #1276). A retry runs the
rollouts that failed again, and a resume runs the rollouts that a cancel or a stop ended or that never started; both
keep the same limit. With
``max_failed_fraction``, it stops an evaluation whose ended rollouts fail too often (RFC #1287). When every rollout of an
evaluation is final, ``EvaluationResults`` (``evaluation_results``) reads the scores, stores their ``PolicyEvaluation``, and gives it to the
scenario's activation rule (``Scenario.evaluation_refusal`` says which components Reef evaluates). No aiohttp types
appear here.
``reef.control.api.routes.evaluations`` adapts it to HTTP. ``EvaluationReads`` (``evaluation_reads``) reads the evaluations,
their rollouts and the calls of their rollouts; the app gives it the ``results`` of ``ArtifactEvaluations``.

This version evaluates a model artifact (a ``model`` or ``model_adapter`` component) on a runtime that serves an
artifact on request (``InferenceRuntime.serves_any_artifact``), on the Harbor tasks of the eval split of the
scenario's imported tasks (its samples). Its harness is a Harbor agent, or a harness tree that an artifact item of
the scenario's owner names, also from another scenario. It refuses a harness artifact, and a model artifact on any
other runtime.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, cast

from reef.artifact.artifact import Artifact
from reef.artifact.sources import ArtifactSources
from reef.control.dispatcher import Dispatcher
from reef.control.operations import evaluation_results
from reef.control.operations.collections import collection_tasks
from reef.control.operations.data import DataAccess, DataStoreUnavailableError
from reef.control.operations.evaluation_results import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    EvaluationResults,
    evaluation_stop_reason,
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_timed_out,
    rollout_work,
    template_work,
)
from reef.control.scenario.scenario import Scenario
from reef.core.errors import ReefError
from reef.core.evaluation import (
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    EvaluationCollection,
    PolicyModel,
    harness_item,
    harness_item_config,
    harness_item_env,
    refuse_legacy_sandbox_key,
)
from reef.core.evaluation.requests import request_settings
from reef.core.serving_config import ServingConfig
from reef.core.values import deep_merge
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATIONS_QUEUE,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    RETRY_WAIT_METADATA,
    EvaluationRollout,
    candidate_work,
    item_position,
    preparation_id,
    rollout_item_id,
    rollout_of,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.evaluation.service.harnesses import TreeHarness, harbor_agent
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import DescriptorError
from reef.harness.adapters.parts import PLACEHOLDER
from reef.harness.harbor.agent import can_run_in_task_container
from reef.harness.tree import HarnessTree, validate_tree
from reef.storage.coordination.work_queue import DEFERRED_ATTEMPTS, JsonValue, NewWork, WorkItem
from reef.storage.data.task_collections import CollectionNotFoundError
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import (
    EvaluationRecipeCall,
    EvaluationStart,
    EvaluationStartConflictError,
    EvaluationStateConflictError,
    KeyedEvaluationStore,
    StoredEvaluation,
    check_evaluation_start_id,
)
from reef.storage.scenario.observer import RecordObserver

logger = logging.getLogger(__name__)

#: The owner that every evaluation of the work queue stores: any service instance reads its rollouts.
QUEUE_OWNER = "evaluations-queue"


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


class RetrySelectionConflictError(EvaluationStateConflictError, ValueError):
    """A retry selection that the queue no longer matches.

    Values: an error belongs to the type if and only if ``ArtifactEvaluations.retry`` raised it for an
    ``expected_attempts`` mapping in which each ID is a rollout ID of the evaluation (``rollout_item_id`` with a
    task index and a repeat in the evaluation's range), that passes the other input checks of ``retry``, and in which
    at least one ID with a count of 1 or more names a rollout that the queue no longer holds, while it holds a later
    rollout of the same run (the rollout's task on e2b, else the evaluation). Settle adds the rollouts of a run in
    order, so that rollout was added and then lost: retention deleted it after the caller read it. A rollout with no
    later held rollout in its run was never added, and ``retry`` refuses its selection with a plain ``ValueError``.
    The error adds no field to its base classes.
    Purpose: ``retry`` raises it before any change, so the evaluation and its queue items stay as they were. A caller
    reads it as a conflict with the current state: it reads the rollouts again and makes a new selection. It is also
    a ``ValueError``, so that a caller that catches the errors of a bad selection still catches it. A selected count
    below the stored count, or equal to the count of an unended attempt, is a replay, not a conflict: ``retry``
    accepts it and leaves that rollout unchanged.
    """


class ArtifactEvaluations:
    """Accepts and queues the artifact evaluations of a service's scenarios, and changes them.

    Values: ``dispatcher`` holds the scenarios. ``queue`` is the dispatcher's work queue, which carries the rollouts
    to the evaluation service's workers. ``sources`` reads the harness tree of an artifact item. ``new_artifacts``
    reports the new artifacts that Reef evaluates with each scenario's settings, or is None for no automatic evaluation.
    ``task_sandbox_provider`` is the deployment's ``sandbox.tasks.provider``: the sandbox of each evaluation whose
    settings name none.
    ``requires_prepared_templates`` is the deployment's ``evaluation.require_prepared_templates``: each new evaluation
    on e2b runs a trial only from its task's prepared templates (``EvaluationRollout.requires_prepared_templates``).
    If ``pin_task_files`` is true, Reef stores the task files digests when it accepts an evaluation.
    ``results`` ends each evaluation as its rollouts end. ``reader`` is the thread that reads ``new_artifacts`` while
    the object is open, else None.

    Purpose: the evaluation write routes call ``supports_keyed_start``, ``start``, ``cancel``, ``retry`` and
    ``resume``, and the scenario update route calls ``configure``. The app gives ``results`` to the
    ``EvaluationReads`` of the evaluation read routes. ``open`` starts ``results`` and the reader of
    ``new_artifacts``; ``close`` stops them. No method reads through ``EvaluationReads``.
    The methods that change evaluations or their settings are ``start``, ``cancel``, ``retry``, ``resume``,
    ``run_again``, ``configure``, ``accept``, ``evaluate_new`` and ``read_new_artifacts``.
    """

    def __init__(
        self,
        dispatcher: Dispatcher,
        *,
        task_sandbox_provider: str = "docker",
        new_artifacts: NewArtifacts | None = None,
        sources: ArtifactSources | None = None,
        requires_prepared_templates: bool = False,
        pin_task_files: bool = False,
    ) -> None:
        if not isinstance(requires_prepared_templates, bool):
            raise TypeError("requires_prepared_templates is a bool")
        if not isinstance(pin_task_files, bool):
            raise TypeError("pin_task_files is a bool")
        self.dispatcher = dispatcher
        self.task_sandbox_provider = task_sandbox_provider
        self.sources = ArtifactSources.from_setting(()) if sources is None else sources
        self.new_artifacts = new_artifacts
        self.requires_prepared_templates = requires_prepared_templates
        self.pin_task_files = pin_task_files
        self.queue = dispatcher.queue
        self.results = EvaluationResults(dispatcher)
        self.reader: threading.Thread | None = None
        self._automatic_lock = threading.Lock()
        self._automatic_evaluations: dict[tuple[str, str], set[str]] = {}
        self._pending_cancel_cleanup: dict[tuple[str, str], set[str]] = {}
        self._unresolved_cancels: dict[tuple[str, str], set[str]] = {}

    def open(self) -> None:
        """Start ``results`` and the reader of ``new_artifacts``."""
        self.results.open()
        if self.new_artifacts is not None and self.reader is None:
            self.reader = threading.Thread(target=self.read_new_artifacts, name="reef-new-artifacts", daemon=True)
            self.reader.start()

    def close(self) -> None:
        """Stop the reader and ``results``."""
        if self.new_artifacts is not None and self.reader is not None:
            self.new_artifacts.queue.put(None)
            self.reader.join(timeout=5)
            self.reader = None
        self.results.close()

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
        with self._automatic_lock:
            self._automatic_evaluations.setdefault(key, set()).add(accepted.evaluation_id)
        if getattr(settings, "supersede_older", False):
            try:
                self._supersede_older_automatic(new.scenario, accepted)
            except Exception:
                logger.exception("could not supersede older automatic evaluations of %s", new.scenario)
        else:
            try:
                self._retry_pending_cancel_cleanup(new.scenario, accepted.request.component)
                self._prune_automatic_evaluations(new.scenario, accepted.request.component)
            except Exception:
                logger.exception("could not prune tracked automatic evaluations of %s", new.scenario)
        return accepted

    def _prune_automatic_evaluations(self, scenario: str, component: str) -> None:
        """Drop terminal or deleted IDs from ``_automatic_evaluations`` even when supersession is disabled."""
        key = (scenario, component)
        with self._automatic_lock:
            tracked = set(self._automatic_evaluations.get(key, ()))
            pending_cleanup = set(self._pending_cancel_cleanup.get(key, ()))
        if not tracked:
            return
        tracked_ids = list(tracked)
        active_ids: set[str] = set()
        with self.dispatcher.locked_scenario(scenario) as current:
            for start in range(0, len(tracked_ids), 500):
                for item in current.store.evaluations.read_for_list(tracked_ids[start : start + 500]):
                    if item.state in ("queued", "running"):
                        active_ids.add(item.evaluation_id)
        with self._automatic_lock:
            current_tracked = self._automatic_evaluations.get(key)
            if current_tracked is not None:
                stale = tracked - active_ids - pending_cleanup
                self._automatic_evaluations[key] = current_tracked - stale

    def _retry_cancel_cleanup(self, scenario: str, evaluation_id: str) -> None:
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

    def _retry_pending_cancel_cleanup(self, scenario: str, component: str) -> tuple[set[str], set[str]]:
        """Retry unfinished cancellation cleanup and resolve pending state inspections."""
        key = (scenario, component)
        with self._automatic_lock:
            unresolved = set(self._unresolved_cancels.get(key, ()))
            pending_cleanup = set(self._pending_cancel_cleanup.get(key, ()))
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
                self._retry_cancel_cleanup(scenario, evaluation_id)
            except Exception:
                logger.exception(
                    "could not retry cancellation cleanup for automatic evaluation %s of %s",
                    evaluation_id,
                    scenario,
                )
            else:
                cleaned_up.add(evaluation_id)
        if resolved_unresolved or promoted_cleanup or cleaned_up:
            with self._automatic_lock:
                unresolved_set = self._unresolved_cancels.get(key)
                if unresolved_set is not None:
                    unresolved_set.difference_update(resolved_unresolved)
                    if not unresolved_set:
                        self._unresolved_cancels.pop(key, None)
                cleanup_set = self._pending_cancel_cleanup.setdefault(key, set())
                cleanup_set.update(promoted_cleanup)
                cleanup_set.difference_update(cleaned_up)
                if not cleanup_set:
                    self._pending_cancel_cleanup.pop(key, None)
                # Retire cleaned/resumed IDs from _automatic_evaluations immediately so disabled paths and
                # failed active() scans cannot lose the resumed-run exclusion.
                tracked_set = self._automatic_evaluations.get(key)
                if tracked_set is not None:
                    tracked_set.difference_update(cleaned_up)
                    if not tracked_set:
                        self._automatic_evaluations.pop(key, None)
        return pending_cleanup, cleaned_up

    def _release_automatic_ownership(self, scenario: str, component: str, evaluation_id: str) -> None:
        """Drop ``evaluation_id`` from automatic tracking once an operator explicitly resumes or retries it."""
        key = (scenario, component)
        with self._automatic_lock:
            for mapping in (self._automatic_evaluations, self._pending_cancel_cleanup, self._unresolved_cancels):
                entries = mapping.get(key)
                if entries is not None:
                    entries.discard(evaluation_id)
                    if not entries:
                        mapping.pop(key, None)

    def _supersede_older_automatic(self, scenario: str, accepted: StoredEvaluation) -> None:
        """Cancel older queued or running automatic evaluations of the same component."""
        key = (scenario, accepted.request.component)
        with self._automatic_lock:
            tracked = set(self._automatic_evaluations.get(key, ()))
        pending_cleanup, cleaned_up = self._retry_pending_cancel_cleanup(scenario, accepted.request.component)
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
        unresolved_cancels: set[str] = set()
        for evaluation_id in to_cancel:
            try:
                with self.dispatcher.locked_scenario(scenario) as current:
                    with self._automatic_lock:
                        still_tracked = evaluation_id in self._automatic_evaluations.get(key, ())
                        still_pending_cleanup = evaluation_id in self._pending_cancel_cleanup.get(key, ())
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
                    unresolved_cancels.add(evaluation_id)
                    logger.exception(
                        "could not inspect failed cancellation state for evaluation %s of %s",
                        evaluation_id,
                        scenario,
                    )
            else:
                cancelled.add(evaluation_id)
        with self._automatic_lock:
            if needs_cleanup:
                self._pending_cancel_cleanup.setdefault(key, set()).update(needs_cleanup)
            if unresolved_cancels:
                self._unresolved_cancels.setdefault(key, set()).update(unresolved_cancels)
            current_tracked = self._automatic_evaluations.get(key)
            if current_tracked is not None:
                # Keep IDs added after ``tracked`` was read and retry IDs whose cancel failed.
                seen_inactive = tracked - active_tracked
                updated = ((current_tracked - seen_inactive - cleaned_up) | active_tracked | failed_cancel) - cancelled
                if updated:
                    self._automatic_evaluations[key] = updated
                else:
                    self._automatic_evaluations.pop(key, None)

    def supports_keyed_start(self, scenario: str) -> bool:
        """Return whether the scenario store can reserve evaluation start IDs."""
        with self.dispatcher.locked_scenario(scenario) as current:
            return isinstance(current.store.evaluations, KeyedEvaluationStore)

    def start(
        self,
        scenario: str,
        body: object,
        *,
        recipe_call: EvaluationRecipeCall | None = None,
        existing_only: bool = False,
    ) -> StoredEvaluation:
        """Check the request ``body`` against ``scenario``, store it, and queue its rollouts. ``recipe_call`` is the
        call of the recipe that asks for the evaluation, or None for a client's request.
        With ``existing_only``, find that recipe call for cancellation. Never start or publish work.

        Raise ``ValueError`` or ``ReefError`` for a request that the scenario cannot run, ``ScenarioNotFoundError``
        for an unknown scenario, and ``ArtifactNotFoundError`` for an unknown artifact.
        """
        if existing_only and (recipe_call is None or not isinstance(body, Mapping) or "start_id" not in body):
            raise ValueError("looking up an evaluation requires a recipe call and its start ID")
        # Keep the complete body in the start fingerprint. Only a direct start can override serving fields.
        override = None
        if isinstance(body, Mapping) and "serving_config" in body:
            override = body["serving_config"]
            if recipe_call is not None or not isinstance(override, Mapping):
                raise ValueError("serving_config must be an object on a manual evaluation")
            body = dict(body)
            body.pop("serving_config")
        if not isinstance(body, Mapping) or "start_id" not in body:
            artifact_id, settings = request_settings(body)
            return self.accept(
                scenario, artifact_id, settings, state="running", recipe_call=recipe_call, override=override
            )

        start_id = check_evaluation_start_id(body["start_id"])
        payload = {key: value for key, value in body.items() if key != "start_id"}
        identity = payload if override is None else {**payload, "serving_config": override}
        canonical = json.dumps(identity, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        with self.dispatcher.locked_scenario(scenario) as current:
            evaluations = current.store.evaluations
            if not isinstance(evaluations, KeyedEvaluationStore):
                raise NotImplementedError("the scenario store does not support evaluation start IDs")
            previous = evaluations.read_started(start_id, fingerprint)
            if existing_only:
                if previous is None or previous[0].recipe_call != recipe_call:
                    raise ValueError("no evaluation matches this recipe call")
                return previous[0]
            if previous is None:
                artifact_id, settings = request_settings(payload)
                try:
                    stored = self.accept(
                        scenario,
                        artifact_id,
                        settings,
                        state="running",
                        recipe_call=recipe_call,
                        start=(start_id, fingerprint),
                        override=override,
                    )
                except EvaluationStartConflictError:
                    previous = evaluations.read_started(start_id, fingerprint)
                    if previous is None:
                        raise
            if previous is not None:
                stored, first_work_json = previous
                if first_work_json is None or stored.state not in ("queued", "running"):
                    return stored
                stored = self.results.publish_start(evaluations, stored, first_work_json)
        self.results.settle(scenario, stored.evaluation_id)
        return stored

    def cancel(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None:
        """Cancel the evaluation ``evaluation_id`` of ``scenario`` and return it after the cancel; None when the
        scenario has no such evaluation.

        A queued or running evaluation fails with ``CANCELLED_ERROR``, and each of its rollouts that is not final
        fails with the same error. A worker that runs one of them stops its trial at its next lease extension. No
        rollout that waits for ``max_concurrent_rollouts`` starts. An evaluation that ended stays as it is.
        """
        with self.dispatcher.locked_scenario(scenario) as current:
            stored = current.store.evaluations.read(evaluation_id)
            if stored is None or stored.state in ("finished", "failed"):
                return stored
            # ``settle`` adds rollouts under this lock and adds none to a failed evaluation, so the listed rollouts
            # are all that it will ever have.
            # Stop the dedicated start even when it has not admitted a single rollout yet.
            self.queue.cancel(SERVING_QUEUE, preparation_id(evaluation_id), CANCELLED_ERROR)
            cancelled = current.store.evaluations.fail(
                evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled"
            )
            # Only the IDs, the states and the metadata are read here, so the payloads stay in the store.
            items = self.results.rollouts(evaluation_id, scenario, payload=False)
            templates = self.results.templates(evaluation_id, scenario, payload=False)
            self.queue.cancel_items(
                EVALUATIONS_QUEUE, [item.id for item in (*items, *templates.values())], CANCELLED_ERROR
            )
            # A waiting rollout keeps the error of its last attempt; one parked for capacity is cancelled.
            self.results.clear_wait_marks(scenario, evaluation_id, CANCELLED_ERROR)
            self.results.keep_progress(scenario, current.store.evaluations, cancelled)
        return cancelled

    def retry(
        self,
        scenario: str,
        evaluation_id: str,
        changes: Mapping[str, object] | None = None,
        *,
        expected_attempts: Mapping[str, int] | None = None,
        timed_out: bool = False,
    ) -> StoredEvaluation | None:
        """Run the failed rollouts of the evaluation ``evaluation_id`` of ``scenario`` once more, and return the
        evaluation, which runs (RFC #1340); None when the scenario has no such evaluation.

        A rollout failed when its own run ended with no score: its work item failed, or it finished with a failed
        score (``rollout_failed``). A rollout that a cancel or a stop of the evaluation ended did not fail
        (``rollout_cancelled``): a retry leaves it, and the rollouts that never started, to ``resume``. After a retry
        of a cancelled or stopped evaluation, the evaluation fails with that error again once the failed rollouts end.

        With ``timed_out``, the retry also runs again each rollout that scored after its agent ran out of the task's
        time (``rollout_timed_out``). Its new attempt replaces its score.

        ``expected_attempts`` optionally maps rollout IDs to their attempt counts when the caller selected them.
        Only those failed attempts run again. Replays leave queued, running, waiting, and later attempts unchanged.
        Each ID must belong to this evaluation. Each count must be a non-negative int and cannot exceed its stored count.
        The mapping must not be empty. These checks precede every change. ``ValueError`` for an ID that is not a
        rollout of this evaluation, a count above the stored count, a count of 0 for a rollout that the queue does not
        hold, a rollout that was never added to the queue, or an ended attempt that did not fail.
        ``RetrySelectionConflictError`` when the queue no longer holds a selected rollout with a count of 1 or more,
        but holds a later rollout of its run: retention deleted it after the caller read it.

        ``EvaluationStateConflictError`` for an unbounded retry with no rollout to run again. ``run_again`` gives the
        rest.
        """
        return self.run_again(
            scenario,
            evaluation_id,
            resumes=False,
            changes=changes,
            expected_attempts=expected_attempts,
            timed_out=timed_out,
        )

    def resume(
        self, scenario: str, evaluation_id: str, changes: Mapping[str, object] | None = None
    ) -> StoredEvaluation | None:
        """Run the rollouts of the evaluation ``evaluation_id`` of ``scenario`` that a cancel or a stop ended
        (``rollout_cancelled``), and start the rollouts that never started, and return the evaluation, which runs;
        None when the scenario has no such evaluation.

        A rollout that a cancel stopped in the middle of its run starts again from the start of its task. The failed
        rollouts keep their failures: ``retry`` runs them again.

        ``EvaluationStateConflictError`` for an evaluation with no rollout that a cancel or a stop ended and no
        rollout that never started. ``run_again`` gives the rest, and what ``changes`` can hold.
        """
        return self.run_again(scenario, evaluation_id, resumes=True, changes=changes)

    def run_again(
        self,
        scenario: str,
        evaluation_id: str,
        *,
        resumes: bool,
        changes: Mapping[str, object] | None = None,
        expected_attempts: Mapping[str, int] | None = None,
        timed_out: bool = False,
    ) -> StoredEvaluation | None:
        """Run once more the rollouts of the evaluation ``evaluation_id`` of ``scenario`` that ``resume`` (when
        ``resumes``) or ``retry`` chooses, and return the evaluation, which runs; None when the scenario has no such
        evaluation.

        Each chosen rollout goes back to the queue with its earlier attempts kept, while fewer than
        ``max_concurrent_rollouts`` rollouts are not final; the others wait (``rollout_waits``) and go back as
        rollouts end (``EvaluationResults.settle``). In an evaluation that requires prepared templates, a chosen
        rollout whose task's template item did not finish also waits: the template item goes to the queue again, and
        the rollout goes back once that item is final. The other rollouts stay as they are, and a scored rollout keeps
        its score. An evaluation that runs goes on with those rollouts in the queue again. An evaluation that ended
        runs again, without its result or its error. When the rollouts are final, ``EvaluationResults`` ends the
        evaluation as it ends a first run, and gives a finished one to the activation rule.

        ``changes`` is None or empty to keep the evaluation's request, or holds only ``max_concurrent_rollouts``: a
        positive int, or None for no limit. The evaluation then keeps that limit from now on, for these rollouts and
        for each rollout that waits. A lower limit stops no rollout that runs: fewer rollouts start until the
        rollouts that are not final are fewer than the limit.

        ``ValueError`` for any other ``changes``. ``EvaluationStateConflictError`` for an evaluation with no rollout
        to run again, and for an ended one whose
        rollouts the queue no longer keeps (``WorkQueue.delete_final``).
        """
        changes = {} if changes is None else changes
        if set(changes) - {"max_concurrent_rollouts"}:
            raise ValueError("a retry or a resume of an evaluation can change only max_concurrent_rollouts")
        if expected_attempts is not None and (
            resumes
            or not isinstance(expected_attempts, Mapping)
            or not expected_attempts
            or any(
                not isinstance(key, str) or type(count) is not int or count < 0
                for key, count in expected_attempts.items()
            )
        ):
            raise ValueError("expected_attempts must name failed rollout attempts for a retry")
        with self.dispatcher.locked_scenario(scenario) as current:
            stored = current.store.evaluations.read(evaluation_id)
            if stored is None:
                return None
            request = stored.request
            if "max_concurrent_rollouts" in changes:
                # ``replace`` checks the new limit before any change, so that a refused one changes nothing.
                limit = cast(int | None, changes["max_concurrent_rollouts"])
                request = replace(request, max_concurrent_rollouts=limit)
            total = len(request.task_names) * request.rollouts_per_task
            # Each rollout's payload repeats the harness: the reads of all the items leave the payloads out, as
            # ``cancel`` and ``settle`` do. Only a rollout that runs again gives its payload, read by its ID.
            items = self.results.rollouts(evaluation_id, scenario, payload=False)
            # An evaluation on e2b can end before it added a rollout: its template items are then all it has.
            templates = (
                self.results.templates(evaluation_id, scenario, payload=False) if request.sandbox == "e2b" else {}
            )
            ended = stored.state in ("finished", "failed")
            preparation = self.results.preparation(evaluation_id)
            evaluations = current.store.evaluations
            start_store = evaluations if isinstance(evaluations, KeyedEvaluationStore) else None
            first_work_json = (
                start_store.pending_start(evaluation_id)
                if start_store is not None
                and resumes
                and not items
                and not templates
                and (not ended or evaluation_stop_reason(stored) == "cancelled")
                and not self.results.start_work_expired(stored)
                else None
            )
            # Off e2b, the queue holds a prefix of the rollouts in task and repeat order (``settle``). On e2b it holds
            # template items for a range of tasks with no gap, and rollouts only of those tasks and of the tasks before
            # the range. Each task before the range has all its rollouts. The range starts at the first task, or at a
            # later one: an evaluation that started before Reef had template items ran its first tasks without them,
            # and the retention deletes a task's template item before its rollouts. Anything else means that the
            # retention deleted some rollouts.
            per_task = request.rollouts_per_task
            start = min(templates, default=len(request.task_names))
            before = [item.id for item in items if item_position(item.id)[1] < start]
            kept = before == [
                rollout_item_id(evaluation_id, *divmod(position, per_task)) for position in range(len(before))
            ]
            if templates:
                tasks = {item_position(item.id)[1] for item in items}
                kept = (
                    kept
                    and len(before) == start * per_task
                    and sorted(templates) == list(range(start, start + len(templates)))
                    and tasks <= set(range(start)) | set(templates)
                )
            if ended and (
                (not items and not templates and first_work_json is None and preparation is None)
                or not kept
                or (stored.state == "finished" and len(items) < total)
            ):
                raise EvaluationStateConflictError(f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts")
            if resumes:
                again = [item for item in items if rollout_cancelled(item)]
                # The rollouts that never started have no item yet: the settle below adds them.
                if not again and not (ended and len(items) < total) and first_work_json is None:
                    raise EvaluationStateConflictError(
                        f"evaluation {evaluation_id!r} has no rollout that a cancel or a stop ended, "
                        "and no rollout that never started"
                    )
            else:
                again = [
                    item
                    for item in items
                    if rollout_ended(item)
                    and not rollout_cancelled(item)
                    and (rollout_failed(item) or (timed_out and rollout_timed_out(item)))
                ]
                if expected_attempts is not None:
                    by_id = {item.id: item for item in items}
                    failed_ids = {item.id for item in again}
                    rollout_ids = {
                        rollout_item_id(evaluation_id, *divmod(position, per_task)) for position in range(total)
                    }
                    # Settle adds the rollouts of a run (a task on e2b, else the evaluation) in order. A selected
                    # rollout that the queue does not hold below the highest held one of its run was added and lost;
                    # one above it was never added. A lost rollout is checked after these input errors.
                    e2b = request.sandbox == "e2b"
                    run_positions: dict[str, tuple[int, int]] = {}
                    for item_id in by_id.keys() | (expected_attempts.keys() & rollout_ids):
                        index, repeat = item_position(item_id)[1:]
                        run_positions[item_id] = (index, repeat) if e2b else (0, index * per_task + repeat)
                    highest: dict[int, int] = {}
                    for item_id in by_id:
                        run, position = run_positions[item_id]
                        highest[run] = max(highest.get(run, -1), position)
                    lost = {
                        key
                        for key in expected_attempts.keys() & rollout_ids - by_id.keys()
                        if run_positions[key][1] < highest.get(run_positions[key][0], -1)
                    }
                    if any(
                        key not in rollout_ids
                        or (key not in by_id and (count == 0 or key not in lost))
                        or (
                            key in by_id
                            and (
                                by_id[key].attempt_count < count
                                or (
                                    by_id[key].attempt_count == count
                                    and rollout_ended(by_id[key])
                                    and key not in failed_ids
                                )
                            )
                        )
                        for key, count in expected_attempts.items()
                    ):
                        raise ValueError("the expected attempts must belong to failed rollouts of this evaluation")
                    if deleted := sorted(lost):
                        raise RetrySelectionConflictError(
                            f"evaluation {evaluation_id!r}: Reef no longer keeps the selected rollouts {deleted}"
                        )
                    again = [item for item in again if expected_attempts.get(item.id) == item.attempt_count]
                    if not again:
                        self.results.settle_changed(scenario, evaluation_id)
                        return stored
                if not again:
                    raise EvaluationStateConflictError(
                        f"evaluation {evaluation_id!r} has no failed rollout"
                        + (" and no timed-out rollout" if timed_out else "")
                    )
            # Before any change, read by ID the payloads that the run needs: the first rollout's, for the rollouts'
            # settings, and one rollout's of each task whose template item the queue no longer holds.
            first_again = self.queue.read(EVALUATIONS_QUEUE, again[0].id) if again else None
            if again and first_again is None:
                raise EvaluationStateConflictError(f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts")
            requires_templates = first_again is not None and rollout_of(first_again).requires_prepared_templates
            template_sources: dict[int, WorkItem] = {}
            for item in again if requires_templates else []:
                index = item_position(item.id)[1]
                if index in templates or index in template_sources:
                    continue
                source = self.queue.read(EVALUATIONS_QUEUE, item.id)
                if source is None:
                    raise EvaluationStateConflictError(
                        f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
                    )
                template_sources[index] = source
            if request.max_concurrent_rollouts != stored.request.max_concurrent_rollouts:
                # The settles that follow read the new limit from the store.
                stored = current.store.evaluations.limit_rollouts(evaluation_id, request.max_concurrent_rollouts)
                logger.info(
                    "evaluation %s of %s runs at most %s rollouts at once",
                    evaluation_id,
                    scenario,
                    request.max_concurrent_rollouts,
                )
            bypass_decided_stop = False
            if resumes:
                for item in items:
                    if item.metadata.get(RETRY_STOP_METADATA):
                        self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_STOP_METADATA, False)
                    if item.metadata.get(RETRY_STOP_REASON_METADATA):
                        self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_STOP_REASON_METADATA, False)
                bypass_decided_stop = (
                    request.stop_when_decided
                    or evaluation_stop_reason(stored) == "decided_stop"
                    or any(item.error == DECIDED_ERROR for item in items)
                    or any(item.metadata.get(RETRY_STOP_REASON_METADATA) == "decided_stop" for item in items)
                )
                if bypass_decided_stop:
                    # Persist the override on retained/resumed rollouts (or template items if no rollouts exist).
                    targets = (*items[:1], *again) if (items or again) else tuple(templates.values())
                    for item_id in dict.fromkeys(item.id for item in targets):
                        if (
                            self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, DECIDED_STOP_BYPASS_METADATA, True)
                            is None
                        ):
                            raise EvaluationStateConflictError(
                                f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
                            )
            elif (
                (stop_reason := evaluation_stop_reason(stored)) in ("failure_stop", "decided_stop")
                and len(items) < total
                and not any(rollout_cancelled(item) for item in items)
            ):
                # The prefix scheduler reads the first rollout before admission. A retried rollout must
                # also retain the stop if queue retention removes an older completed item during the retry.
                for item_id in dict.fromkeys(item.id for item in (items[0], *again)):
                    self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, RETRY_STOP_METADATA, total - len(items))
                    if stop_reason == "decided_stop":
                        self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, RETRY_STOP_REASON_METADATA, stop_reason)
            # An ended evaluation runs before its rollouts change, so the settle that follows each change sees it
            # running.
            reopened = current.store.evaluations.reopen(evaluation_id) if ended else stored
            if start_store is not None and first_work_json is not None:
                first_work = NewWork(**json.loads(first_work_json))
                self.queue.append(first_work)
                if bypass_decided_stop and first_work.queue == EVALUATIONS_QUEUE:

                    def _cancel_unbypassed() -> None:
                        try:
                            self.queue.cancel_items(EVALUATIONS_QUEUE, [first_work.id], CANCELLED_ERROR)
                        except Exception as cancel_exc:
                            logger.warning("could not cancel pending-start item %s: %s", first_work.id, cancel_exc)

                    try:
                        written = self.queue.write_metadata(
                            EVALUATIONS_QUEUE, first_work.id, DECIDED_STOP_BYPASS_METADATA, True
                        )
                    except Exception:
                        _cancel_unbypassed()
                        raise
                    if written is None:
                        _cancel_unbypassed()
                        raise EvaluationStateConflictError(
                            f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
                        )
                start_store.complete_start(evaluation_id)
            if ended and preparation is not None:
                # Retry the same serving item under a fresh lease. Mark the selected rollouts as waiting
                # until settlement sees the new endpoint, even if the old endpoint was already ready.
                self.queue.retry(SERVING_QUEUE, preparation.id)
            # A rollout that requires prepared templates runs again only once its task's template item finished.
            # Each template item of these tasks that did not finish goes to the queue again, or back to it when the
            # queue no longer holds it, and the task's rollouts wait until it is final (``settle``).
            unprepared: set[int] = set()
            if requires_templates:
                for item in again:
                    index = item_position(item.id)[1]
                    template = templates.get(index)
                    if index in unprepared or (template is not None and template.state == "finished"):
                        continue
                    if template is None:
                        self.queue.append(template_work(rollout_of(template_sources[index])))
                    else:
                        self.queue.retry(EVALUATIONS_QUEUE, template.id)
                    unprepared.add(index)
            waits = [item for item in again if item_position(item.id)[1] in unprepared]
            runs = [item for item in again if item_position(item.id)[1] not in unprepared]
            limit = request.max_concurrent_rollouts
            free = len(runs) if limit is None else max(limit - sum(not item.final for item in items), 0)
            if preparation is not None and (ended or not preparation.final):
                free = 0
            # Under the scenario lock, a settle sees each of these rollouts either queued or marked to wait.
            for item in (*waits, *runs[free:]):
                # A chosen rollout waits for capacity again from the first wait, as one that is queued at once does
                # (``WorkQueue.retry``). With a count of 0, it is no parked rollout (``rollout_parked``): the settle
                # queues it without the rest of its old wait.
                if item.deferred_attempt_count:
                    self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, DEFERRED_ATTEMPTS, 0)
                self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_WAIT_METADATA, True)
            for item in runs[:free]:
                self.queue.retry(EVALUATIONS_QUEUE, item.id)
            # Transfer ownership out of automatic tracking under this lock so supersession cannot cancel it.
            self._release_automatic_ownership(scenario, reopened.request.component, evaluation_id)
        operation = "resumes" if resumes else "retries"
        logger.info("evaluation %s of %s %s %d rollouts", evaluation_id, scenario, operation, len(again))
        # The settle starts the rollouts that never started, and ends an evaluation that has only waiting rollouts.
        self.results.settle_changed(scenario, evaluation_id)
        return reopened

    def configure(self, scenario: str, changes: Mapping[str, object]) -> dict[str, object]:
        """Store how Reef evaluates and activates each new artifact of ``scenario``, and return each changed
        setting as stored.

        ``changes`` holds ``artifact_evaluation``, ``activation``, or both:

        - ``artifact_evaluation`` is the settings that Reef evaluates each new artifact with, or None to evaluate
          none. Reef checks them against the scenario's active artifact, as it checks a client's request. The eval
          tasks can still be missing.
        - ``activation`` is the scenario's own built-in activation rule, or None to follow the deployment's rule.

        A setting that ``changes`` leaves out keeps its stored value. Reef checks the two settings together, and
        stores both or neither (``Dispatcher.set_evaluation_and_activation``). Raise ``ValueError`` or
        ``ReefError`` for settings that the scenario cannot run.
        """
        with self.dispatcher.locked_scenario(scenario) as current:
            stored = self.dispatcher.stored_settings(scenario)
            artifact_evaluation = stored.artifact_evaluation
            value = changes.get("artifact_evaluation")
            if value is not None:
                refuse_legacy_sandbox_key(value)
                settings = ArtifactEvaluationSettings.from_json(value)
                if harness_item(settings.harness) is not None:
                    raise ValueError("an automatic evaluation's harness is a Harbor agent, not an artifact item")
                self.checked(current, None, settings)
                artifact_evaluation = settings.to_json()
            elif "artifact_evaluation" in changes:
                artifact_evaluation = None
            activation = self.dispatcher.set_evaluation_and_activation(
                scenario,
                artifact_evaluation=artifact_evaluation,
                activation=changes.get("activation", stored.activation),
            )
        changed = {"artifact_evaluation": artifact_evaluation, "activation": activation}
        return {key: changed[key] for key in changed if key in changes}

    def checked(
        self, current: Scenario, artifact_id: str | None, settings: ArtifactEvaluationSettings
    ) -> tuple[ArtifactEvaluationRequest, Artifact, PolicyModel, str]:
        """The request of ``settings`` for ``artifact_id`` (None: the component's active artifact), the materialized
        artifact, the model that the runtime serves for it, and the runtime's API dialect; ``ValueError`` or
        ``ReefError`` when ``current`` cannot run it."""
        kinds = {name: component.kind for name, component in current.components.components.items()}
        component = settings.component
        if component is None:
            named = [name for name, kind in kinds.items() if kind is not None]
            if len(named) != 1:
                raise ValueError(f"name the component to evaluate: the artifacts hold {sorted(named)}")
            component = named[0]
        if component not in kinds:
            raise ValueError(f"the artifacts of scenario {current.name!r} hold no component {component!r}")
        if artifact_id is None:
            artifact_id = current.artifact_selection().components[component]
        request = settings.request(artifact_id, component, task_sandbox_provider=self.task_sandbox_provider)
        kind = kinds[component]
        if kind is None:
            raise ValueError(f"component {component!r} is no side of a policy, so Reef cannot evaluate it")
        runtime = current.runtime
        refusal = current.evaluation_refusal(component)
        if refusal is not None or runtime is None:
            # A scenario without a runtime always has a refusal, which names the reason.
            raise ReefError(refusal or f"scenario {current.name!r} has no runtime")
        if request.harness is None:
            raise ValueError(f"component {component!r} is a {kind}: configure the harness that runs it")
        # The evaluated component alone is made local: the snapshot's other components stay in the store.
        selected, snapshot = current.resolve_artifact(artifact_id, component)
        artifact = current.components.component_artifact(snapshot, selected.component).materialize()
        return request, artifact, runtime.artifact_model(artifact), runtime.api

    def held_collection(self, scenario: str, name: str, held: frozenset[str]) -> EvaluationCollection:
        """The collection ``name`` of the owner of ``scenario``, with the tasks of each benchmark that are in
        ``held``: the item IDs of the tasks of the scenario's eval split. A benchmark with no such task is left out.

        Raise ``ValueError`` when the owner stores no such collection, or when no task of it is in ``held``.
        """
        owner = self.dispatcher.scenario_owner(scenario)
        if owner is None:
            raise ValueError(f"scenario {scenario!r} has no owner, so it can use no collection")
        try:
            stored, tasks = collection_tasks(DataAccess.of(self.dispatcher).require_store(), owner, name)
        except (DataStoreUnavailableError, CollectionNotFoundError) as exc:
            raise ValueError(str(exc)) from exc
        benchmarks = tuple(
            (benchmark, in_split)
            for benchmark, item_ids in tasks.items()
            if (in_split := tuple(item_id for item_id in item_ids if item_id in held))
        )
        if not benchmarks:
            raise ValueError(f"the eval split of the imported tasks holds no task of the collection {name!r}")
        return EvaluationCollection(name, stored.average, benchmarks)

    def tree_harness(
        self,
        scenario: str,
        item_id: str,
        api: str,
        env: Mapping[str, str],
        config: Mapping[str, Mapping[str, Any]],
    ) -> TreeHarness:
        """The harness tree of the artifact item ``item_id`` of the owner of ``scenario``, for model calls of the
        dialect ``api``, whose agent's commands get the variables ``env``. Each object of ``config`` merges into the
        tree's ``config/<target>.json`` of its config target, as a tree's own config would.

        Raise ``ValueError`` when the item is not a tree that a task's container can run, when the tree with
        ``config`` fails the adapter's validation, such as for a key that Reef's model binding writes, or when
        ``env`` sets a token limit that is not a positive integer. The tasks are not read
        here: each rollout checks its own task against the tree's agent (``EvaluationRolloutWorker.score``).
        """
        owner = self.dispatcher.scenario_owner(scenario)
        if owner is None:
            raise ValueError(f"scenario {scenario!r} has no owner, so it can use no artifact item")
        try:
            item = DataAccess.of(self.dispatcher).require_store().read(owner, item_id)
        except DataStoreUnavailableError as exc:
            raise ValueError(str(exc)) from exc
        if item is None:
            raise ValueError(f"{owner!r} stores no item {item_id!r}")
        if item.kind != "artifact" or item.content is None or item.content["kind"] != "harness_plugin":
            raise ValueError(f"item {item_id!r} is not an artifact of the kind harness_plugin")
        uri, adapter = item.content["source_uri"], item.metadata.get("adapter")
        if uri is None:
            raise ValueError(
                f"artifact item {item_id!r} has no source_uri: only a published artifact can be evaluated"
            )
        if not isinstance(adapter, str):
            raise ValueError(f"artifact item {item_id!r} names no adapter in its metadata")
        try:
            descriptor = get_adapter(adapter)
        except DescriptorError as exc:
            raise ValueError(str(exc)) from exc
        if not can_run_in_task_container(descriptor):
            raise ValueError(f"adapter {adapter!r} cannot run in a task's container")
        if api not in descriptor.model_binding:
            raise ValueError(f"adapter {adapter!r} cannot call this runtime's API dialect {api!r}")
        files = self.sources.open(uri)
        tree = HarnessTree({path: files.read_bytes(path).decode("utf-8") for path in files.paths()})
        validation = validate_tree(tree, descriptor)
        if not validation.passed:
            raise ValueError(f"the harness tree of item {item_id!r} fails validation: {validation.message()}")
        if config:
            configured = dict(tree.files)
            for target, data in config.items():
                path = descriptor.layout.parts["config"].path.replace(PLACEHOLDER, target)
                configured[path] = (
                    json.dumps(deep_merge(json.loads(configured.get(path, "{}")), data), indent=2) + "\n"
                )
            tree = HarnessTree(configured)
            validation = validate_tree(tree, descriptor)
            if not validation.passed:
                raise ValueError(f"the harness config fails validation: {validation.message()}")
        harness = TreeHarness(adapter, api, tree.files, env)
        # Rendering now refuses a bad tree here, and not at the end of the evaluation.
        harness.policy_harness()
        return harness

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
        """Check and store the evaluation of ``artifact_id`` with ``settings``, started by ``recipe_call`` or not
        (None), and add its rollouts to the queue.

        A client's evaluation is stored ``running``; an automatic one ``queued``, until a worker takes one of its
        rollouts. On e2b, the template worker gets the owner that the scenario's record stores.
        """
        with self.dispatcher.locked_scenario(scenario) as current:
            request, artifact, model, api = self.checked(current, artifact_id, settings)
            runtime = current.runtime
            if runtime is None:
                raise ReefError(f"scenario {scenario!r} has no inference runtime")
            fields = current.served_serving_config()
            if override:
                checked = ServingConfig({request.component: override})
                fields.update(checked.component(request.component))
                runtime.serving_config(fields)
            serving_config = dict(runtime.evaluation_serving_config(artifact, fields))
            owner = self.dispatcher.candidates.task_owner(scenario) if request.sandbox == "e2b" else None
            selection = {**current.artifact_selection().to_dict(), request.component: request.artifact_id}
            samples = self.dispatcher.storage.sample_store(scenario, current.store)
            # The listing reads no task files: the eval split can hold many more tasks than the evaluation runs.
            # A scenario can use a task more than once (RFC #1420): an evaluation runs it once.
            held: dict[str, str] = {}
            for listed in () if samples is None else samples.listed_imported_tasks():
                if listed.split == "eval":
                    held.setdefault(listed.sample_id, listed.digest)
        held_names = frozenset(held)
        unknown = sorted(set(request.task_names) - held_names)
        if unknown:
            raise ValueError(f"the eval split of the imported tasks holds no tasks {unknown}")
        collection = (
            None if settings.collection is None else self.held_collection(scenario, settings.collection, held_names)
        )
        if collection is not None:
            collection_names = collection.task_names()
            names = tuple(name for name in held if name in collection_names)
        else:
            names = request.task_names or tuple(held)
        if not names:
            raise ValueError("the eval split of the imported tasks holds no task to evaluate on")
        sampled = settings.sampled_task_names(names, collection)
        if collection is not None and len(sampled) < len(names):
            # A stored benchmark contains only the tasks that run.
            sampled_names = frozenset(sampled)
            collection = replace(
                collection,
                benchmarks=tuple(
                    (benchmark, kept)
                    for benchmark, task_names in collection.benchmarks
                    if (kept := tuple(name for name in task_names if name in sampled_names))
                ),
            )
        names = sampled
        evaluation_id = uuid.uuid4().hex
        item = harness_item(request.harness)
        tree = (
            None
            if item is None
            else self.tree_harness(
                scenario, item, api, harness_item_env(request.harness), harness_item_config(request.harness)
            )
        )
        agent = None if tree is not None else harbor_agent(request.harness)
        # Deferred rollouts use the task names and, when pinned, the digests recorded here.
        request = replace(
            request,
            task_names=names,
            collection=collection,
            task_digests=tuple(held[name] for name in names) if self.pin_task_files else None,
        )
        planned_rollouts = (
            EvaluationRollout(
                scenario,
                evaluation_id,
                request.artifact_id,
                request.component,
                index,
                name,
                repeat,
                model,
                agent,
                request.sandbox,
                cast(dict[str, JsonValue], selection),
                tree,
                request.log_probs,
                owner=owner,
                requires_prepared_templates=self.requires_prepared_templates and request.sandbox == "e2b",
                task_digest=request.task_digest(index),
                serving_config=serving_config,
            )
            for index, name in enumerate(names)
            for repeat in range(request.rollouts_per_task)
        )
        dedicated = serving_config.get("dedicated_evaluation") is True
        if start is not None or dedicated:
            # Store the evaluation before exposing its dedicated server to inference. The first work
            # holds the plan until control can safely admit the first task.
            first = next(planned_rollouts)
            if dedicated:
                first_work = candidate_work(first)
            else:
                first_work = template_work(first) if request.sandbox == "e2b" else rollout_work(first)
            with self.dispatcher.locked_scenario(scenario) as current:
                evaluations = current.store.evaluations
                if start is None:
                    stored = evaluations.create(
                        evaluation_id=evaluation_id,
                        owner=QUEUE_OWNER,
                        request=request,
                        created_at=time.time(),
                        state=state,
                        recipe_call=recipe_call,
                    )
                    try:
                        self.queue.append(first_work)
                    except Exception as exc:
                        evaluations.fail(
                            evaluation_id, error=f"could not queue evaluation: {exc}", finished_at=time.time()
                        )
                        raise
                else:
                    if not isinstance(evaluations, KeyedEvaluationStore):
                        raise NotImplementedError("the scenario store does not support evaluation start IDs")
                    stored = evaluations.create(
                        evaluation_id=evaluation_id,
                        owner=QUEUE_OWNER,
                        request=request,
                        created_at=time.time(),
                        state=state,
                        recipe_call=recipe_call,
                        start=EvaluationStart(*start, json.dumps(asdict(first_work), ensure_ascii=True)),
                    )
                    self.queue.append(first_work)
                    evaluations.complete_start(evaluation_id)
                if dedicated:
                    self.results.settle_after(scenario, evaluation_id, time.time())
            return stored
        # The rollouts go to the queue before the evaluation exists, so that no reader sees an evaluation whose
        # rollouts are missing. An evaluation runs on all of its tasks or on none: when a step fails, the added
        # rollouts are cancelled and no evaluation is stored.
        # On e2b, the first tasks' template items go first; ``settle`` adds each task's rollouts once its template
        # item is final.
        rollouts = list(planned_rollouts)
        initial_work = (
            [
                template_work(rollout)
                for rollout in rollouts[:: request.rollouts_per_task][: evaluation_results.TEMPLATE_TASKS_AHEAD]
            ]
            if request.sandbox == "e2b"
            else [rollout_work(rollout) for rollout in rollouts[: request.max_concurrent_rollouts]]
        )
        added = [work.id for work in initial_work]
        try:
            self.queue.append_many(initial_work)
            with self.dispatcher.locked_scenario(scenario) as current:
                stored = current.store.evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    recipe_call=recipe_call,
                )
        except BaseException as exc:
            error = f"the evaluation was not stored: {type(exc).__name__}: {exc}"
            for start_index in range(0, len(added), 1000):
                self.queue.cancel_items(EVALUATIONS_QUEUE, added[start_index : start_index + 1000], error)
            raise
        # The workers can end every rollout before the evaluation exists; the results thread then found nothing to
        # end, so end it here.
        self.results.settle(scenario, evaluation_id)
        return stored


__all__ = [
    "QUEUE_OWNER",
    "ArtifactEvaluations",
    "NewArtifact",
    "NewArtifacts",
]
