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
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

from reef.artifact.sources import ArtifactSources
from reef.control.dispatcher import Dispatcher
from reef.control.operations.automatic_evaluations import AutomaticEvaluationsMixin, NewArtifacts
from reef.control.operations.evaluation_admission import EvaluationAdmissionMixin
from reef.control.operations.evaluation_progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    evaluation_stop_reason,
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_timed_out,
    template_work,
)
from reef.control.operations.evaluation_results import EvaluationResults
from reef.core.evaluation import (
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    harness_item,
    refuse_legacy_sandbox_key,
)
from reef.core.evaluation.requests import request_settings
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATIONS_QUEUE,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    RETRY_WAIT_METADATA,
    item_position,
    preparation_id,
    rollout_item_id,
    rollout_of,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.storage.coordination.work_queue import DEFERRED_ATTEMPTS, NewWork, WorkItem
from reef.storage.scenario.evaluations import (
    EvaluationRecipeCall,
    EvaluationStartConflictError,
    EvaluationStateConflictError,
    KeyedEvaluationStore,
    StoredEvaluation,
    check_evaluation_start_id,
)

logger = logging.getLogger(__name__)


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


class ArtifactEvaluations(EvaluationAdmissionMixin, AutomaticEvaluationsMixin):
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
        rollouts the queue no longer keeps (``WorkMaintenance.delete_final``).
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
        lost_error = f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
        with self.dispatcher.locked_scenario(scenario) as current:
            # Read the evaluation and its queue items.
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
            # A resume of an evaluation that a cancel stopped before its first work item publishes that work item.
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
            if ended and (
                (not items and not templates and first_work_json is None and preparation is None)
                or not queue_keeps_rollouts(evaluation_id, request, items, templates)
                or (stored.state == "finished" and len(items) < total)
            ):
                raise EvaluationStateConflictError(lost_error)

            # Choose the rollouts that run again.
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
                    again = selected_retry_rollouts(evaluation_id, request, items, again, expected_attempts)
                    if not again:
                        # Each selected attempt is a replay: nothing changes.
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
                raise EvaluationStateConflictError(lost_error)
            requires_templates = first_again is not None and rollout_of(first_again).requires_prepared_templates
            template_sources: dict[int, WorkItem] = {}
            for item in again if requires_templates else []:
                index = item_position(item.id)[1]
                if index in templates or index in template_sources:
                    continue
                source = self.queue.read(EVALUATIONS_QUEUE, item.id)
                if source is None:
                    raise EvaluationStateConflictError(lost_error)
                template_sources[index] = source

            # Change the evaluation and its items.
            if request.max_concurrent_rollouts != stored.request.max_concurrent_rollouts:
                # The settles that follow read the new limit from the store.
                stored = current.store.evaluations.limit_rollouts(evaluation_id, request.max_concurrent_rollouts)
                logger.info(
                    "evaluation %s of %s runs at most %s rollouts at once",
                    evaluation_id,
                    scenario,
                    request.max_concurrent_rollouts,
                )
            bypass_decided_stop = self.write_stop_marks(
                stored, request, items, again, templates, resumes=resumes, lost_error=lost_error
            )
            # An ended evaluation runs before its rollouts change, so the settle that follows each change sees it
            # running.
            reopened = current.store.evaluations.reopen(evaluation_id) if ended else stored
            if start_store is not None and first_work_json is not None:
                self.publish_pending_start(
                    start_store, evaluation_id, first_work_json, bypass_decided_stop=bypass_decided_stop
                )
            if ended and preparation is not None:
                # Retry the same serving item under a fresh lease. Mark the selected rollouts as waiting
                # until settlement sees the new endpoint, even if the old endpoint was already ready.
                self.queue.retry(SERVING_QUEUE, preparation.id)
            self.requeue_rollouts(
                again,
                items,
                templates,
                template_sources,
                requires_templates=requires_templates,
                limit=request.max_concurrent_rollouts,
                waits_for_server=preparation is not None and (ended or not preparation.final),
            )
            # Transfer ownership out of automatic tracking under this lock so supersession cannot cancel it.
            self._release_automatic_ownership(scenario, reopened.request.component, evaluation_id)
        operation = "resumes" if resumes else "retries"
        logger.info("evaluation %s of %s %s %d rollouts", evaluation_id, scenario, operation, len(again))
        # The settle starts the rollouts that never started, and ends an evaluation that has only waiting rollouts.
        self.results.settle_changed(scenario, evaluation_id)
        return reopened

    def write_stop_marks(
        self,
        stored: StoredEvaluation,
        request: ArtifactEvaluationRequest,
        items: Sequence[WorkItem],
        again: Sequence[WorkItem],
        templates: Mapping[int, WorkItem],
        *,
        resumes: bool,
        lost_error: str,
    ) -> bool:
        """Write the stop metadata of a resume or a retry on the queue items of the evaluation ``stored``, and return
        whether the evaluation must run on past a decided stop (``DECIDED_STOP_BYPASS_METADATA``).

        ``request`` is the evaluation's request with the changes of the call. ``items`` are its rollout items,
        ``again`` the ones that run again, and ``templates`` its template items by task index.

        A resume takes ``RETRY_STOP_METADATA`` and ``RETRY_STOP_REASON_METADATA`` off each rollout. When the
        evaluation asks for a decided stop, or a decided stop ended it or its rollouts, the resume writes
        ``DECIDED_STOP_BYPASS_METADATA`` on the first rollout and on ``again``, or on the template items when the
        evaluation has no rollout. It raises ``EvaluationStateConflictError`` with ``lost_error`` when the queue no
        longer holds one of them.

        A retry of an evaluation that a failure stop or a decided stop ended, with unstarted rollouts and no
        cancelled rollout, writes the count of unstarted rollouts (``RETRY_STOP_METADATA``) and a decided stop's
        reason on the first rollout and on ``again``. The prefix scheduler reads the first rollout before
        admission. A retried rollout must also keep the stop if the queue retention removes an older finished item
        during the retry. A retry returns False.
        """
        evaluation_id = stored.evaluation_id
        if not resumes:
            total = len(request.task_names) * request.rollouts_per_task
            stop_reason = evaluation_stop_reason(stored)
            if (
                stop_reason in ("failure_stop", "decided_stop")
                and len(items) < total
                and not any(rollout_cancelled(item) for item in items)
            ):
                for item_id in dict.fromkeys(item.id for item in (items[0], *again)):
                    self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, RETRY_STOP_METADATA, total - len(items))
                    if stop_reason == "decided_stop":
                        self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, RETRY_STOP_REASON_METADATA, stop_reason)
            return False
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
        if not bypass_decided_stop:
            return False
        targets = (*items[:1], *again) if (items or again) else tuple(templates.values())
        for item_id in dict.fromkeys(item.id for item in targets):
            if self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, DECIDED_STOP_BYPASS_METADATA, True) is None:
                raise EvaluationStateConflictError(lost_error)
        return True

    def publish_pending_start(
        self,
        start_store: KeyedEvaluationStore,
        evaluation_id: str,
        first_work_json: str,
        *,
        bypass_decided_stop: bool,
    ) -> None:
        """Append the first work item of a keyed start that a cancel stopped before its publication
        (``KeyedEvaluationStore.pending_start``), and mark the start complete in ``start_store``.

        ``first_work_json`` is the stored ``NewWork`` of that item. With ``bypass_decided_stop``, an item of the
        evaluations queue also gets ``DECIDED_STOP_BYPASS_METADATA``. When that write fails or finds no item, the
        item is cancelled with ``CANCELLED_ERROR``, the start stays pending, and the write's error or an
        ``EvaluationStateConflictError`` propagates.
        """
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
                raise EvaluationStateConflictError(f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts")
        start_store.complete_start(evaluation_id)

    def requeue_rollouts(
        self,
        again: Sequence[WorkItem],
        items: Sequence[WorkItem],
        templates: Mapping[int, WorkItem],
        template_sources: Mapping[int, WorkItem],
        *,
        requires_templates: bool,
        limit: int | None,
        waits_for_server: bool,
    ) -> None:
        """Put the rollouts ``again`` of a retry or a resume back in the queue, or mark them to wait.

        ``items`` are all the rollout items of the evaluation, and ``limit`` is its ``max_concurrent_rollouts``.
        When ``requires_templates``, each task of ``again`` whose template item in ``templates`` did not finish
        gets that item again: the queue retries it, or a new one is made from the task's payload in
        ``template_sources`` when the queue no longer holds it. The rollouts of those tasks wait. Of the other
        rollouts, as many go to the queue as the limit leaves free, and none while ``waits_for_server``. Each
        rollout that waits gets ``RETRY_WAIT_METADATA``, and ``EvaluationResults.settle`` queues it later. The caller
        holds the scenario's lock, so a settle sees each rollout either queued or marked to wait.
        """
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
        free = len(runs) if limit is None else max(limit - sum(not item.final for item in items), 0)
        if waits_for_server:
            free = 0
        for item in (*waits, *runs[free:]):
            # A chosen rollout waits for capacity again from the first wait, as one that is queued at once does
            # (``WorkQueue.retry``). With a count of 0, it is no parked rollout (``rollout_parked``): the settle
            # queues it without the rest of its old wait.
            if item.deferred_attempt_count:
                self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, DEFERRED_ATTEMPTS, 0)
            self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_WAIT_METADATA, True)
        for item in runs[:free]:
            self.queue.retry(EVALUATIONS_QUEUE, item.id)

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


def queue_keeps_rollouts(
    evaluation_id: str,
    request: ArtifactEvaluationRequest,
    items: Sequence[WorkItem],
    templates: Mapping[int, WorkItem],
) -> bool:
    """Return whether the queue still holds every rollout and template item that the settles of the evaluation
    ``evaluation_id`` added. ``items`` are its rollout items in task and repeat order, and ``templates`` its template
    items by task index.

    Off e2b, the queue holds a prefix of the rollouts in task and repeat order (``settle``). On e2b it holds template
    items for a range of tasks with no gap, and rollouts only of those tasks and of the tasks before the range. Each
    task before the range has all its rollouts. The range starts at the first task, or at a later one: an evaluation
    that started before Reef had template items ran its first tasks without them, and the retention deletes a task's
    template item before its rollouts. Any other layout means that the retention deleted some rollouts.
    """
    per_task = request.rollouts_per_task
    first_template_task = min(templates, default=len(request.task_names))
    before = [item.id for item in items if item_position(item.id)[1] < first_template_task]
    if before != [rollout_item_id(evaluation_id, *divmod(position, per_task)) for position in range(len(before))]:
        return False
    if not templates:
        return True
    tasks = {item_position(item.id)[1] for item in items}
    return (
        len(before) == first_template_task * per_task
        and sorted(templates) == list(range(first_template_task, first_template_task + len(templates)))
        and tasks <= set(range(first_template_task)) | set(templates)
    )


def selected_retry_rollouts(
    evaluation_id: str,
    request: ArtifactEvaluationRequest,
    items: Sequence[WorkItem],
    failed: Sequence[WorkItem],
    expected_attempts: Mapping[str, int],
) -> list[WorkItem]:
    """Return the rollouts of ``failed`` whose attempt count ``expected_attempts`` selects for a retry.

    ``items`` are all the rollout items of the evaluation ``evaluation_id``, and ``failed`` the ones that a retry
    without a selection runs again. A selected count below the stored count, or equal to the count of an attempt
    that did not end, is a replay: the rollout is not in the result.

    Raise ``ValueError`` for an ID that is not a rollout of the evaluation, a count above the stored count, a count
    of 0 for a rollout that the queue does not hold, a rollout that was never added to the queue, or an ended
    attempt that did not fail. Then raise ``RetrySelectionConflictError`` for a selected rollout that the queue
    added and lost.
    """
    per_task = request.rollouts_per_task
    total = len(request.task_names) * per_task
    by_id = {item.id: item for item in items}
    failed_ids = {item.id for item in failed}
    rollout_ids = {rollout_item_id(evaluation_id, *divmod(position, per_task)) for position in range(total)}
    # Settle adds the rollouts of a run (a task on e2b, else the evaluation) in order. A selected rollout that the
    # queue does not hold below the highest held one of its run was added and lost; one above it was never added.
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
    refused = "the expected attempts must belong to failed rollouts of this evaluation"
    for rollout_id, count in expected_attempts.items():
        if rollout_id not in rollout_ids:
            raise ValueError(refused)
        item = by_id.get(rollout_id)
        if item is None:
            # A count of 0 names no attempt; a rollout that was never added has no attempt to run again.
            if count == 0 or rollout_id not in lost:
                raise ValueError(refused)
            continue
        if item.attempt_count < count:
            raise ValueError(refused)
        if item.attempt_count == count and rollout_ended(item) and rollout_id not in failed_ids:
            raise ValueError(refused)
    # A lost rollout is checked after the input errors.
    if deleted := sorted(lost):
        raise RetrySelectionConflictError(
            f"evaluation {evaluation_id!r}: Reef no longer keeps the selected rollouts {deleted}"
        )
    return [item for item in failed if expected_attempts.get(item.id) == item.attempt_count]


__all__ = [
    "ArtifactEvaluations",
    "RetrySelectionConflictError",
]
