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
evaluation is final, ``EvaluationResults`` (``results``) reads the scores, stores their ``PolicyEvaluation``, and gives it to the
scenario's activation rule (``Scenario.evaluation_refusal`` says which components Reef evaluates). No aiohttp types
appear here.
``reef.control.api.routes.evaluations`` adapts it to HTTP. ``EvaluationReads`` (``evaluation_reads``) reads the evaluations,
their rollouts and the calls of their rollouts; settlement uses the same reader as the routes.

This version evaluates a model artifact (a ``model`` or ``model_adapter`` component) on a runtime that serves an
artifact on request (``InferenceRuntime.serves_any_artifact``), on the Harbor tasks of the eval split of the
scenario's imported tasks (its samples). Its harness is a Harbor agent, or a harness tree that an artifact item of
the scenario's owner names, also from another scenario. It refuses a model artifact on any other runtime. A harness
artifact runs in the task's container and calls the model that the scenario serves now. An evaluation can name a benchmark of the owner in place of the eval split. An evaluation without an
artifact runs the tasks with an agent that calls no model (``calls_no_model``), on any scenario, or with another
harness on the model that the scenario serves now.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from typing import Literal, cast

from reef.control.dispatcher_settings import DispatcherSettings
from reef.control.evaluation_progress import CANCELLED_ERROR, evaluation_stop_reason, template_work
from reef.control.evaluations.admission import EvaluationAdmission
from reef.control.evaluations.automatic import RELEASED_AUTOMATIC, AutomaticEvaluations, NewArtifacts
from reef.control.evaluations.retries import RolloutAdmission, plan_rerun
from reef.control.evaluations.scheduling import apply_admission
from reef.control.scenario.scenario import Scenario
from reef.core.evaluation.requests import (
    ArtifactEvaluationSettings,
    harness_item,
    refuse_legacy_sandbox_key,
    request_settings,
)
from reef.core.http.records import RECIPE_CALL_PREFIX
from reef.core.labels import check_labels
from reef.core.work.evaluation import DECIDED_STOP_BYPASS_METADATA, EVALUATIONS_QUEUE, item_position, rollout_of
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import NewWork, WorkItem
from reef.execution.sandbox.task_environment import package_capabilities
from reef.storage.scenario.automatic import AUTOMATIC_START_PREFIX
from reef.storage.scenario.evaluations import (
    EvaluationRecipeCall,
    EvaluationStartConflictError,
    EvaluationStateConflictError,
    KeyedEvaluationStore,
    StoredEvaluation,
    check_evaluation_start_id,
)

logger = logging.getLogger(__name__)


class ArtifactEvaluations:
    """Accepts and queues the artifact evaluations of a service's scenarios, and changes them.

    Admission supplies scenario access, result processing and the work queue for one deployment.
    Settings applies evaluation changes to the same deployment.
    ``new_artifacts`` reports the new artifacts that Reef evaluates with each
    scenario's settings, or is None for no automatic evaluation.
    ``admission`` checks and queues each new evaluation. It holds the deployment's settings for them:
    ``task_sandbox_provider``, ``sources``, ``requires_prepared_templates`` and ``pin_task_files``.
    ``results`` ends each evaluation as its rollouts end. ``automatic`` uses the same ``admission`` to evaluate
    new artifacts and track automatic evaluations. ``reader`` is its thread when automatic evaluation is
    running, else None.

    Purpose: the evaluation write routes call ``supports_keyed_start``, ``start``, ``cancel`` and ``run_again``.
    The scenario update route calls ``configure``. The read routes and settlement share ``reads``. ``open`` starts ``results`` and the reader of
    ``new_artifacts``; ``close`` stops them.
    """

    def __init__(
        self, admission: EvaluationAdmission, settings: DispatcherSettings, new_artifacts: NewArtifacts | None
    ) -> None:
        self.admission = admission
        self.settings = settings
        self.new_artifacts = new_artifacts
        self.results = admission.results
        self.reads = self.results.reads
        self.access = admission.access
        self.queue = admission.queue
        self.reader: threading.Thread | None = None
        self.automatic = AutomaticEvaluations(admission)

    def open(self) -> None:
        """Start ``results`` and the reader of ``new_artifacts``."""
        self.results.open()
        if self.new_artifacts is not None and self.reader is None:
            self.new_artifacts.reopen()
            self.reader = threading.Thread(
                target=self.automatic.recover_and_read,
                args=(self.new_artifacts,),
                name="reef-new-artifacts",
                daemon=True,
            )
            self.reader.start()

    def close(self) -> None:
        """Stop the reader and ``results``."""
        if self.new_artifacts is not None and self.reader is not None:
            self.new_artifacts.close()
            # An in-flight admission still uses scenario storage and result processing. Do not close
            # either dependency or lose the reader handle until that delivery has actually returned.
            self.reader.join()
            self.reader = None
        self.results.close()

    def supports_keyed_start(self, scenario: str) -> bool:
        """Return whether the scenario store can reserve evaluation start IDs."""
        with self.access.locked(scenario) as current:
            return isinstance(current.store.evaluations, KeyedEvaluationStore)

    def capabilities(self, scenario: str, *, harbor_packages: bool) -> dict[str, object]:
        """The store's start support and, on request, the default sandbox's package policy."""
        result: dict[str, object] = {
            "evaluation_start_id": self.supports_keyed_start(scenario),
            "expected_inputs_digest": True,
        }
        if harbor_packages:
            result["harbor_packages"] = package_capabilities(self.admission.task_sandbox_provider)
        return result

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
        The ``labels`` of ``body`` are stored with the evaluation and change nothing in it. They are part of the body
        that a start ID identifies.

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
        expected = None
        if isinstance(body, Mapping) and "expected_inputs_digest" in body:
            expected = body["expected_inputs_digest"]
            if not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected):
                raise ValueError("expected_inputs_digest must be a lowercase SHA-256 hex digest")
            body = {key: value for key, value in body.items() if key != "expected_inputs_digest"}
        labels = None
        if isinstance(body, Mapping) and "labels" in body:
            labels = check_labels(body["labels"])
            body = {key: value for key, value in body.items() if key != "labels"}
        if not isinstance(body, Mapping) or "start_id" not in body:
            artifact_id, settings = request_settings(body)
            # The digests of a benchmark's tasks belong to the scenario's owner, which must not change before the
            # evaluation is stored: from then on, ``set_scenario_owner`` refuses a change.
            with (
                self.access.locked(scenario)
                if settings.benchmark is not None or expected is not None
                else nullcontext()
            ):
                return self.admission.accept(
                    scenario,
                    artifact_id,
                    settings,
                    state="running",
                    recipe_call=recipe_call,
                    override=override,
                    labels=labels,
                    expected_inputs_digest=expected,
                )

        start_id = check_evaluation_start_id(body["start_id"])
        payload = {key: value for key, value in body.items() if key != "start_id"}
        identity: dict[str, object] = dict(payload)
        if expected is not None:
            identity["expected_inputs_digest"] = expected
        if override is not None:
            identity["serving_config"] = override
        if labels is not None:
            identity["labels"] = labels
        canonical = json.dumps(identity, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        with self.access.locked(scenario) as current:
            evaluations = current.store.evaluations
            if not isinstance(evaluations, KeyedEvaluationStore):
                raise NotImplementedError("the scenario store does not support evaluation start IDs")
            previous = evaluations.read_started(start_id, fingerprint)
            if existing_only:
                if previous is None or previous[0].recipe_call != recipe_call:
                    raise ValueError("no evaluation matches this recipe call")
                return previous[0]
            if previous is None:
                if start_id.startswith(AUTOMATIC_START_PREFIX):
                    raise ValueError(
                        f"automatic evaluations reserve start IDs beginning with {AUTOMATIC_START_PREFIX!r}"
                    )
                if recipe_call is None and start_id.startswith(RECIPE_CALL_PREFIX):
                    # A client that took the start ID of a recipe's call would block the call. An evaluation that a
                    # client started so before this check still answers its repeat.
                    raise ValueError(
                        f"a new start_id does not start with {RECIPE_CALL_PREFIX!r}: recipes use these IDs"
                    )
                artifact_id, settings = request_settings(payload)
                try:
                    stored = self.admission.accept(
                        scenario,
                        artifact_id,
                        settings,
                        state="running",
                        recipe_call=recipe_call,
                        start=(start_id, fingerprint),
                        override=override,
                        labels=labels,
                        expected_inputs_digest=expected,
                    )
                except EvaluationStartConflictError:
                    previous = evaluations.read_started(start_id, fingerprint)
                    if previous is None:
                        raise
            if previous is not None:
                stored, first_work_json = previous
                if stored.recipe_call != recipe_call:
                    raise EvaluationStartConflictError(
                        f"the start ID {start_id!r} names an evaluation of another caller"
                    )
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
        rollout that waits for ``max_concurrent_rollouts`` starts. Repeating cancel on a cancelled evaluation
        finishes cancelling any preparation, rollout, or template items left by a partial earlier cancel. Any other
        evaluation that ended stays as it is.
        """
        with self.access.locked(scenario) as current:
            stored = current.store.evaluations.read(evaluation_id)
            if stored is None or stored.state == "finished":
                return stored
            if stored.state == "failed":
                if evaluation_stop_reason(stored) == "cancelled":
                    preparation = self.reads.preparation(evaluation_id)
                    if preparation is not None and not preparation.final:
                        self.queue.cancel(SERVING_QUEUE, preparation.id, CANCELLED_ERROR)
                    self.results.cancel_rollouts(scenario, current.store.evaluations, stored)
                return stored
            return self.results.cancel_active(scenario, current.store.evaluations, evaluation_id)

    def run_again(
        self,
        scenario: str,
        evaluation_id: str,
        operation: Literal["retry", "resume"],
        changes: Mapping[str, object] | None = None,
        *,
        expected_attempts: Mapping[str, int] | None = None,
        timed_out: bool = False,
    ) -> StoredEvaluation | None:
        """Run selected rollouts again, or return None if the evaluation does not exist.

        Retry selects failures and optionally scored timeouts. Expected attempts select a subset
        by rollout ID and nonnegative attempt count. Replayed attempts leave the request unchanged.
        Resume selects cancelled rollouts and admits unstarted work. Either operation can change
        max_concurrent_rollouts without cancelling active work. A missing retained rollout or an
        empty selection other than a replay raises EvaluationStateConflictError.
        """
        if operation not in ("retry", "resume"):
            raise ValueError("operation must be retry or resume")
        resumes = operation == "resume"
        if resumes and timed_out:
            raise ValueError("only a retry can select timed-out rollouts")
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
        with self.access.locked(scenario) as current:
            # Read the evaluation and its queue items.
            stored = current.store.evaluations.read(evaluation_id)
            if stored is None:
                return None
            request = stored.request
            if "max_concurrent_rollouts" in changes:
                # ``replace`` checks the new limit before any change, so that a refused one changes nothing.
                limit = cast(int | None, changes["max_concurrent_rollouts"])
                request = replace(request, max_concurrent_rollouts=limit)
            # Each rollout's payload repeats the harness: the reads of all the items leave the payloads out, as
            # ``cancel`` and ``settle`` do. Only a rollout that runs again gives its payload, read by its ID.
            items = self.reads.rollouts(evaluation_id, scenario, payload=False)
            # An evaluation on e2b can end before it added a rollout: its template items are then all it has.
            templates = (
                self.reads.templates(evaluation_id, scenario, payload=False) if request.sandbox == "e2b" else {}
            )
            ended = stored.state in ("finished", "failed")
            preparation = self.reads.preparation(evaluation_id)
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
            selection = plan_rerun(
                stored,
                request,
                items,
                templates,
                operation=operation,
                timed_out=timed_out,
                expected_attempts=expected_attempts,
                pending_start=first_work_json is not None,
                has_preparation=preparation is not None,
            )
            if selection is None:
                self.results.settle_changed(scenario, evaluation_id)
                return stored

            # Read the shared settings and one payload per missing template before any durable change.
            again = selection.rollouts
            first = self.queue.read(EVALUATIONS_QUEUE, again[0].id) if again else None
            if again and first is None:
                raise EvaluationStateConflictError(lost_error)
            admission = RolloutAdmission(
                selection,
                items,
                templates,
                requires_templates=first is not None and rollout_of(first).requires_prepared_templates,
                limit=request.max_concurrent_rollouts,
                waits_for_server=preparation is not None and (ended or not preparation.final),
            )
            template_work_items: list[NewWork | WorkItem] = []
            for item in admission.template_sources:
                template = templates.get(item_position(item.id)[1])
                if template is not None:
                    template_work_items.append(template)
                    continue
                source = (
                    first if first is not None and first.id == item.id else self.queue.read(EVALUATIONS_QUEUE, item.id)
                )
                if source is None:
                    raise EvaluationStateConflictError(lost_error)
                template_work_items.append(template_work(rollout_of(source)))

            # A replay of the automatic start must never reclaim a run taken over by an operator.
            # Keep the release across restarts, before making any of the operator's work runnable.
            if start_store is not None:
                start_id = start_store.start_ids([evaluation_id]).get(evaluation_id, "")
                if (
                    start_id.startswith(AUTOMATIC_START_PREFIX)
                    and self.access.registry.storage.journals_automatic_evaluations
                ):
                    current.store.states.open(RELEASED_AUTOMATIC).write_state_document(
                        key=evaluation_id, document="true"
                    )
            # Change the evaluation and its items.
            if request.max_concurrent_rollouts != stored.request.max_concurrent_rollouts:
                # The settles that follow read the new limit from the store.
                stored = evaluations.limit_rollouts(evaluation_id, request.max_concurrent_rollouts)
                logger.info(
                    "evaluation %s of %s runs at most %s rollouts at once",
                    evaluation_id,
                    scenario,
                    request.max_concurrent_rollouts,
                )
            for item_id, key, value in selection.marks:
                written = self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, key, value)
                if key == DECIDED_STOP_BYPASS_METADATA and written is None:
                    raise EvaluationStateConflictError(lost_error)
            # An ended evaluation runs before its rollouts change, so the settle that follows each change sees it
            # running.
            reopened = evaluations.reopen(evaluation_id) if ended else stored
            if start_store is not None and first_work_json is not None:
                self.publish_pending_start(
                    start_store, evaluation_id, first_work_json, bypass_decided_stop=selection.bypass_decided_stop
                )
            if ended and preparation is not None:
                # Retry the same serving item under a fresh lease. Mark the selected rollouts as waiting
                # until settlement sees the new endpoint, even if the old endpoint was already ready.
                self.queue.retry(SERVING_QUEUE, preparation.id)
            apply_admission(self.queue, admission, template_work_items)
            # Transfer ownership out of automatic tracking under this lock so supersession cannot cancel it.
            if reopened.request.component is not None:
                self.automatic.release_automatic_ownership(scenario, reopened.request.component, evaluation_id)
        action = "resumes" if resumes else "retries"
        logger.info("evaluation %s of %s %s %d rollouts", evaluation_id, scenario, action, len(again))
        # The settle starts the rollouts that never started, and ends an evaluation that has only waiting rollouts.
        self.results.settle_changed(scenario, evaluation_id)
        return reopened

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

    def configure(self, scenario: str, changes: Mapping[str, object]) -> dict[str, object]:
        """Store how Reef evaluates and activates each new artifact of ``scenario``, and return each changed
        setting as stored.

        ``changes`` holds ``artifact_evaluation``, ``activation``, or both:

        - ``artifact_evaluation`` is the settings that Reef evaluates each new artifact with, or None to evaluate
          none. Reef checks them against the scenario's active artifact, as it checks a client's request. The eval
          tasks can still be missing.
        - ``activation`` is the scenario's own built-in activation rule, or None for the default rule, ``always``.

        A setting that ``changes`` leaves out keeps its stored value. Reef checks the two settings together, and
        stores both or neither (``DispatcherSettings.set_evaluation_and_activation``). Raise ``ValueError`` or
        ``ReefError`` for settings that the scenario cannot run.
        """
        with self.access.locked(scenario) as current:
            checked = dict(changes)
            if "artifact_evaluation" in changes:
                checked["artifact_evaluation"] = self.checked_automatic(current, changes["artifact_evaluation"])
            artifact_evaluation, activation = self.settings.set_evaluation_and_activation(scenario, checked)
        changed = {"artifact_evaluation": artifact_evaluation, "activation": activation}
        return {key: changed[key] for key in changed if key in changes}

    def checked_automatic(self, current: Scenario, value: object) -> Mapping[str, object] | None:
        """``value``, the ``artifact_evaluation`` of a request, as ``ScenarioSettings`` stores it; None evaluates none.
        Raise ``ValueError`` or ``ReefError`` for settings with which ``current`` cannot evaluate its active artifact.
        """
        if value is None:
            return None
        refuse_legacy_sandbox_key(value)
        settings = ArtifactEvaluationSettings.from_json(value)
        if harness_item(settings.harness) is not None:
            raise ValueError("an automatic evaluation's harness is a Harbor agent, not an artifact item")
        if settings.benchmark is not None:
            raise ValueError("an automatic evaluation runs the eval split, so it names no benchmark")
        self.admission.checked(current, None, settings)
        return settings.to_json()
