"""Transport-independent handling of the artifact evaluations of a scenario.

A client asks Reef to evaluate one artifact: a component of one of the scenario's artifacts, with the other side
of its policy configured (RFC #959). A scenario can also hold settings that Reef evaluates each new artifact with:
when a commit publishes a checkpoint as a new artifact, Reef queues its evaluation. ``ArtifactEvaluations``
checks each request against the scenario and stores it in the scenario's evaluation store. It adds one
``evaluation_rollout`` item for each rollout to the ``evaluations`` work queue, where the evaluation service's
workers run them (``reef.evaluation.service.worker``). With ``max_concurrent_rollouts``, it keeps at most that many
rollouts that are not final in the queue, and adds the next ones as rollouts end (RFC #1276). A retry runs the
rollouts that failed again, and a resume runs the rollouts that a cancel or a stop ended or that never started; both
keep the same limit. With
``max_failed_fraction``, it stops an evaluation whose ended rollouts fail too often (RFC #1287). When every rollout of an
evaluation is final, ``EvaluationResults`` (``evaluation_results``) reads the scores, stores their ``PolicyEvaluation``, and gives it to the
scenario's activation rule (``Scenario.evaluation_refusal`` says which components Reef evaluates). No aiohttp types
appear here.
``reef.api.routes.evaluations`` adapts it to HTTP.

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
from collections import Counter, OrderedDict
from collections.abc import Iterator, Mapping, Sequence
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
    FAILURE_STOP_PREFIX,
    EvaluationResults,
    evaluation_progress,
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_result,
    rollout_waits,
    rollout_work,
    template_work,
)
from reef.control.operations.evaluation_trajectories import (
    StoredCalls,
    attempt_trajectories,
    iter_attempt_trajectories,
    verifier_trajectory,
)
from reef.control.scenario.scenario import Scenario
from reef.core.errors import ReefError
from reef.core.evaluation import (
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    Caller,
    EvaluationCall,
    EvaluationCallTotals,
    EvaluationCollection,
    PolicyModel,
    RolloutScore,
    harness_item,
    harness_item_config,
    harness_item_env,
    mean_benchmark_score,
    mean_score,
)
from reef.core.values import deep_merge
from reef.evaluation.service.harnesses import TreeHarness, harbor_agent
from reef.evaluation.service.messages import EvaluationRollout, item_position, rollout_item_id
from reef.evaluation.service.worker import (
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_QUEUE,
    RETRY_STOP_METADATA,
    RETRY_WAIT_METADATA,
    agent_calls_kept,
    rollout_of,
)
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import DescriptorError
from reef.harness.adapters.parts import PLACEHOLDER
from reef.harness.harbor.agent import can_run_in_task_container
from reef.harness.tree import HarnessTree, validate_tree
from reef.storage.coordination.work_queue import DEFERRED_ATTEMPTS, JsonValue, NewWork, WorkItem
from reef.storage.data.item_kinds import evaluation_call_id
from reef.storage.data.store import DataStore, RolloutCallTotals, StoredItem, record_source, sum_evaluation_calls
from reef.storage.data.task_collections import CollectionNotFoundError
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import (
    EvaluationStart,
    EvaluationStartConflictError,
    EvaluationStateConflictError,
    KeyedEvaluationStore,
    StoredEvaluation,
    check_evaluation_start_id,
)
from reef.storage.scenario.observer import RecordObserver
from reef.storage.scenario.record_items import (
    evaluation_call_items,
    evaluation_call_summary,
    evaluation_trajectory_items,
    stored_evaluation_call,
)

logger = logging.getLogger(__name__)

#: The seconds after the end of a rollout item after which a reader takes its kept calls as complete, though the store
#: misses some (``ArtifactEvaluations.rollout_calls_kept``): a worker keeps its calls within seconds, so a call that is
#: still missing then was lost.
CALLS_SETTLE_SECONDS = 1800.0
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

    Values: ``queue`` holds a ``NewArtifact`` for each committed training step that published a checkpoint, in
    commit order, and None once the observer closes. Purpose: the service wraps its scenario storage with
    ``ObservedScenarioStorage(storage, new_artifacts)``, so a commit reports here without the committer knowing,
    and ``ArtifactEvaluations`` reads ``queue`` on its own thread.
    """

    def __init__(self) -> None:
        self.queue: queue.SimpleQueue[NewArtifact | None] = queue.SimpleQueue()

    def record_committed(self, commit: CommitRecord) -> None:
        # Only training makes the artifacts that Reef evaluates on its own: an activation or a new training start
        # names one that exists, and a person who imports an artifact decides what to do with it.
        if not commit.trained_artifact:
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


def request_settings(body: object) -> tuple[str, ArtifactEvaluationSettings]:
    """The artifact ID and the settings of a client's evaluation request ``body``.

    Raise ``ValueError`` for a body that is not an object, has no non-empty ``artifact_id``, or has settings
    that ``ArtifactEvaluationSettings.from_json`` refuses.
    """
    if not isinstance(body, Mapping):
        raise ValueError("an evaluation request is a JSON object")
    artifact_id = body.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise ValueError("an evaluation request names a non-empty artifact_id")
    return artifact_id, ArtifactEvaluationSettings.from_json(
        {key: value for key, value in body.items() if key != "artifact_id"}
    )


#: The most ended evaluations whose progress one ``EndedProgress`` keeps.
ENDED_PROGRESS_ENTRIES = 10_000


class EndedProgress:
    """The progress of ended evaluations, so that a list of evaluations does not read their rollouts again.

    Values: ``entries`` maps the key ``(scenario, evaluation_id, finished_at)`` of an ended evaluation to its
    ``evaluation_progress``, computed from rollouts that had all ended (``rollout_ended``), or to None when the queue
    held none of its rollouts. It holds at most
    ``ENDED_PROGRESS_ENTRIES`` keys, in the order of their last use. ``lock`` guards ``entries`` for the threads of
    concurrent routes.

    The rollouts of an ended evaluation stay ended until a retry or a resume reopens the evaluation, and its next end
    gives it a new ``finished_at``. So a key describes one run of the evaluation, and its progress does not change.
    An ended evaluation gets no new rollout, so one without rollouts keeps none.
    An entry outlives the queue's deletion of the rollouts after their retention: the list then shows the progress
    that they gave, not null.

    Operations: ``read(scenario, stored)`` is ``(True, entry)`` for the entry of ``stored``'s key, or
    ``(False, None)`` when ``stored`` runs or has no entry. ``add(scenario, stored, items, progress)`` keeps
    ``progress``, None for an evaluation without rollouts, under ``stored``'s key when ``stored`` ended
    and every one of ``items``, its rollouts, ended; else it keeps nothing. Above ``ENDED_PROGRESS_ENTRIES``, the
    least recently used key goes.

    Purpose: ``ArtifactEvaluations.status_json`` reads an entry before it reads an evaluation's rollouts, and adds
    one after it computed the progress of an ended evaluation.
    """

    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[str, str, float], dict[str, JsonValue] | None] = OrderedDict()
        self.lock = threading.Lock()

    def read(self, scenario: str, stored: StoredEvaluation) -> tuple[bool, dict[str, JsonValue] | None]:
        if stored.finished_at is None:
            return False, None
        key = (scenario, stored.evaluation_id, stored.finished_at)
        with self.lock:
            if key not in self.entries:
                return False, None
            self.entries.move_to_end(key)
            return True, self.entries[key]

    def add(
        self, scenario: str, stored: StoredEvaluation, items: Sequence[WorkItem], progress: dict[str, JsonValue] | None
    ) -> None:
        # A cancel stores the ended evaluation before it ends the rollouts: a reader in between keeps nothing.
        if stored.finished_at is None or not all(rollout_ended(item) for item in items):
            return
        with self.lock:
            self.entries[(scenario, stored.evaluation_id, stored.finished_at)] = progress
            if len(self.entries) > ENDED_PROGRESS_ENTRIES:
                self.entries.popitem(last=False)


#: The most rollouts whose calls a read of every rollout of an evaluation reads one rollout at a time, while the
#: data store does not know the call totals yet. Above it, the read takes all the calls of the evaluation in one pass.
SINGLE_ROLLOUT_READS = 256


def agent_counts(totals: RolloutCallTotals) -> dict[int, int]:
    """The number of agent calls of each attempt in ``totals``, by attempt, as ``agent_calls_kept`` reads them."""
    return {attempt: found.count for (attempt, caller), found in totals.items() if caller == "agent"}


def evaluation_summary(view: Mapping[str, object]) -> dict[str, object]:
    """``view``, the status of one evaluation (``ArtifactEvaluations.status_json``), as a list of summaries gives it.

    A request can name thousands of tasks, and a result holds a score for each rollout. The summary has neither:
    ``request`` has no ``task_names``, its ``collection`` has no ``benchmarks``, and ``policy_evaluation`` keeps only
    ``harness``. ``tasks_digest`` is the SHA-256 of the compact JSON, with sorted keys, of ``[task_names,
    collection name, collection benchmarks, collection average]``; the last three are null without a collection.
    Two evaluations with the same digest ran the same tasks with the same averaging.
    """
    request = dict(cast(Mapping[str, object], view["request"]))
    collection = cast("Mapping[str, object] | None", request.get("collection"))
    tasks = [
        request.pop("task_names", None),
        collection and collection.get("name"),
        collection and collection.get("benchmarks"),
        collection and collection.get("average"),
    ]
    if collection is not None:
        request["collection"] = {name: value for name, value in collection.items() if name != "benchmarks"}
    policy = cast("Mapping[str, object] | None", view["policy_evaluation"])
    return {
        **view,
        "request": request,
        "policy_evaluation": None if policy is None else {"harness": policy.get("harness")},
        "tasks_digest": hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }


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
    """Accepts, queues and reads the artifact evaluations of a service's scenarios.

    Values: ``dispatcher`` holds the scenarios. ``queue`` is the dispatcher's work queue, which carries the rollouts
    to the evaluation service's workers. ``sources`` reads the harness tree of an artifact item. ``new_artifacts``
    reports the new artifacts that Reef evaluates with each scenario's settings, or is None for no automatic evaluation.
    ``requires_prepared_templates`` is the deployment's ``evaluation.require_prepared_templates``: each new evaluation
    on e2b runs a trial only from its task's prepared templates (``EvaluationRollout.requires_prepared_templates``).
    If ``pin_task_files`` is true, Reef stores the task files digests when it accepts an evaluation.
    ``results`` ends each evaluation as its rollouts end. ``ended_progress`` keeps the progress of ended evaluations
    for ``status_json``.

    Purpose: the evaluation routes call ``start``, ``cancel``, ``retry``, ``resume``, ``get``, ``newest``,
    ``rollouts_json``, ``calls_json``, ``call_json``, ``trajectories_json``, ``exported_rollouts`` and
    ``rollout_trajectories``, and the scenario update route calls ``configure``. ``open`` starts ``results`` and the
    reader of ``new_artifacts``; ``close`` stops them.
    Every method but ``start``, ``cancel``, ``retry``, ``resume``, ``run_again``, ``configure``, ``open`` and
    ``close`` only reads.
    """

    def __init__(
        self,
        dispatcher: Dispatcher,
        *,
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
        self.sources = ArtifactSources.from_setting(()) if sources is None else sources
        self.new_artifacts = new_artifacts
        self.requires_prepared_templates = requires_prepared_templates
        self.pin_task_files = pin_task_files
        self.queue = dispatcher.queue
        self.results = EvaluationResults(dispatcher)
        self.ended_progress = EndedProgress()
        self.ended_summaries: OrderedDict[tuple[str, str, float], dict[str, object]] = OrderedDict()
        self.ended_summaries_lock = threading.Lock()
        self.reader: threading.Thread | None = None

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
        return self.accept(new.scenario, new.artifact_id, settings, state="queued")

    def supports_keyed_start(self, scenario: str) -> bool:
        """Return whether the scenario store can reserve evaluation start IDs."""
        with self.dispatcher.locked_scenario(scenario) as current:
            return isinstance(current.store.evaluations, KeyedEvaluationStore)

    def start(self, scenario: str, body: object) -> StoredEvaluation:
        """Check a client's request ``body`` against ``scenario``, store it, and queue its rollouts.

        Raise ``ValueError`` or ``ReefError`` for a request that the scenario cannot run, ``ScenarioNotFoundError``
        for an unknown scenario, and ``ArtifactNotFoundError`` for an unknown artifact.
        """
        if not isinstance(body, Mapping) or "start_id" not in body:
            artifact_id, settings = request_settings(body)
            return self.accept(scenario, artifact_id, settings, state="running")

        start_id = check_evaluation_start_id(body["start_id"])
        payload = {key: value for key, value in body.items() if key != "start_id"}
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        with self.dispatcher.locked_scenario(scenario) as current:
            evaluations = current.store.evaluations
            if not isinstance(evaluations, KeyedEvaluationStore):
                raise NotImplementedError("the scenario store does not support evaluation start IDs")
            previous = evaluations.read_started(start_id, fingerprint)
            if previous is None:
                artifact_id, settings = request_settings(payload)
                try:
                    stored = self.accept(
                        scenario, artifact_id, settings, state="running", start=(start_id, fingerprint)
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
            cancelled = current.store.evaluations.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time())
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
    ) -> StoredEvaluation | None:
        """Run the failed rollouts of the evaluation ``evaluation_id`` of ``scenario`` once more, and return the
        evaluation, which runs (RFC #1340); None when the scenario has no such evaluation.

        A rollout failed when its own run ended with no score: its work item failed, or it finished with a failed
        score (``rollout_failed``). A rollout that a cancel or a stop of the evaluation ended did not fail
        (``rollout_cancelled``): a retry leaves it, and the rollouts that never started, to ``resume``. After a retry
        of a cancelled or stopped evaluation, the evaluation fails with that error again once the failed rollouts end.

        ``expected_attempts`` optionally maps rollout IDs to their attempt counts when the caller selected them.
        Only those failed attempts run again. Replays leave queued, running, waiting, and later attempts unchanged.
        Each ID must belong to this evaluation. Each count must be a non-negative int and cannot exceed its stored count.
        The mapping must not be empty. These checks precede every change. ``ValueError`` for an ID that is not a
        rollout of this evaluation, a count above the stored count, a count of 0 for a rollout that the queue does not
        hold, a rollout that was never added to the queue, or an ended attempt that did not fail.
        ``RetrySelectionConflictError`` when the queue no longer holds a selected rollout with a count of 1 or more,
        but holds a later rollout of its run: retention deleted it after the caller read it.

        ``EvaluationStateConflictError`` for an unbounded retry with no failed rollout. ``run_again`` gives the rest.
        """
        return self.run_again(
            scenario, evaluation_id, resumes=False, changes=changes, expected_attempts=expected_attempts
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
                self.results.templates(evaluation_id, scenario, payload=False) if request.environment == "e2b" else {}
            )
            ended = stored.state in ("finished", "failed")
            evaluations = current.store.evaluations
            start_store = evaluations if isinstance(evaluations, KeyedEvaluationStore) else None
            first_work_json = (
                start_store.pending_start(evaluation_id)
                if start_store is not None
                and resumes
                and not items
                and not templates
                and (not ended or stored.error == CANCELLED_ERROR)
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
                (not items and not templates and first_work_json is None)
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
                    if rollout_ended(item) and rollout_failed(item) and not rollout_cancelled(item)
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
                    e2b = request.environment == "e2b"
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
                    raise EvaluationStateConflictError(f"evaluation {evaluation_id!r} has no failed rollout")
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
            if resumes:
                for item in items:
                    if item.metadata.get(RETRY_STOP_METADATA):
                        self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_STOP_METADATA, False)
            elif (
                stored.error is not None
                and stored.error.startswith(FAILURE_STOP_PREFIX)
                and len(items) < total
                and not any(rollout_cancelled(item) for item in items)
            ):
                # The prefix scheduler reads the first rollout before admission. A retried rollout must
                # also retain the stop if queue retention removes an older completed item during the retry.
                for item_id in dict.fromkeys(item.id for item in (items[0], *again)):
                    self.queue.write_metadata(EVALUATIONS_QUEUE, item_id, RETRY_STOP_METADATA, total - len(items))
            # An ended evaluation runs before its rollouts change, so the settle that follows each change sees it
            # running.
            reopened = current.store.evaluations.reopen(evaluation_id) if ended else stored
            if start_store is not None and first_work_json is not None:
                self.queue.append(NewWork(**json.loads(first_work_json)))
                start_store.complete_start(evaluation_id)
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
        request = settings.request(artifact_id, component)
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
        start: tuple[str, str] | None = None,
    ) -> StoredEvaluation:
        """Check and store the evaluation of ``artifact_id`` with ``settings``, and add its rollouts to the queue.

        A client's evaluation is stored ``running``; an automatic one ``queued``, until a worker takes one of its
        rollouts. On e2b, the template worker gets the owner that the scenario's record stores.
        """
        with self.dispatcher.locked_scenario(scenario) as current:
            request, _artifact, model, api = self.checked(current, artifact_id, settings)
            owner = self.dispatcher.candidates.task_owner(scenario) if request.environment == "e2b" else None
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
                request.environment,
                cast(dict[str, JsonValue], selection),
                tree,
                request.log_probs,
                owner=owner,
                requires_prepared_templates=self.requires_prepared_templates and request.environment == "e2b",
                task_digest=request.task_digest(index),
            )
            for index, name in enumerate(names)
            for repeat in range(request.rollouts_per_task)
        )
        if start is not None:
            # Store the first work item before workers can take it. A replay or restart can publish it again.
            first = next(planned_rollouts)
            first_work = template_work(first) if request.environment == "e2b" else rollout_work(first)
            with self.dispatcher.locked_scenario(scenario) as current:
                evaluations = current.store.evaluations
                if not isinstance(evaluations, KeyedEvaluationStore):
                    raise NotImplementedError("the scenario store does not support evaluation start IDs")
                stored = evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    start=EvaluationStart(*start, json.dumps(asdict(first_work), ensure_ascii=True)),
                )
                self.queue.append(first_work)
                evaluations.complete_start(evaluation_id)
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
            if request.environment == "e2b"
            else [rollout_work(rollout) for rollout in rollouts[: request.max_concurrent_rollouts]]
        )
        added: list[str] = []
        try:
            for work in initial_work:
                self.queue.append(work)
                added.append(work.id)
            with self.dispatcher.locked_scenario(scenario) as current:
                stored = current.store.evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                )
        except BaseException as exc:
            error = f"the evaluation was not stored: {type(exc).__name__}: {exc}"
            for item_id in added:
                self.queue.cancel(EVALUATIONS_QUEUE, item_id, error)
            raise
        # The workers can end every rollout before the evaluation exists; the results thread then found nothing to
        # end, so end it here.
        self.results.settle(scenario, evaluation_id)
        return stored

    def rollout_page_json(
        self,
        scenario: str,
        evaluation_id: str,
        *,
        offset: int,
        limit: int,
        calls: bool,
        state: str = "all",
        benchmark: str | None = None,
        lowest_first: bool = False,
    ) -> dict[str, object] | None:
        """The requested rollout page. The total counts rollouts in the current filter."""
        stored = self.get(scenario, evaluation_id)
        if stored is None:
            return None
        request = stored.request
        per_task = request.rollouts_per_task
        task_indexes: Sequence[int] = range(len(request.task_names))
        if benchmark is not None:
            benchmarks = request.collection.benchmarks if request.collection is not None else ()
            names = next((set(names) for key, names in benchmarks if key == benchmark), set())
            task_indexes = [index for index, name in enumerate(request.task_names) if name in names]
        items: tuple[WorkItem, ...] | None = None
        means: dict[int, float | None] = {}
        needs_all_items = state != "all" or lowest_first
        include_task_means = needs_all_items or benchmark is not None
        if needs_all_items:
            items = self.results.rollouts(evaluation_id, scenario, payload=False)
        elif include_task_means:
            page_tasks = task_indexes[offset // per_task : (offset + limit - 1) // per_task + 1]
            item_ids = [
                rollout_item_id(evaluation_id, index, repeat) for index in page_tasks for repeat in range(per_task)
            ]
            items = self.rollout_items_by_id(item_ids)
        if include_task_means:
            scores: dict[int, list[RolloutScore]] = {}
            for item in items or ():
                if item.scenario == scenario and item.state == "finished" and not rollout_waits(item):
                    scores.setdefault(item_position(item.id)[1], []).append(rollout_result(item).score)
            means = {index: mean_score(values) for index, values in scores.items()}
        if lowest_first:
            task_indexes = sorted(task_indexes, key=lambda index: (means.get(index) is None, means.get(index) or 0))
        if state == "all":
            total = len(task_indexes) * per_task
            positions = [
                (task_indexes[position // per_task], position % per_task)
                for position in range(offset, min(offset + limit, total))
            ]
            if items is None:
                item_ids = [rollout_item_id(evaluation_id, index, repeat) for index, repeat in positions]
                items = self.rollout_items_by_id(item_ids)
        else:
            selected_tasks = set(task_indexes)
            matching: dict[int, list[int]] = {}
            for item in items or ():
                _, index, repeat = item_position(item.id)
                if index not in selected_tasks or rollout_waits(item):
                    continue
                if (state == "running" and item.state in ("assigned", "running")) or (
                    state == "failed" and rollout_ended(item) and not rollout_cancelled(item) and rollout_failed(item)
                ):
                    matching.setdefault(index, []).append(repeat)
            matching_positions = [(index, repeat) for index in task_indexes for repeat in matching.get(index, ())]
            total = len(matching_positions)
            positions = matching_positions[offset : offset + limit]
        page_ids = {rollout_item_id(evaluation_id, index, repeat) for index, repeat in positions}
        views = self.rollout_views(
            scenario,
            stored,
            [item for item in items or () if item.id in page_ids and item.scenario == scenario],
            positions=positions,
            calls=calls,
        )
        page: dict[str, object] = {"rollouts": views, "total": total, "offset": offset}
        if include_task_means:
            page["task_means"] = {index: means.get(index) for index, _ in positions}
        return page

    def rollouts_json(self, scenario: str, evaluation_id: str, *, calls: bool = True) -> list[dict[str, Any]] | None:
        """The rollouts of one evaluation, in task and repeat order, each as ``{task, task_index, repeat, state,
        attempt_count, started_at, ended_at, score, rewards, error, trial_exception, truncated_calls, calls,
        verifier_calls}``; None when ``scenario`` has no evaluation ``evaluation_id``.

        ``state`` is the rollout's queue state, or ``waiting`` for a rollout that ``max_concurrent_rollouts`` keeps
        out of the queue yet, also one that a retry or a resume runs again (``rollout_waits``). ``started_at`` and
        ``ended_at`` are its work item's times; a rollout that waits to run again has no ``ended_at``, ``score`` or
        ``error``.
        ``score`` is the rollout's ``RolloutScore`` as JSON once it finished, else null; ``rewards`` is every reward
        of its verifier (``verifier_rewards``, RFC #1297), and null when it has none, as for a rollout that finished
        before Reef kept them; ``error`` is the reason of a failed rollout, else null. ``calls`` is the ``EvaluationCallTotals`` of the rollout's kept agent calls as JSON,
        or null when the data store keeps no agent call of it; ``verifier_calls`` is the same for its verifier calls.
        It reads the call totals that the data store keeps (``DataStore.rollout_call_totals``), and the calls of an
        ended rollout whose totals miss agent calls, which it repairs; until the store knows every total, it reads
        the metadata of the calls. With ``calls`` false, the views have no ``calls`` and no ``verifier_calls``, and it
        reads the queue only.
        """
        stored = self.get(scenario, evaluation_id)
        if stored is None:
            return None
        items = self.results.rollouts(evaluation_id, scenario, payload=False)
        return self.rollout_views(scenario, stored, items, calls=calls)

    def rollout_items_by_id(self, item_ids: Sequence[str]) -> tuple[WorkItem, ...]:
        """The rollout items ``item_ids`` that the queue holds, in that order, without their payload
        (``EvaluationResults.rollouts``)."""
        if not item_ids:
            return ()
        return self.queue.read_items(EVALUATIONS_QUEUE, item_ids, payload=False)

    def rollout_views(
        self,
        scenario: str,
        stored: StoredEvaluation,
        items: Sequence[WorkItem],
        *,
        calls: bool,
        positions: Sequence[tuple[int, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Render all rollouts, or the specified positions in their requested order."""
        views: dict[tuple[int, int], dict[str, Any]] = {}
        for item in items:
            # The items can come without their payload, so the ID gives the rollout's task and repeat.
            _, task_index, repeat = item_position(item.id)
            waits = rollout_waits(item)
            result = (
                EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item) if item.state == "finished" and not waits else None
            )
            views[task_index, repeat] = {
                "task": stored.request.task_names[task_index],
                "task_index": task_index,
                "repeat": repeat,
                "state": "waiting" if waits else item.state,
                "attempt_count": item.attempt_count,
                "stopped_attempt_count": item.stopped_attempt_count,
                "deferred_attempt_count": item.deferred_attempt_count,
                "started_at": item.started_at,
                "ended_at": None if waits else item.ended_at,
                "score": None if result is None else result.score.to_json(),
                "rewards": None if result is None or result.rewards is None else dict(result.rewards),
                # A rollout that finished with a failed score keeps its reason in its result. A rollout that
                # waits for a retry shows no result of its last attempt.
                "error": None if waits else (item.error if result is None else result.error),
                "trial_exception": None if result is None else result.trial_exception,
                "truncated_calls": None if result is None else result.truncated_calls,
            }
        request = stored.request
        ordered: Iterator[tuple[int, int]]
        if positions is None:
            ordered = (
                divmod(position, request.rollouts_per_task)
                for position in range(len(request.task_names) * request.rollouts_per_task)
            )
        else:
            ordered = iter(positions)
        listed = [
            views.get((index, repeat))
            or {
                "task": request.task_names[index],
                "task_index": index,
                "repeat": repeat,
                "state": "waiting",
                "attempt_count": 0,
                "stopped_attempt_count": 0,
                "deferred_attempt_count": 0,
                "started_at": None,
                "ended_at": None,
                "score": None,
                "rewards": None,
                "error": None,
                "trial_exception": None,
                "truncated_calls": None,
            }
            for index, repeat in ordered
        ]
        if not calls:
            return listed
        evaluation_id = stored.evaluation_id
        by_position = {item_position(item.id)[1:]: item for item in items}
        place = self.call_store(scenario)
        wanted = None if positions is None else [(view["task_index"], view["repeat"]) for view in listed]
        kept = None if place is None else place[0].rollout_call_totals(place[1], scenario, evaluation_id, wanted)
        if kept is None:
            kept = self.added_up_calls(scenario, stored, listed, by_position, every_rollout=positions is None)
        elif place is not None:
            for view in listed:
                position = (view["task_index"], view["repeat"])
                queued = by_position.get(position)
                if (
                    queued is None
                    or not rollout_ended(queued)
                    or agent_calls_kept(queued, agent_counts(kept.get(position, {})))
                ):
                    continue
                # An ended rollout whose totals miss agent calls: an older writer kept them without totals.
                summed = sum_evaluation_calls(
                    item.metadata
                    for item in evaluation_call_items(*place, scenario, evaluation_id, content=False, rollout=position)
                )
                totals = summed.get((scenario, evaluation_id, *position), {})
                kept[position] = totals
                if agent_calls_kept(queued, agent_counts(totals)):
                    place[0].write_rollout_call_totals(place[1], scenario, evaluation_id, position, totals)
        fields: tuple[tuple[Caller, str], ...] = (("agent", "calls"), ("verifier", "verifier_calls"))
        for view in listed:
            of_rollout = kept.get((view["task_index"], view["repeat"]), {})
            for caller, field in fields:
                parts = [found for (_, of_caller), found in of_rollout.items() if of_caller == caller]
                view[field] = (
                    None
                    if not parts
                    else EvaluationCallTotals(
                        sum(part.count for part in parts),
                        sum(part.failed for part in parts),
                        sum(part.prompt_tokens for part in parts),
                        sum(part.completion_tokens for part in parts),
                    ).to_json()
                )
        return listed

    def added_up_calls(
        self,
        scenario: str,
        stored: StoredEvaluation,
        listed: Sequence[Mapping[str, Any]],
        by_position: Mapping[tuple[int, int], WorkItem],
        *,
        every_rollout: bool,
    ) -> dict[tuple[int, int], RolloutCallTotals]:
        """The ``RolloutCallTotals`` of the rollouts ``listed`` of ``stored``, from their kept calls, while the data
        store does not know the call totals yet. A rollout that no worker took has no call, so it is not read. With
        ``every_rollout`` and more than ``SINGLE_ROLLOUT_READS`` rollouts to read, one pass reads all the calls of
        the evaluation."""
        place = self.call_store(scenario)
        unread: list[tuple[int, int]] = []
        for view in listed:
            position = (view["task_index"], view["repeat"])
            queued = by_position.get(position)
            # An ended evaluation can outlive its items, and keeps their calls.
            if not (queued.attempt_count == 0 if queued is not None else stored.finished_at is None):
                unread.append(position)
        if place is None or not unread:
            return {}
        evaluation_id = stored.evaluation_id
        kept: Iterator[StoredItem]
        if every_rollout and len(unread) > SINGLE_ROLLOUT_READS:
            kept = evaluation_call_items(*place, scenario, evaluation_id, content=False)
        else:
            kept = (
                call_item
                for position in unread
                for call_item in evaluation_call_items(
                    *place, scenario, evaluation_id, content=False, rollout=position
                )
            )
        summed = sum_evaluation_calls(item.metadata for item in kept)
        return {
            position: summed[(scenario, evaluation_id, *position)]
            for position in unread
            if (scenario, evaluation_id, *position) in summed
        }

    def call_store(self, scenario: str) -> tuple[DataStore, str] | None:
        """The data store that keeps the evaluation calls of ``scenario``, and the scenario's owner; None for a
        deployment without a data store, or for an unknown scenario."""
        owner = self.dispatcher.scenario_owner(scenario)
        data = self.dispatcher.data_store
        return None if data is None or owner is None else (data, owner)

    def rollout_calls_kept(self, scenario: str, evaluation_id: str, item: WorkItem, now: float) -> bool:
        """Whether a reader of the ended rollout item ``item`` of evaluation ``evaluation_id`` can take its kept calls
        as complete at the time ``now``: the store keeps each agent call that its attempts counted
        (``agent_calls_kept``), or ``CALLS_SETTLE_SECONDS`` passed since the item ended. A call that is missing then
        is lost, for example when its process was killed before the store kept it; the reader goes on without it.
        An item that has not ended is not complete."""
        if item.ended_at is None:
            return False
        if now - item.ended_at >= CALLS_SETTLE_SECONDS:
            return True
        task_index, repeat = item_position(item.id)[1:]
        kept = Counter(
            int(call.metadata["origin"]["evaluation"]["attempt"])
            for call in self.rollout_items(scenario, evaluation_id, task_index, repeat, "agent")
        )
        return agent_calls_kept(item, kept)

    def rollout_items(
        self, scenario: str, evaluation_id: str, task_index: int, repeat: int, caller: Caller
    ) -> list[StoredItem]:
        """The items of the kept calls of ``caller`` of rollout ``(task_index, repeat)`` of one evaluation, without
        their content, in attempt and then index order. It reads the calls of this rollout only."""
        place = self.call_store(scenario)
        kept = (
            ()
            if place is None
            else evaluation_call_items(*place, scenario, evaluation_id, content=False, rollout=(task_index, repeat))
        )
        found = [item for item in kept if evaluation_call_summary(item).caller == caller]
        return sorted(
            found,
            key=lambda item: (
                item.metadata["origin"]["evaluation"]["attempt"],
                item.metadata["origin"]["evaluation"]["index"],
            ),
        )

    def rollout_calls(
        self,
        scenario: str,
        evaluation_id: str,
        task_index: int,
        repeat: int,
        caller: Caller = "agent",
        *,
        attempt: int | None = None,
    ) -> Sequence[EvaluationCall]:
        """The kept calls of ``caller`` of rollout ``(task_index, repeat)`` of one evaluation, of ``attempt`` only when
        it is given, in attempt and then index order. The content of a call is read when the sequence gives it
        (``StoredCalls``)."""
        place = self.call_store(scenario)
        items = self.rollout_items(scenario, evaluation_id, task_index, repeat, caller)
        if attempt is not None:
            items = [item for item in items if evaluation_call_summary(item).attempt == attempt]
        if place is None or not items:
            return ()
        data, owner = place
        return StoredCalls(data, owner, tuple(items))

    def calls_json(
        self, scenario: str, evaluation_id: str, task_index: int, repeat: int, caller: Caller = "agent"
    ) -> list[dict[str, JsonValue]] | None:
        """The summaries of the kept calls of ``caller`` of rollout ``(task_index, repeat)`` of one evaluation as JSON,
        in attempt and then index order; None when ``scenario`` has no evaluation ``evaluation_id``. It reads no
        content."""
        if self.get(scenario, evaluation_id) is None:
            return None
        items = self.rollout_items(scenario, evaluation_id, task_index, repeat, caller)
        return [evaluation_call_summary(item).to_json() for item in items]

    def call_json(
        self,
        scenario: str,
        evaluation_id: str,
        task_index: int,
        repeat: int,
        attempt: int,
        index: int,
        caller: Caller = "agent",
    ) -> dict[str, JsonValue] | None:
        """The kept call with the key ``(task_index, repeat, attempt, caller, index)`` of one evaluation as JSON, with
        its bodies; None when ``scenario`` has no such evaluation or call. It reads the call's item by its ID."""
        place = self.call_store(scenario)
        if place is None or self.get(scenario, evaluation_id) is None:
            return None
        data, owner = place
        record_id = evaluation_call_id(evaluation_id, task_index, repeat, attempt, index, caller)
        item = data.read(owner, f"{scenario}/{record_id}")
        if item is None or item.kind != "record" or record_source(item.metadata) != "evaluation":
            return None
        return stored_evaluation_call(item).to_json()

    def trajectories_json(
        self, scenario: str, evaluation_id: str, task_index: int, repeat: int, caller: Caller = "agent"
    ) -> list[dict[str, Any]] | None:
        """The trajectories of ``caller`` of each attempt of rollout ``(task_index, repeat)`` of one evaluation, in
        attempt order; None when ``scenario`` has no evaluation ``evaluation_id``. A rollout that the queue does not
        hold has none. The agent's trajectories are stitched from its calls (``attempt_trajectories``). In each
        attempt, the verifier's trajectories are the files that it wrote (``verifier_trajectory``), in name order, and
        then the trajectories stitched from its calls."""
        if self.get(scenario, evaluation_id) is None:
            return None
        item = self.queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, task_index, repeat))
        if item is None:
            return []
        if caller == "agent":
            return self.rollout_trajectories(scenario, evaluation_id, item, every_attempt=True)
        rollout = rollout_of(item)
        place = self.call_store(scenario)
        written = sorted(
            (
                found
                for found in (
                    () if place is None else evaluation_trajectory_items(*place, scenario, evaluation_id, content=True)
                )
                if (found.metadata["evaluation"]["task_index"], found.metadata["evaluation"]["repeat"])
                == (task_index, repeat)
            ),
            key=lambda found: (found.metadata["evaluation"]["attempt"], found.metadata["evaluation"]["index"]),
        )
        calls = self.rollout_calls(scenario, evaluation_id, task_index, repeat, "verifier")
        stitched = attempt_trajectories(scenario, evaluation_id, item, calls, "verifier")
        views = [verifier_trajectory(found, rollout) for found in written] + stitched
        # A stable sort keeps the files of an attempt before its stitched trajectories.
        return sorted(views, key=lambda view: view["extra"]["reef"]["evaluation"]["attempt"])

    def exported_rollouts(self, scenario: str, evaluation_id: str) -> tuple[WorkItem, ...] | None:
        """The rollout items of one evaluation, in task and repeat order, for an export of its trajectories; None when
        ``scenario`` has no evaluation ``evaluation_id``."""
        if self.get(scenario, evaluation_id) is None:
            return None
        return self.results.rollouts(evaluation_id, scenario)

    def rollout_trajectories(
        self,
        scenario: str,
        evaluation_id: str,
        item: WorkItem,
        *,
        every_attempt: bool,
        include_records: bool = True,
    ) -> list[dict[str, Any]]:
        """Return the trajectories from ``iter_rollout_trajectories`` as a list."""
        return list(
            self.iter_rollout_trajectories(
                scenario, evaluation_id, item, every_attempt=every_attempt, include_records=include_records
            )
        )

    def iter_rollout_trajectories(
        self,
        scenario: str,
        evaluation_id: str,
        item: WorkItem,
        *,
        every_attempt: bool,
        include_records: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield one conversation at a time, in the order defined by ``attempt_trajectories``.

        Set ``every_attempt=True`` to include earlier attempts. Otherwise, read only the last attempt.
        Set ``include_records=False`` to omit ``extra.reef.records``.
        """
        rollout = rollout_of(item)
        attempt = None if every_attempt else item.attempt_count
        calls = self.rollout_calls(scenario, evaluation_id, rollout.task_index, rollout.repeat, attempt=attempt)
        return iter_attempt_trajectories(scenario, evaluation_id, item, calls, include_records=include_records)

    def get(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None:
        """The evaluation ``evaluation_id`` of ``scenario``, or None."""
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            return current.store.evaluations.read(evaluation_id)

    def status_json(
        self,
        scenario: str,
        evaluations: Sequence[StoredEvaluation],
        *,
        score_levels: bool = False,
        include_task_digests: bool = False,
    ) -> list[dict[str, object]]:
        """Each of ``evaluations`` as the status routes answer it: ``StoredEvaluation.to_json`` and its
        ``progress`` (``evaluation_progress``), null when the queue holds none of its rollouts. It reads the rollouts
        of these evaluations only, not those of the scenario's other evaluations, and not those of an ended
        evaluation whose progress, or lack of rollouts, ``ended_progress`` or the evaluation store keeps
        (``EvaluationStore.keep_ended_progress``). ``include_task_digests`` passes to ``StoredEvaluation.to_json``:
        when it is true, the request of each evaluation that pinned its task files has ``task_digests``."""
        now = time.time()
        views: list[dict[str, object]] = []
        # The evaluation's end keeps its progress in the store (``EvaluationResults.keep_progress``), so a new process
        # does not read its rollouts again. An evaluation that ended before Reef kept the progress has none: the
        # first list computes it and keeps it.
        unread = [
            stored.evaluation_id
            for stored in evaluations
            if stored.finished_at is not None and not self.ended_progress.read(scenario, stored)[0]
        ]
        stored_progress: dict[str, dict[str, JsonValue] | None] = {}
        if unread:
            with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
                store = current.store.evaluations
                stored_progress = store.ended_progress(unread)
        for stored in evaluations:
            kept, progress = self.ended_progress.read(scenario, stored)
            if not kept and stored.evaluation_id in stored_progress:
                progress = stored_progress[stored.evaluation_id]
                if progress is not None and "trial_end_known" not in progress:
                    # Progress that an older Reef kept has no trial-end counts: none of its rollouts has a known end.
                    unknown: dict[str, JsonValue] = {"trial_end_known": 0, "timed_out": 0, "truncated": 0}
                    progress = {
                        **unknown,
                        **progress,
                        "benchmarks": [
                            {**unknown, **cast(dict[str, JsonValue], row)}
                            for row in cast(list[JsonValue], progress["benchmarks"])
                        ],
                    }
                collection = stored.request.collection
                if progress is not None and collection is not None and collection.average == "benchmark":
                    # Older progress averaged only the benchmarks with scores. Their separate means survived retention.
                    benchmarks = cast(list[dict[str, JsonValue]], progress["benchmarks"])
                    progress = {
                        **progress,
                        "mean_score": mean_benchmark_score(
                            cast(float | None, row["mean_score"]) for row in benchmarks
                        ),
                    }
                self.ended_progress.add(scenario, stored, (), progress)
            elif not kept:
                items = self.results.rollouts(stored.evaluation_id, scenario, payload=False)
                progress = evaluation_progress(stored, items, now) if items else None
                self.ended_progress.add(scenario, stored, items, progress)
                if stored.finished_at is not None and self.ended_progress.read(scenario, stored)[0]:
                    store.keep_ended_progress(stored.evaluation_id, stored.finished_at, progress)
            if progress is not None and not score_levels:
                benchmarks = cast(list[dict[str, JsonValue]], progress["benchmarks"])
                progress = {key: value for key, value in progress.items() if key != "score_levels"}
                progress["benchmarks"] = [
                    {key: value for key, value in benchmark.items() if key != "score_levels"}
                    for benchmark in benchmarks
                ]
            views.append({**stored.to_json(include_task_digests=include_task_digests), "progress": progress})
        return views

    def summaries_json(self, scenario: str, *, limit: int = 50) -> list[dict[str, object]]:
        """At most ``limit`` evaluations of ``scenario``, newest first, each as its ``evaluation_summary`` with its
        ``progress`` and its ``start_id``: the ID of the start that made it, null for a start without an ID.

        The summary of an ended evaluation does not change until a retry or a resume gives it a new
        ``finished_at``. ``ended_summaries`` keeps it under ``(scenario, evaluation_id, finished_at)``, once
        ``ended_progress`` keeps its progress, for at most ``ENDED_PROGRESS_ENTRIES`` evaluations in the order of
        their last use. So a list reads and parses the request and the result of an ended evaluation once.
        """
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            store = current.store.evaluations
            ends = store.newest_ends(limit=limit)
            with self.ended_summaries_lock:
                kept = {
                    evaluation_id: self.ended_summaries[key]
                    for evaluation_id, finished_at in ends
                    if finished_at is not None
                    and (key := (scenario, evaluation_id, finished_at)) in self.ended_summaries
                }
                for evaluation_id, finished_at in ends:
                    if evaluation_id in kept:
                        self.ended_summaries.move_to_end((scenario, evaluation_id, cast(float, finished_at)))
            read = store.read_for_list([evaluation_id for evaluation_id, _ in ends if evaluation_id not in kept])
            listed = [evaluation_id for evaluation_id, _ in ends]
            start_ids = store.start_ids(listed) if isinstance(store, KeyedEvaluationStore) else {}
        for stored, view in zip(read, self.status_json(scenario, read), strict=True):
            summary = kept[stored.evaluation_id] = evaluation_summary(view)
            if stored.finished_at is not None and self.ended_progress.read(scenario, stored)[0]:
                with self.ended_summaries_lock:
                    self.ended_summaries[(scenario, stored.evaluation_id, stored.finished_at)] = summary
                    if len(self.ended_summaries) > ENDED_PROGRESS_ENTRIES:
                        self.ended_summaries.popitem(last=False)
        # An evaluation that was deleted between the two reads is not listed.
        return [
            {**kept[evaluation_id], "start_id": start_ids.get(evaluation_id)}
            for evaluation_id in listed
            if evaluation_id in kept
        ]

    def newest(self, scenario: str, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations of ``scenario``, newest first."""
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            return current.store.evaluations.newest(limit=limit)

    def newest_for_list(self, scenario: str, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations of ``scenario`` for an HTTP list, newest first."""
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            return current.store.evaluations.newest_for_list(limit=limit)


__all__ = [
    "CALLS_SETTLE_SECONDS",
    "QUEUE_OWNER",
    "ArtifactEvaluations",
    "NewArtifact",
    "NewArtifacts",
]
