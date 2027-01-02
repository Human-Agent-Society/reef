"""Storage contract for the artifact evaluations that clients ask a scenario for.

A client asks Reef to evaluate one artifact of a scenario
(``POST /reef/scenarios/{scenario}/evaluations``), or Reef evaluates each new
artifact with the scenario's settings. The evaluation store keeps each request,
its state and its result, so a client reads them after the evaluation ends and
after a restart. Reef does not resume an evaluation that was queued or running
when its service stopped: a later read reports it failed. A client can run the
rollouts of an ended evaluation that have no score again; the evaluation then
runs and ends again (``reopen``). Archiving the
scenario retires its evaluations with its records.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, get_args

from reef.core.errors import ResourceConflictError
from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.protocol.base import JsonValue

#: The state of an evaluation: it waits for its turn, it runs, it finished with a result, or it failed with an error.
EvaluationState = Literal["queued", "running", "finished", "failed"]
EVALUATION_STATES: tuple[EvaluationState, ...] = ("queued", "running", "finished", "failed")
#: Why Reef stopped an evaluation: a client cancelled it, too many of its rollouts failed, the service that held it
#: stopped, or the queue no longer keeps its rollouts. The reason decides what a retry or a resume does; the error
#: text is for people.
EvaluationStopReason = Literal["cancelled", "failure_stop", "decided_stop", "service_stopped", "rollouts_lost"]
EVALUATION_STOP_REASONS: tuple[EvaluationStopReason, ...] = get_args(EvaluationStopReason)


#: The start of the ``trainer`` of an evaluation that a script of a recipe round started.
ROUND_TRAINER_PREFIX = "round/"


class EvaluationStateConflictError(ResourceConflictError):
    """An evaluation is not in the state that a change of state needs, or does not exist.

    Its code is ``evaluation_state_conflict``.
    """

    code = "evaluation_state_conflict"


class EvaluationStartConflictError(ResourceConflictError):
    """A start ID is already in use, or its evaluation has a different request.

    Its code is ``evaluation_start_conflict``.
    """

    code = "evaluation_start_conflict"


@dataclass(frozen=True)
class EvaluationStart:
    """The start ID, request fingerprint and saved admission data of one evaluation.

    The ID is a non-blank client string of at most 256 characters. It contains no NUL or surrogate code point.
    The fingerprint is a 64-digit lowercase SHA-256 hex string.
    ``first_work_json`` is a non-empty string that this store treats as opaque.
    The evaluation service writes and reads its JSON to complete admission after an interruption.
    """

    start_id: str
    fingerprint: str
    first_work_json: str

    def __post_init__(self) -> None:
        check_evaluation_start_id(self.start_id)
        if (
            not isinstance(self.fingerprint, str)
            or len(self.fingerprint) != 64
            or any(digit not in "0123456789abcdef" for digit in self.fingerprint)
        ):
            raise ValueError("the request fingerprint must be a SHA-256 hex string")
        if not isinstance(self.first_work_json, str) or not self.first_work_json:
            raise ValueError("the saved admission data must be a non-empty string")


@dataclass(frozen=True)
class AcceptedStart:
    """The evaluation that a start ID names, and whether ``complete_start`` has yet to settle its first work item.

    ``pending`` does not say what the queue holds. Control can stop between the append and ``complete_start``, and it
    also completes an expired start without an append. The state of the evaluation gives the outcome.
    """

    start_id: str
    evaluation_id: str
    pending: bool

    def to_json(self) -> dict[str, JsonValue]:
        return {"start_id": self.start_id, "evaluation_id": self.evaluation_id, "pending": self.pending}


def check_evaluation_start_id(start_id: object) -> str:
    """Return a valid evaluation start ID or raise ValueError."""
    if (
        not isinstance(start_id, str)
        or not start_id.strip()
        or len(start_id) > 256
        or any(char == "\0" or 0xD800 <= ord(char) <= 0xDFFF for char in start_id)
    ):
        raise ValueError("start_id must be a non-empty string of at most 256 characters without NUL or surrogates")
    return start_id


@dataclass(frozen=True)
class EvaluationRecipeCall:
    """The call of a recipe that started an evaluation.

    Values: a script of a recipe round (RFC #2370) makes the call (``of_round``). ``trainer`` is then
    ``ROUND_TRAINER_PREFIX`` and the component that the recipe trains, and ``call_id`` names the run, the script and its
    key. A stored call of an earlier Reef has another ``trainer``: a component name, or ``""`` for the only trainer of
    a scenario. No component name has a ``/``, so no such call looks like one of a round. ``call_id`` is non-empty.

    Purpose: control gives it to the store when it starts an evaluation for a recipe, and the evaluation routes give it
    as ``recipe_call``, so a reader tells a recipe's evaluation from a client's.
    """

    trainer: str
    call_id: str

    @classmethod
    def of_round(cls, target: str, run_id: str, script: str, key: str) -> EvaluationRecipeCall:
        """The call of ``script``, ``src`` or ``tests``, with ``key`` in the recipe run ``run_id``, whose recipe trains
        ``target``. Another run, script or key gives another ``call_id``."""
        return cls(f"{ROUND_TRAINER_PREFIX}{target}", f"round:{run_id}:evaluate:{script}:{key}")

    @property
    def from_round(self) -> bool:
        """Whether a script of a recipe round made the call. Only the round's decision activates an artifact, so
        control does not ask the scenario's activation rule about its evaluation."""
        return self.trainer.startswith(ROUND_TRAINER_PREFIX)

    def __post_init__(self) -> None:
        if not isinstance(self.trainer, str):
            raise TypeError("a recipe call's trainer is a string")
        if not isinstance(self.call_id, str) or not self.call_id:
            raise ValueError("a recipe call's call_id is a non-empty string")

    def to_json(self) -> dict[str, str]:
        return {"trainer": self.trainer, "call_id": self.call_id}


@dataclass(frozen=True)
class StoredEvaluation:
    """One artifact evaluation in an evaluation store.

    Values: ``evaluation_id`` and ``owner`` are non-empty strings: ``owner``
    names the service instance that runs the evaluation. ``request`` is the
    ``ArtifactEvaluationRequest``. ``created_at`` is a finite time in seconds,
    and ``finished_at`` is None exactly when ``state`` is ``queued`` or
    ``running``, else a finite time not before ``created_at``. ``result`` is set exactly when
    ``state`` is ``finished``, and ``error``, a non-empty string, exactly when
    ``state`` is ``failed``. ``stop_reason`` is None unless ``state`` is
    ``failed``; then it is a name of ``EVALUATION_STOP_REASONS`` when Reef
    stopped the evaluation for that reason, and None for any other failure
    and for an evaluation that an older Reef stored. ``recipe_call`` is the
    call of the recipe that started the evaluation, or None for an evaluation
    that a client or the scenario's automatic evaluation started.
    ``served_artifact_id`` is the artifact whose weights the scenario served at
    the start, for an evaluation that calls the served model; None for every
    other one, for a model without weights in the scenario, such as a
    provider's, and for an evaluation that an older Reef stored. ``labels``
    maps strings to strings, sorted by name: what the caller of the start gave,
    empty when it gave nothing. They never change. Reef stores and returns them
    and reads no name or value. Nobody checked that a label is true.

    Purpose: an ``EvaluationStore`` makes it; the evaluation service reads it
    and answers the evaluation routes with ``to_json``.
    """

    evaluation_id: str
    owner: str
    request: ArtifactEvaluationRequest
    state: EvaluationState
    created_at: float
    finished_at: float | None = None
    result: PolicyEvaluation | None = None
    error: str | None = None
    recipe_call: EvaluationRecipeCall | None = None
    stop_reason: str | None = None
    served_artifact_id: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.labels, Mapping) or not all(
            isinstance(name, str) and isinstance(value, str) for name, value in self.labels.items()
        ):
            raise TypeError("a stored evaluation's labels map strings to strings")
        object.__setattr__(self, "labels", MappingProxyType(dict(sorted(self.labels.items()))))
        if not isinstance(self.evaluation_id, str) or not self.evaluation_id:
            raise ValueError("a stored evaluation needs a non-empty evaluation_id")
        if not isinstance(self.owner, str) or not self.owner:
            raise ValueError("a stored evaluation needs a non-empty owner")
        if not isinstance(self.request, ArtifactEvaluationRequest):
            raise TypeError("a stored evaluation's request is an ArtifactEvaluationRequest")
        if self.state not in EVALUATION_STATES:
            raise ValueError(f"a stored evaluation's state is one of {EVALUATION_STATES}, not {self.state!r}")
        if not math.isfinite(self.created_at):
            raise ValueError("a stored evaluation's created_at is a finite time")
        if (self.finished_at is None) != (self.state in ("queued", "running")):
            raise ValueError("a stored evaluation has finished_at exactly when it has ended")
        if self.finished_at is not None and (
            not math.isfinite(self.finished_at) or self.finished_at < self.created_at
        ):
            raise ValueError("a stored evaluation's finished_at is a finite time not before created_at")
        if (self.result is not None) != (self.state == "finished"):
            raise ValueError("a stored evaluation has a result exactly when it finished")
        if self.result is not None and not isinstance(self.result, PolicyEvaluation):
            raise TypeError("a stored evaluation's result is a PolicyEvaluation")
        if (self.error is not None) != (self.state == "failed"):
            raise ValueError("a stored evaluation has an error exactly when it failed")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise ValueError("a stored evaluation's error is a non-empty string")
        if self.recipe_call is not None and not isinstance(self.recipe_call, EvaluationRecipeCall):
            raise TypeError("a stored evaluation's recipe_call is an EvaluationRecipeCall")
        if self.stop_reason is not None and (
            self.state != "failed" or self.stop_reason not in EVALUATION_STOP_REASONS
        ):
            raise ValueError(
                f"a stored evaluation's stop_reason is one of {EVALUATION_STOP_REASONS}, and only when it failed"
            )
        if self.served_artifact_id is not None and (
            not isinstance(self.served_artifact_id, str) or not self.served_artifact_id or self.request.model is None
        ):
            raise ValueError(
                "a stored evaluation's served_artifact_id is a non-empty string, and only when it calls the served model"
            )

    @property
    def model_artifact_id(self) -> str | None:
        """The artifact whose weights answer the model calls: the evaluated model artifact, or
        ``served_artifact_id``."""
        if self.request.harness is not None and self.request.artifact_id is not None:
            return self.request.artifact_id
        return self.served_artifact_id

    @property
    def mean_score(self) -> float | None:
        """The result's mean score by the request's weighting, or None without a score."""
        if self.result is None:
            return None
        if self.request.collection is None:
            return self.result.mean_score
        return self.request.collection.mean_score(self.result.scores)

    def to_json(self, *, include_task_digests: bool = False) -> dict[str, object]:
        """The evaluation as an evaluation route answers it: the request, the state, and the result or error.

        ``mean_score`` and ``benchmark_scores`` follow the request's collection (``EvaluationCollection``). Without
        a collection, ``mean_score`` is the mean of every rollout and ``benchmark_scores`` is empty. The answer has
        no ``served_artifact_id``.

        By default, ``request`` has no ``task_digests``. When ``include_task_digests`` is true and the evaluation
        pinned its task files, ``request.task_digests`` is the list of accepted task-file digests: entry ``i`` is the
        digest of ``request.task_names[i]``. An evaluation that did not pin its task files has no ``task_digests``.
        """
        collection = self.request.collection
        return {
            "evaluation_id": self.evaluation_id,
            "state": self.state,
            "request": self.request.to_json(include_task_digests=include_task_digests),
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "policy_evaluation": None if self.result is None else self.result.to_json(),
            "mean_score": self.mean_score,
            "benchmark_scores": (
                [] if self.result is None or collection is None else collection.benchmark_scores(self.result.scores)
            ),
            "error": self.error,
            "stop_reason": self.stop_reason,
            "recipe_call": None if self.recipe_call is None else self.recipe_call.to_json(),
            "labels": dict(self.labels),
        }


@dataclass(frozen=True)
class EvaluationPosition:
    """The place of an evaluation in the lists, which are newest first: by ``created_at``, then by ``evaluation_id`` in
    code point order. Both never change, and Reef makes each ID as a random UUID, so no two evaluations share a place.

    Values: ``created_at`` is a finite time in seconds, and ``evaluation_id`` a non-empty string.
    Purpose: a list reads the next page with the position of its last evaluation.
    """

    created_at: float
    evaluation_id: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.created_at) or not self.evaluation_id:
            raise ValueError("the position of an evaluation is a finite time and a non-empty ID")


@dataclass(frozen=True)
class EvaluationKey:
    """What a list reads of an evaluation before it reads the request and the result, which can be large.

    Values: ``position`` is its place in the lists, and ``finished_at`` as in ``StoredEvaluation``.
    Purpose: ``EvaluationStore.newest_keys`` gives it. A reader that kept the summary of this end reads no more.
    """

    position: EvaluationPosition
    finished_at: float | None

    @property
    def evaluation_id(self) -> str:
        return self.position.evaluation_id


class EvaluationStore(ABC):
    """The artifact evaluations of one scenario.

    Values: the state of a store is a finite set of stored evaluations with
    distinct IDs. An evaluation is created ``queued`` or ``running``; a queued
    one starts running once (``begin``). It ends as ``finished`` from
    ``running``, or as ``failed`` from either. An ended evaluation does not
    change until ``reopen`` makes it ``running`` again, after which it ends
    again.

    Purpose: the evaluation service creates an evaluation when it accepts a
    request (``create``), starts a queued one when a run is free (``begin``),
    ends it when its rollouts end (``finish``, ``fail``), runs an ended one
    again when a client retries its rollouts (``reopen``), changes how many of
    its rollouts run at once when a client runs them again (``limit_rollouts``), and reads the store
    for the evaluation routes (``read``, ``newest``).
    """

    @abstractmethod
    def create(
        self,
        *,
        evaluation_id: str,
        owner: str,
        request: ArtifactEvaluationRequest,
        created_at: float,
        state: Literal["queued", "running"] = "running",
        recipe_call: EvaluationRecipeCall | None = None,
        served_artifact_id: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> StoredEvaluation:
        """Save a new evaluation in ``state``, started by ``recipe_call`` or by a client (None), and return it.
        ``served_artifact_id`` is as in ``StoredEvaluation``. ``labels`` are labels that ``check_labels``
        returned, or None for no label; they are saved in the same transaction.
        Raise ValueError for a duplicate evaluation ID."""

    @abstractmethod
    def begin(self, evaluation_id: str) -> StoredEvaluation:
        """Start a queued evaluation and return it, ``running``; ``EvaluationStateConflictError`` for any other."""

    @abstractmethod
    def finish(
        self,
        evaluation_id: str,
        *,
        result: PolicyEvaluation,
        finished_at: float,
        activation_pending: bool = False,
    ) -> StoredEvaluation:
        """End a running evaluation with ``result`` and return it; ``EvaluationStateConflictError`` for any other.
        When ``activation_pending`` is True, record the pending activation marker in the same transaction."""

    @abstractmethod
    def fail(
        self, evaluation_id: str, *, error: str, finished_at: float, stop_reason: str | None = None
    ) -> StoredEvaluation:
        """End a queued or running evaluation with ``error`` (cleaned with ``failure_text``) and return it;
        ``EvaluationStateConflictError`` for any
        other. ``stop_reason`` is a name of ``EVALUATION_STOP_REASONS`` when Reef stopped the evaluation for that
        reason, else None; ``ValueError`` for any other value."""

    @abstractmethod
    def reopen(self, evaluation_id: str) -> StoredEvaluation:
        """Make a finished or failed evaluation ``running`` again and return it, without its result, its error, its
        stop reason and its ``finished_at``; ``EvaluationStateConflictError`` for any other."""

    @abstractmethod
    def limit_rollouts(self, evaluation_id: str, max_concurrent_rollouts: int | None) -> StoredEvaluation:
        """Store ``max_concurrent_rollouts`` as the most rollouts of the evaluation that run at once, and return the
        evaluation; ``EvaluationStateConflictError`` when the store holds no such evaluation, and ``ValueError`` for
        a value that ``ArtifactEvaluationRequest`` refuses. The rest of the evaluation stays as it is."""

    @abstractmethod
    def read(self, evaluation_id: str) -> StoredEvaluation | None:
        """The evaluation ``evaluation_id``, or None when the store holds none."""

    @abstractmethod
    def newest(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations, newest ``created_at`` first; ``ValueError`` unless ``limit`` is positive."""

    def newest_for_list(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations for a list. Stores may leave task digests out of these requests."""
        return self.newest(limit=limit)

    def newest_keys(
        self, *, limit: int = 50, state: EvaluationState | None = None, before: EvaluationPosition | None = None
    ) -> tuple[EvaluationKey, ...]:
        """The keys of at most ``limit`` evaluations in the order of ``EvaluationPosition``, newest first: those in
        ``state`` and after ``before`` in the list, when they are given. ``ValueError`` unless ``limit`` is positive.

        SQL stores override this to read the keys alone; the default reads the evaluations, more of them until the page
        is complete.
        """
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        window = limit
        while True:
            read = self.newest_for_list(limit=window)
            keys = newest_first(
                EvaluationKey(EvaluationPosition(stored.created_at, stored.evaluation_id), stored.finished_at)
                for stored in read
                if state is None or stored.state == state
            )
            keys = tuple(key for key in keys if before is None or list_order(key.position) < list_order(before))[
                :limit
            ]
            # An evaluation as old as the last one that was read can be missing: ``newest_for_list`` orders by time alone.
            if len(read) < window or (len(keys) == limit and keys[-1].position.created_at > read[-1].created_at):
                return keys
            window *= 2

    def ended_progress(self, evaluation_ids: Sequence[str]) -> dict[str, tuple[float, dict[str, JsonValue] | None]]:
        """Map each requested ID with saved progress to its current finish time and progress.

        Omit missing or reopened evaluations and entries for an earlier finish. A saved None means
        there were no rollouts. Readers must match the returned time to their evaluation snapshot.
        """
        return {}

    def keep_ended_progress(
        self,
        evaluation_id: str,
        finished_at: float,
        progress: Mapping[str, JsonValue] | None,
        *,
        only_if_missing: bool = False,
    ) -> bool:
        """Keep ``progress`` as the progress of the evaluation ``evaluation_id`` that ended at ``finished_at``: None
        for an evaluation without rollouts. Return True if this call saved the value. A store may decline to
        save progress. Reject a missing evaluation or a different finish time. With ``only_if_missing``, preserve
        any value already saved for this end, including None, and return False."""
        return False

    def read_for_list(self, evaluation_ids: Sequence[str]) -> tuple[StoredEvaluation, ...]:
        """The evaluations of ``evaluation_ids`` that the store holds, in any order, as ``newest_for_list`` gives
        them."""
        found = (self.read(evaluation_id) for evaluation_id in evaluation_ids)
        return tuple(stored for stored in found if stored is not None)

    def active(self) -> tuple[StoredEvaluation, ...]:
        """All evaluations whose state is ``queued`` or ``running``, newest ``created_at`` first.

        SQL stores override this without a row limit; the default fallback inspects up to 10,000 recent entries.
        """
        return tuple(stored for stored in self.newest_for_list(limit=10_000) if stored.state in ("queued", "running"))

    def clear_activation_pending(self, evaluation_id: str, finished_at: float | None = None) -> bool:
        """Clear the pending activation marker of ``evaluation_id`` (matching ``finished_at`` when given).
        Return whether a marker was removed."""
        return False

    def pending_activations(self) -> tuple[StoredEvaluation, ...]:
        """Return finished evaluations whose artifact activation is still pending, oldest ``finished_at`` first."""
        return ()


class KeyedEvaluationStore(EvaluationStore):
    """An evaluation store that reserves start IDs and persists pending work atomically.

    Each start ID in this scenario maps to one evaluation ID, its request fingerprint,
    and its pending work until the queue accepts that work.
    A scenario whose store is only an ``EvaluationStore`` takes the requests without a start ID, and refuses a
    request with one (``NotImplementedError``).
    """

    @abstractmethod
    def create(
        self,
        *,
        evaluation_id: str,
        owner: str,
        request: ArtifactEvaluationRequest,
        created_at: float,
        state: Literal["queued", "running"] = "running",
        recipe_call: EvaluationRecipeCall | None = None,
        served_artifact_id: str | None = None,
        labels: Mapping[str, str] | None = None,
        start: EvaluationStart | None = None,
    ) -> StoredEvaluation:
        """Save a new evaluation in ``state``, started by ``recipe_call`` or by a client (None), and return it.
        ``served_artifact_id`` is as in ``StoredEvaluation``. ``labels`` are labels that ``check_labels``
        returned, or None for no label; they are saved in the same transaction.

        With ``start``, reserve its ID and save the first work item in the same transaction.
        Raise ``ValueError`` when the store holds ``evaluation_id``.
        Raise ``EvaluationStartConflictError`` when the start ID is already in use.
        """

    @abstractmethod
    def read_started(self, start_id: str, fingerprint: str) -> tuple[StoredEvaluation, str | None] | None:
        """Read the evaluation and its pending admission data, or return None for an unused start ID.

        Raise ``EvaluationStartConflictError`` if the stored fingerprint differs.
        """

    @abstractmethod
    def find_start(self, start_id: str) -> AcceptedStart | None:
        """Find what ``start_id`` started, or return None for an unused start ID. Compare no fingerprint."""

    @abstractmethod
    def start_ids(self, evaluation_ids: Sequence[str]) -> dict[str, str]:
        """Return the start ID of each of ``evaluation_ids`` that a start with an ID made, by evaluation ID."""

    @abstractmethod
    def pending_starts(self) -> tuple[tuple[str, str], ...]:
        """Return the evaluation ID and saved admission data of each pending start."""

    @abstractmethod
    def pending_start(self, evaluation_id: str) -> str | None:
        """Return the saved admission data of this evaluation's pending start, else None."""

    @abstractmethod
    def complete_start(self, evaluation_id: str) -> None:
        """Clear the pending first work item after the work queue stores it."""


def list_order(position: EvaluationPosition) -> tuple[float, str]:
    """The sort key of ``position``: a later place in a list has a lower one."""
    return position.created_at, position.evaluation_id


def newest_first(keys: Iterable[EvaluationKey]) -> tuple[EvaluationKey, ...]:
    """``keys`` in the order of the lists."""
    return tuple(sorted(keys, key=lambda key: list_order(key.position), reverse=True))


class EvaluationSource(ABC):
    """Read evaluation records and resolve the owner of their stored calls in one deployment.

    Query services use this contract for registered scenarios. Control borrows a loaded session.
    A standalone reader opens and closes a session for each operation. Neither transfers ownership
    of the evaluation store to the caller.
    """

    @abstractmethod
    def evaluation_store(self, scenario: str) -> AbstractContextManager[EvaluationStore]:
        """Expose the scenario's store for the duration of a read. Release the session on every exit."""

    @abstractmethod
    def scenario_owner(self, scenario: str) -> str | None:
        """Return the stored owner or the scenario name by default. Return None for a known missing scenario."""


__all__ = [
    "EVALUATION_STATES",
    "EVALUATION_STOP_REASONS",
    "AcceptedStart",
    "EvaluationKey",
    "EvaluationPosition",
    "EvaluationSource",
    "EvaluationState",
    "EvaluationStateConflictError",
    "EvaluationStopReason",
    "EvaluationStore",
    "KeyedEvaluationStore",
    "StoredEvaluation",
]
