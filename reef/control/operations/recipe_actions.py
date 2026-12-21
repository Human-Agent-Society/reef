"""The actions that the scripts of a recipe round take through the round routes (RFC #2370 §5).

Each action calls the code that Reef uses for the same work outside a recipe:

- ``read_records`` and ``read_record`` read the scenario's records as ``GET /reef/scenarios/{s}/records`` does.
- ``register_set`` writes the trajectories that chosen records end as a trajectory set of the scenario's owner, as
  the scored rollout processor writes the rollouts of an evaluation (``ScoredRolloutProcessor``).
- ``train`` files a training request, as ``POST /reef/train`` does; ``training`` reads where it stands
  (``training_progress``).
- ``resume_when`` and ``finish`` set when the next round opens and whether the run ends (``RoundRecord``).

Every action takes a ``key``. The first result of ``register_set`` and ``train`` stays under the key for the whole
run (``RoundAction``): the same key with the same request answers that result without acting again, also from a
later attempt or round, and with another request answers ``ActionConflictError``. Each call checks that its round
token opens the current round (``open_round``).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from itertools import batched
from typing import Any, ClassVar, Generic, TypeVar

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_rounds import (
    RoundClosedError,
    RoundPermissionError,
    open_round,
    require_phase,
    scenario_runs,
)
from reef.control.recipe.round_store import (
    ActionKind,
    RecipeRun,
    RoundAction,
    RoundResume,
    ScenarioRounds,
    check_reason,
    fingerprint_of,
)
from reef.control.recipe.round_training import round_request_id, train_action_progress
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.trajectory.atif import make_trajectory
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.protocol.base import JsonValue, require_text
from reef.protocol.records import RequestType
from reef.storage.data.items import NewItem

logger = logging.getLogger(__name__)

#: What an action's ``prepare`` gives its ``publish`` (``keyed_action``).
Prepared = TypeVar("Prepared")
#: The most records that one ``register_set`` names.
MAX_SET_RECORDS = 1000
#: The kind of the stored set that ``register_set`` writes.
TRAJECTORY_SET = "trajectory_set"


class ActionConflictError(RequestStatusError):
    """An action whose key the run already used for another action or another request."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="action_conflict", status=409)


class KeyedAction(ABC, Generic[Prepared]):
    """One action of a round's ``src`` that keeps its first result under its key (``keyed_action``).

    Values: ``kind`` is the action's ``ActionKind``. ``request`` is the JSON object that identifies the action: its
    ``key`` and every value that changes what it writes. ``atomic`` is whether ``publish`` writes all or nothing.

    Operations: ``prepare`` reads and checks what the action needs, under the run's permissions, and writes nothing.
    ``publish`` writes what ``prepare`` gave and answers the result; for the same ``request`` it writes the same when
    it runs again. Purpose: ``SetRegistration`` and ``TrainingFiling`` implement it; ``keyed_action`` takes them.
    """

    kind: ClassVar[ActionKind]
    atomic: ClassVar[bool]

    def __init__(self, request: Mapping[str, JsonValue]) -> None:
        self.request = request

    @abstractmethod
    def prepare(self, run: RecipeRun) -> Prepared:
        """Read and check what the action needs; write nothing."""

    @abstractmethod
    def publish(self, prepared: Prepared) -> dict[str, JsonValue]:
        """Write the action's results of ``prepared``, and answer the result."""


def keyed_action(
    dispatcher: Dispatcher, credential: RoundCredential, action: KeyedAction[Prepared]
) -> dict[str, JsonValue]:
    """Take ``action`` once in the run, and answer its result.

    The scenario's lock is held to check the token, the run's permission of the action and the key, but not while the
    action reads and writes, so records keep coming in meanwhile:

    #. A key with a stored result answers it. A key of another action or request answers ``ActionConflictError``.
    #. ``prepare`` reads and checks, and writes nothing, so a refusal there leaves no trace.
    #. The key is reserved for this request (``RoundAction`` with no result): from then on, a call with another
       request is refused before it writes anything.
    #. ``publish`` writes, and its result is stored under the key. A second call with the same request finishes the
       work of a call that stopped. When ``publish`` raises, an ``atomic`` action wrote nothing and the key is new
       again; another keeps the key reserved for its request.

    ``src`` alone acts.
    """
    kind = action.kind
    key = require_text(action.request["key"], "key")
    fingerprint = fingerprint_of(action.request)

    def stored(rounds: ScenarioRounds) -> RoundAction | None:
        known = rounds.action(key)
        if known is not None and (known.kind != kind or known.fingerprint != fingerprint):
            raise ActionConflictError(f"the run used the key {key!r} for another action or request")
        return known

    with dispatcher.registry.lock_for(credential.scenario):
        rounds, _ = open_round(dispatcher, credential)
        require_phase(credential, "src", f"take the action {kind}")
        run = running_run(dispatcher, credential)
        if kind not in run.actions:
            raise RoundPermissionError(f"the recipe's permissions.actions do not list {kind}")
        known = stored(rounds)
    if known is not None and known.result is not None:
        return known.result
    prepared = action.prepare(run)
    with dispatcher.registry.lock_for(credential.scenario):
        known = stored(rounds)
        if known is not None and known.result is not None:
            return known.result
        rounds.write_action(key, RoundAction(kind, fingerprint, None))
    try:
        result = action.publish(prepared)
    except Exception:
        if action.atomic:
            with dispatcher.registry.lock_for(credential.scenario):
                if stored(rounds) == RoundAction(kind, fingerprint, None):
                    rounds.release_action(key)
        raise
    with dispatcher.registry.lock_for(credential.scenario):
        known = stored(rounds)
        if known is not None and known.result is not None:
            return known.result
        rounds.write_action(key, RoundAction(kind, fingerprint, result))
        return result


def running_run(dispatcher: Dispatcher, credential: RoundCredential) -> RecipeRun:
    """The run of ``credential``, which runs: the caller checked the token (``open_round``) under the lock."""
    run = scenario_runs(dispatcher, credential.scenario).running()
    if run is None or run.run_id != credential.run_id:
        raise RoundClosedError(f"recipe run {credential.run_id} does not run")
    return run


def read_records(
    dispatcher: Dispatcher,
    credential: RoundCredential,
    *,
    after_sequence: int,
    limit: int,
    request_type: RequestType | None,
) -> dict[str, JsonValue]:
    """A page of the scenario's records after ``after_sequence``, as the scenario's record listing gives it."""
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
    return dispatcher.records.read_records(
        credential.scenario, after_sequence=after_sequence, limit=limit, request_type=request_type
    )


def read_record(dispatcher: Dispatcher, credential: RoundCredential, record_id: str) -> dict[str, JsonValue] | None:
    """The record ``record_id`` of the scenario with its payload, as the scenario's record detail gives it, or None."""
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
    return dispatcher.records.read_record(credential.scenario, record_id)


#: The trajectories that a set registration writes, each with the ID part of its item.
Trajectories = list[tuple[str, Mapping[str, Any]]]


class SetRegistration(KeyedAction[Trajectories]):
    """``register_set``: the trajectories of chosen records of the scenario as a new trajectory set of its owner.

    Values: ``request`` is ``{key, records, title}``: ``records`` lists 1 to ``MAX_SET_RECORDS`` distinct record IDs,
    and ``title`` is the set's title, the key when the body named none. An inference record gives the trajectory that
    it ends (``RecordStore.trajectory``); a report gives the trajectory of each inference record that it references,
    with its ``score`` as the reward. The set is the stored set of the source key
    ``recipe-round:<scenario>:<run_id>:<key>``, and each item's ID comes from the set and the record, so a repeat
    writes nothing new. The set and its items take several writes, so the action is not atomic.
    """

    kind: ClassVar[ActionKind] = "register_set"
    atomic: ClassVar[bool] = False

    def __init__(self, dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> None:
        unknown = sorted(set(body) - {"key", "records", "title"})
        if unknown:
            raise ValueError(f"register_set takes key, records and title, not {unknown}")
        listed = body.get("records")
        if not isinstance(listed, list) or not all(isinstance(record_id, str) and record_id for record_id in listed):
            raise ValueError("records lists record IDs")
        self.record_ids = [str(record_id) for record_id in listed]
        if not 1 <= len(self.record_ids) <= MAX_SET_RECORDS or len(set(self.record_ids)) != len(self.record_ids):
            raise ValueError(f"records lists 1 to {MAX_SET_RECORDS} distinct record IDs")
        self.key = require_text(body.get("key"), "key")
        self.title = self.key if body.get("title") is None else require_text(body.get("title"), "title")
        super().__init__({"key": self.key, "records": list(self.record_ids), "title": self.title})
        self.dispatcher = dispatcher
        self.credential = credential

    def prepare(self, run: RecipeRun) -> Trajectories:
        scenario = self.credential.scenario
        records = self.dispatcher.registry.require(scenario).records
        trajectories: Trajectories = []
        for record_id in self.record_ids:
            stored = records.read_for_audit(scenario, record_id)
            if stored is None:
                raise ValueError(f"scenario {scenario!r} keeps no record {record_id!r}")
            record = stored.item
            score = record.payload.get("score") if record.request_type is RequestType.REPORT else None
            reward = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
            ends = record.references if record.request_type is RequestType.REPORT else (record_id,)
            for index, end in enumerate(ends):
                calls = records.trajectory(scenario, end)
                if not calls:
                    raise ValueError(f"scenario {scenario!r} keeps no record {end!r}, which {record_id!r} references")
                read = records.read_many(scenario, calls)
                trajectory = make_trajectory((read[call] for call in calls if call in read), reward).trajectory
                trajectories.append((f"{record_id}.{index}", trajectory))
        return trajectories

    def publish(self, prepared: Trajectories) -> dict[str, JsonValue]:
        scenario, run_id = self.credential.scenario, self.credential.run_id
        data = self.dispatcher.data_store
        owner = self.dispatcher.scenario_owner(scenario)
        if data is None or owner is None:
            raise ValueError("this deployment has no data store to write a trajectory set to")
        written, _ = data.stored_sets.create(
            owner,
            TRAJECTORY_SET,
            source_key=f"recipe-round:{scenario}:{run_id}:{self.key}",
            attributes={
                "title": self.title,
                "source": {"kind": "recipe_round", "scenario": scenario, "run_id": run_id, "key": self.key},
            },
        )
        # The scenario trains on the items: its train split holds them.
        metadata = {"kind": "trajectory", "scenarios": {scenario: "train"}, "trajectory_sets": [written.name]}
        items = [NewItem(f"recipe-round/{written.name}/{name}", trajectory, metadata) for name, trajectory in prepared]
        for chunk in batched(items, MAX_QUERY_LIMIT):
            data.create(owner, list(chunk))
        return {"set": written.name, "records": len(self.record_ids), "trajectory_count": len(items)}


class TrainingFiling(KeyedAction[None]):
    """``train``: a training request of the scenario, as ``POST /reef/train`` files it.

    Values: ``request`` is ``{key, session, artifact_id, sets, parameters, text, train_from?}``: the key and the
    training request. ``session`` and ``artifact_id`` are empty, since the request comes from no person's session.
    The objective is ``parameters.objective``, one of the run's ``objectives``, or none for the backend's default.
    The text defaults to one of the run and the key, the same in every round, so a later round can repeat the call.
    The request's ID comes from the run and the key (``round_request_id``). A training request is queued or refused as
    a whole (``accept_request``), so the action is atomic: ``publish`` raises only when no request was queued.
    """

    kind: ClassVar[ActionKind] = "train"
    atomic: ClassVar[bool] = True

    def __init__(self, dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> None:
        unknown = sorted(set(body) - {"key", "sets", "objective", "parameters", "train_from", "text"})
        if unknown:
            raise ValueError(f"train takes key, sets, objective, parameters, train_from and text, not {unknown}")
        self.key = require_text(body.get("key"), "key")
        parameters = body.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("parameters is a JSON object")
        objective = body.get("objective")
        if objective is not None:
            if parameters.get("objective", objective) != objective:
                raise ValueError("objective and parameters.objective name two objectives")
            parameters = {**parameters, "objective": require_text(objective, "objective")}
        self.objective = parameters.get("objective")
        self.training_request: dict[str, JsonValue] = {
            "session": "",
            "artifact_id": "",
            "sets": body.get("sets"),
            "parameters": parameters,
            "text": body.get("text") or f"recipe run {credential.run_id}: {self.key}",
            **({"train_from": body["train_from"]} if body.get("train_from") is not None else {}),
        }
        super().__init__({"key": self.key, **self.training_request})
        self.dispatcher = dispatcher
        self.credential = credential

    def prepare(self, run: RecipeRun) -> None:
        if self.objective is not None and self.objective not in run.objectives:
            raise RoundPermissionError(f"the recipe's permissions.objectives do not list {self.objective!r}")

    def publish(self, prepared: None) -> dict[str, JsonValue]:
        request_id = round_request_id(self.credential.run_id, self.key)
        try:
            self.dispatcher.records.accept_request(
                self.credential.scenario, self.training_request, request_id=request_id
            )
        except Exception:
            # ``accept_request`` wakes the trainer after it queued the request. When the wake fails, the request is
            # queued all the same: the action took place and keeps its key, and the trainer takes the request at
            # its next wake.
            queued = self.dispatcher.queue.read(TRAINING_REQUESTS_QUEUE, request_id)
            if queued is None or queued.scenario != self.credential.scenario:
                raise
            logger.exception(
                "recipe run %s queued training request %s; its trainer did not wake",
                self.credential.run_id,
                request_id,
            )
        return {"request_id": request_id}


def register_set(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Take the ``register_set`` action of ``body`` (``SetRegistration``); answer ``{set, records,
    trajectory_count}``: the set's name, to pass to ``train``, and the counts."""
    return keyed_action(dispatcher, credential, SetRegistration(dispatcher, credential, body))


def train(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Take the ``train`` action of ``body``, ``{key, sets, objective?, parameters?, train_from?, text?}``
    (``TrainingFiling``): ``objective`` goes in ``parameters.objective``. Answer ``{request_id}``; ``training`` reads
    where the request stands."""
    return keyed_action(dispatcher, credential, TrainingFiling(dispatcher, credential, body))


def training(dispatcher: Dispatcher, credential: RoundCredential, key: str) -> dict[str, JsonValue]:
    """Where the training of the ``train`` action ``key`` of the run stands (``TrainingProgress``)."""
    with dispatcher.registry.lock_for(credential.scenario):
        rounds, _ = open_round(dispatcher, credential)
        current = dispatcher.registry.require(credential.scenario)
        progress = train_action_progress(current, dispatcher.queue, rounds, key)
        if progress is None:
            raise ValueError(f"the run took no train action with the key {key!r}")
        return progress.document()


def resume_when(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Set when the next round opens: ``{new_records}``, ``{at}`` or ``{done}`` (``RoundResume``). ``new_records``
    counts the records after the scenario's newest record now; ``done`` names a ``train`` action of the run. Answer
    the round."""
    if len(body) != 1 or not set(body) <= {"new_records", "at", "done"}:
        raise ValueError("resume_when takes exactly one of new_records, at and done")
    with dispatcher.registry.lock_for(credential.scenario):
        rounds, record = open_round(dispatcher, credential)
        if "new_records" in body:
            new_records = body["new_records"]
            if isinstance(new_records, bool) or not isinstance(new_records, int):
                raise ValueError("new_records is an integer from 1")
            records, scenario = dispatcher.registry.require(credential.scenario).records, credential.scenario
            # Read in this order, a record that comes or goes between two reads makes the loop count fewer new
            # records, never more: the next round can open late by one record, never early.
            after_sequence = records.last_sequence(scenario)
            retained_before = records.count(scenario)
            lost_before = records.loss(scenario).record_count
            resume = RoundResume(
                new_records=new_records,
                after_sequence=after_sequence,
                retained_before=retained_before,
                lost_before=lost_before,
            )
        elif "at" in body:
            at = body["at"]
            if isinstance(at, bool) or not isinstance(at, (int, float)):
                raise ValueError("at is a Unix time in seconds")
            resume = RoundResume(at=float(at))
        else:
            done = require_text(body["done"], "done")
            action = rounds.action(done)
            if action is None or action.kind != "train":
                raise ValueError(f"the run took no train action with the key {done!r}")
            resume = RoundResume(done=done)
        return rounds.resume_when(record, resume).document()


def finish(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Finish the run with ``body["reason"]`` once this round is decided. Answer the round."""
    if set(body) != {"reason"}:
        raise ValueError("finish takes the one key reason")
    reason = check_reason(require_text(body["reason"], "reason"))
    with dispatcher.registry.lock_for(credential.scenario):
        rounds, record = open_round(dispatcher, credential)
        return rounds.finish(record, reason).document()
