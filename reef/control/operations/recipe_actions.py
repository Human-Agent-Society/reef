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

from collections.abc import Callable, Mapping
from itertools import batched

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_rounds import open_round, require_phase
from reef.control.recipe.round_store import (
    ActionKind,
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
from reef.protocol.base import JsonValue, require_text
from reef.protocol.records import RequestType
from reef.storage.data.items import NewItem

#: The most records that one ``register_set`` names.
MAX_SET_RECORDS = 1000
#: The kind of the stored set that ``register_set`` writes.
TRAJECTORY_SET = "trajectory_set"


class ActionConflictError(RequestStatusError):
    """An action whose key the run already used for another action or another request."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="action_conflict", status=409)


def keyed_action(
    dispatcher: Dispatcher,
    credential: RoundCredential,
    kind: ActionKind,
    request: Mapping[str, JsonValue],
    act: Callable[[], dict[str, JsonValue]],
) -> dict[str, JsonValue]:
    """Take the action ``kind`` of ``request``, whose ``key`` names it in the run, once: ``act`` runs when the key is
    new, and its result is stored under the key. The caller checked ``request``; ``src`` alone acts.

    The scenario's lock is held to check the token and the key, and to store the result, but not while ``act``
    runs, so records keep coming in meanwhile. ``act`` gives the same result for the same request when it runs
    again, so two calls with one key that both find it new store the same result.
    """
    key = require_text(request["key"], "key")
    fingerprint = fingerprint_of(request)

    def known_result(rounds: ScenarioRounds) -> dict[str, JsonValue] | None:
        known = rounds.action(key)
        if known is None:
            return None
        if known.kind != kind or known.fingerprint != fingerprint:
            raise ActionConflictError(f"the run used the key {key!r} for another action or request")
        return known.result

    with dispatcher.registry.lock_for(credential.scenario):
        rounds, _ = open_round(dispatcher, credential)
        require_phase(credential, "src", f"take the action {kind}")
        result = known_result(rounds)
    if result is not None:
        return result
    made = act()
    with dispatcher.registry.lock_for(credential.scenario):
        # The run keeps the result also when its round moved on while the action ran: a later call with the key
        # answers it.
        result = known_result(rounds)
        if result is not None:
            return result
        rounds.write_action(key, RoundAction(kind, fingerprint, made))
        return made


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


def register_set(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Write the trajectories of the records that ``body`` names as a new trajectory set of the scenario's owner.

    ``body`` is ``{key, records, title?}``: ``records`` lists 1 to ``MAX_SET_RECORDS`` distinct record IDs of the
    scenario, and ``title`` is the set's title, the key without one. An inference record gives the trajectory that it
    ends (``RecordStore.trajectory``). A report gives the trajectory of each inference record that it references,
    with the report's ``score`` as the reward. Each trajectory is in the scenario's train split. The result is ``{set, records, trajectory_count}``: the set's name, to
    pass to ``train``, and the counts. The set is the stored set of the source key
    ``recipe-round:<scenario>:<run_id>:<key>``, and each item's ID comes from the set and the record, so a repeat
    writes nothing new.
    """
    unknown = sorted(set(body) - {"key", "records", "title"})
    if unknown:
        raise ValueError(f"register_set takes key, records and title, not {unknown}")
    listed = body.get("records")
    if not isinstance(listed, list) or not all(isinstance(record_id, str) and record_id for record_id in listed):
        raise ValueError("records lists record IDs")
    record_ids = [str(record_id) for record_id in listed]
    if not 1 <= len(record_ids) <= MAX_SET_RECORDS or len(set(record_ids)) != len(record_ids):
        raise ValueError(f"records lists 1 to {MAX_SET_RECORDS} distinct record IDs")
    key = require_text(body.get("key"), "key")
    title = key if body.get("title") is None else require_text(body.get("title"), "title")
    scenario = credential.scenario

    def act() -> dict[str, JsonValue]:
        data = dispatcher.data_store
        owner = dispatcher.scenario_owner(scenario)
        if data is None or owner is None:
            raise ValueError("this deployment has no data store to write a trajectory set to")
        records = dispatcher.registry.require(scenario).records
        written, _ = data.stored_sets.create(
            owner,
            TRAJECTORY_SET,
            source_key=f"recipe-round:{scenario}:{credential.run_id}:{key}",
            attributes={
                "title": title,
                "source": {"kind": "recipe_round", "scenario": scenario, "run_id": credential.run_id, "key": key},
            },
        )
        items: list[NewItem] = []
        for record_id in record_ids:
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
                # The scenario trains on the item: its train split holds it.
                metadata = {"kind": "trajectory", "scenarios": {scenario: "train"}, "trajectory_sets": [written.name]}
                items.append(NewItem(f"recipe-round/{written.name}/{record_id}.{index}", trajectory, metadata))
        for chunk in batched(items, MAX_QUERY_LIMIT):
            data.create(owner, list(chunk))
        return {"set": written.name, "records": len(record_ids), "trajectory_count": len(items)}

    return keyed_action(dispatcher, credential, "register_set", {**body, "title": title}, act)


def train(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """File a training request of the scenario, as ``POST /reef/train`` does.

    ``body`` is ``{key, sets, objective?, parameters?, train_from?, text?}``. ``sets``, ``train_from`` and ``text`` are
    those of a training request; ``parameters`` is a JSON object of job parameters, and ``objective`` is put in it as
    ``parameters.objective``. The request's ID comes from the run and the key (``round_request_id``). The result is
    ``{request_id}``; ``training`` reads where the request stands.
    """
    unknown = sorted(set(body) - {"key", "sets", "objective", "parameters", "train_from", "text"})
    if unknown:
        raise ValueError(f"train takes key, sets, objective, parameters, train_from and text, not {unknown}")
    key = require_text(body.get("key"), "key")
    parameters = body.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("parameters is a JSON object")
    objective = body.get("objective")
    if objective is not None:
        if parameters.get("objective", objective) != objective:
            raise ValueError("objective and parameters.objective name two objectives")
        parameters = {**parameters, "objective": require_text(objective, "objective")}
    request: dict[str, JsonValue] = {
        # A round's request comes from no session of a person, and from no artifact that a person used.
        "session": "",
        "artifact_id": "",
        "sets": body.get("sets"),
        "parameters": parameters,
        "text": body.get("text") or f"recipe run {credential.run_id}, round {credential.round}: {key}",
        **({"train_from": body["train_from"]} if body.get("train_from") is not None else {}),
    }

    def act() -> dict[str, JsonValue]:
        request_id = round_request_id(credential.run_id, key)
        dispatcher.records.accept_request(credential.scenario, request, request_id=request_id)
        return {"request_id": request_id}

    return keyed_action(dispatcher, credential, "train", {"key": key, **request}, act)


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
            newest = dispatcher.registry.require(credential.scenario).records.last_sequence(credential.scenario)
            new_records = body["new_records"]
            if isinstance(new_records, bool) or not isinstance(new_records, int):
                raise ValueError("new_records is an integer from 1")
            resume = RoundResume(new_records=new_records, after_sequence=newest)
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
