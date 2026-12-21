"""The actions that the scripts of a recipe round take through the round routes (RFC #2370 §5).

Each action calls the code that Reef uses for the same work outside a recipe:

- ``read_records`` and ``read_record`` read the scenario's records as ``GET /reef/scenarios/{s}/records`` does.
- ``register_set`` writes the trajectories that chosen records end as a trajectory set of the scenario's owner, as
  the scored rollout processor writes the rollouts of an evaluation (``ScoredRolloutProcessor``).
- ``train`` files a training request, as ``POST /reef/train`` does; ``training`` reads where it stands
  (``training_progress``).
- ``resume_when`` and ``finish`` set when the next round opens and whether the run ends (``RoundRecord``).

``register_set`` and ``train`` take a ``key``. The object that each writes has an ID that follows from the run and
the key: the trajectory set's source key, and the training request's ID (``round_request_id``). The store of that
object makes the action safe to repeat: the same key with the same request finds the same object and writes the
same again, also from a later attempt or round, and the same key with another request finds an object of another
request and answers ``ActionConflictError`` before it writes anything. A trajectory set keeps the fingerprint of
its request and its result in its attributes. A training request's queue item goes after the work retention, so the
run also keeps the fingerprint of the request of each ``train`` key, written in the same hold of the scenario's lock
as the filing. Each call checks that its round token opens the current round
(``open_round``), and that the recipe permits the action.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from itertools import batched
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_rounds import (
    RoundClosedError,
    RoundPermissionError,
    open_round,
    require_phase,
    scenario_rounds,
    scenario_runs,
)
from reef.control.recipe.round_store import STATE_KEY_PATTERN, RecipeRun, RoundResume, check_reason, fingerprint_of
from reef.control.recipe.round_training import round_request_id, train_action_progress
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.trajectory.atif import make_trajectory
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.base import JsonValue, require_text
from reef.protocol.records import RequestType
from reef.storage.data.items import NewItem
from reef.storage.data.sets import StoredSet
from reef.storage.data.store import DataStore
from reef.storage.scenario.records import RecordConflictError

logger = logging.getLogger(__name__)

#: The most records that one ``register_set`` names.
MAX_SET_RECORDS = 1000
#: The kind of the stored set that ``register_set`` writes.
TRAJECTORY_SET = "trajectory_set"


class ActionConflictError(RequestStatusError):
    """An action whose key the run already used for another request of the same action."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="action_conflict", status=409)


def action_key(value: JsonValue) -> str:
    """``value`` as the key of an action: 1 to 128 letters, digits, ``.``, ``_`` or ``-``, starting with a letter or
    digit; else ``ValueError``. The key becomes part of the IDs of what the action writes."""
    if not isinstance(value, str) or not STATE_KEY_PATTERN.fullmatch(value):
        raise ValueError("a key is 1 to 128 letters, digits, '.', '_' or '-', and starts with a letter or digit")
    return value


def permitted_run(dispatcher: Dispatcher, credential: RoundCredential, action: str) -> RecipeRun:
    """The run of ``credential`` when its token opens the current round, its script is ``src``, and the recipe's
    ``permissions.actions`` list ``action``; ``RoundClosedError`` or ``RoundPermissionError`` otherwise."""
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
        require_phase(credential, "src", f"take the action {action}")
        run = scenario_runs(dispatcher, credential.scenario).running()
        if run is None or run.run_id != credential.run_id:
            raise RoundClosedError(f"recipe run {credential.run_id} does not run")
        if action not in run.actions:
            raise RoundPermissionError(f"the recipe's permissions.actions do not list {action}")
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


def register_set(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Write the trajectories of the records that ``body`` names as a trajectory set of the scenario's owner.

    ``body`` is ``{key, records, title?}``: ``records`` lists 1 to ``MAX_SET_RECORDS`` distinct record IDs of the
    scenario, and ``title`` is the set's title, the key without one. An inference record gives the trajectory that it
    ends (``RecordStore.trajectory``); a report gives the trajectory of each inference record that it references,
    with its ``score`` as the reward. Each trajectory is in the scenario's train split. The result is ``{set,
    records, trajectory_count}``: the set's name, to pass to ``train``, and the counts.

    The set is the stored set of the source key ``recipe-round:<scenario>:<run_id>:<key>``. Its ``source.request``
    is the fingerprint of the request (``fingerprint_of``), and its ``source.result`` the result, once every item is
    written. Each item's ID comes from the set, the record and the trajectory's place in it. So a call with a key
    whose set exists:

    - with another fingerprint, is refused before it writes anything (``ActionConflictError``);
    - with a result, answers it, and reads no record: the records may be gone by then;
    - without one, finishes the call that stopped: it writes the items that the set does not hold yet, and reads only
      the records whose items are missing.

    A new key reads and checks every record before it writes anything, so a refused request writes nothing. The
    scenario's lock is not held while records are read and items written, so records keep coming in meanwhile.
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
    key = action_key(body.get("key"))
    title = key if body.get("title") is None else require_text(body.get("title"), "title")
    fingerprint = fingerprint_of({"key": key, "records": list(record_ids), "title": title})
    scenario, run_id = credential.scenario, credential.run_id
    permitted_run(dispatcher, credential, "register_set")
    data = dispatcher.data_store
    owner = dispatcher.scenario_owner(scenario)
    if data is None or owner is None:
        raise ValueError("this deployment has no data store to write a trajectory set to")
    source_key = f"recipe-round:{scenario}:{run_id}:{key}"

    def request_of(stored: StoredSet) -> Mapping[str, Any]:
        """The ``source`` of ``stored``, which another request's key may not use."""
        source = stored.attributes.get("source")
        if not isinstance(source, Mapping) or source.get("request") != fingerprint:
            raise ActionConflictError(f"the run used the key {key!r} for another register_set request")
        return source

    found = data.stored_sets.read(owner, TRAJECTORY_SET, source_key=source_key)
    written: StoredSet | None = found[0] if found else None
    held: set[str] = set()
    if written is not None:
        source = request_of(written)
        result = source.get("result")
        if isinstance(result, dict):
            return result
        held = set_item_ids(data, owner, written.name)

    records = dispatcher.registry.require(scenario).records
    trajectories: list[tuple[str, Mapping[str, Any]]] = []
    for record_id in record_ids:
        stored = records.read_for_audit(scenario, record_id)
        if stored is None:
            # A stopped call wrote this record's items already when the set holds one: the record may be gone since.
            if written is not None and any(
                item.startswith(f"recipe-round/{written.name}/{record_id}.") for item in held
            ):
                continue
            raise ValueError(f"scenario {scenario!r} keeps no record {record_id!r}")
        record = stored.item
        score = record.payload.get("score") if record.request_type is RequestType.REPORT else None
        reward = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
        ends = record.references if record.request_type is RequestType.REPORT else (record_id,)
        for index, end in enumerate(ends):
            name = f"{record_id}.{index}"
            if written is not None and f"recipe-round/{written.name}/{name}" in held:
                continue
            calls = records.trajectory(scenario, end)
            if not calls:
                raise ValueError(f"scenario {scenario!r} keeps no record {end!r}, which {record_id!r} references")
            read = records.read_many(scenario, calls)
            trajectories.append(
                (name, make_trajectory((read[call] for call in calls if call in read), reward).trajectory)
            )

    source = {"kind": "recipe_round", "scenario": scenario, "run_id": run_id, "key": key, "request": fingerprint}
    if written is None:
        written, _ = data.stored_sets.create(
            owner, TRAJECTORY_SET, source_key=source_key, attributes={"title": title, "source": source}
        )
        # Another call made the set first: it must be of the same request.
        request_of(written)
    # The scenario trains on the items: its train split holds them.
    metadata = {"kind": "trajectory", "scenarios": {scenario: "train"}, "trajectory_sets": [written.name]}
    items = [NewItem(f"recipe-round/{written.name}/{name}", trajectory, metadata) for name, trajectory in trajectories]
    for chunk in batched(items, MAX_QUERY_LIMIT):
        data.create(owner, list(chunk))
    result = {
        "set": written.name,
        "records": len(record_ids),
        "trajectory_count": len(held | {item.item_id for item in items}),
    }
    data.stored_sets.update(
        owner, TRAJECTORY_SET, written.name, {"title": title, "source": {**source, "result": result}}
    )
    return result


def set_item_ids(data: DataStore, owner: str, name: str) -> set[str]:
    """The IDs of the trajectory items of ``owner`` that the set ``name`` holds."""
    held: set[str] = set()
    after = 0
    while page := data.query(owner, kind="trajectory", trajectory_set=name, after=after, content=False):
        held.update(item.item_id for item in page)
        after = page[-1].sequence
    return held


def train(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """File a training request of the scenario, as ``POST /reef/train`` does, and answer ``{request_id}``.

    ``body`` is ``{key, sets, objective?, parameters?, train_from?, text?}``. ``sets``, ``train_from`` and ``text`` are
    those of a training request; ``parameters`` is a JSON object of job parameters, and ``objective`` goes in it as
    ``parameters.objective``, which must be one of the run's ``objectives`` when it is given. ``session`` and
    ``artifact_id`` are empty: the request comes from no person's session. The text defaults to one of the run and
    the key, the same in every round, so a later round can repeat the call.

    The request's ID follows from the run and the key (``round_request_id``). The run keeps the fingerprint of the
    request of each key (``ScenarioRounds.filed_request``), written after the filing: a repeat with the same
    fingerprint answers at once and files nothing, also after the queue dropped the request's item, and one with
    another fingerprint is refused (``ActionConflictError``). The queue keeps one request for each ID too, so a call
    that stopped between the filing and the fingerprint is answered the same way. The queue write is the last step of
    the filing, so a refused filing queued nothing. The trainer is woken after it; a
    failed wake is only logged, and the trainer takes the request at its next wake. The check of the round, the run
    and its permissions, the filing and the wake hold the scenario's lock once: a run that ended files no request. ``training`` reads where the
    request stands.
    """
    unknown = sorted(set(body) - {"key", "sets", "objective", "parameters", "train_from", "text"})
    if unknown:
        raise ValueError(f"train takes key, sets, objective, parameters, train_from and text, not {unknown}")
    key = action_key(body.get("key"))
    parameters = body.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("parameters is a JSON object")
    objective = body.get("objective")
    if objective is not None:
        if parameters.get("objective", objective) != objective:
            raise ValueError("objective and parameters.objective name two objectives")
        parameters = {**parameters, "objective": require_text(objective, "objective")}
    request: dict[str, JsonValue] = {
        "session": "",
        "artifact_id": "",
        "sets": body.get("sets"),
        "parameters": parameters,
        "text": body.get("text") or f"recipe run {credential.run_id}: {key}",
        **({"train_from": body["train_from"]} if body.get("train_from") is not None else {}),
    }
    request_id = round_request_id(credential.run_id, key)
    # One hold of the lock: the run cannot end, and the scenario cannot unload as idle, between the check, the filing
    # and the wake.
    fingerprint = fingerprint_of({"key": key, **request})
    with dispatcher.registry.lock_for(credential.scenario):
        run = permitted_run(dispatcher, credential, "train")
        named = parameters.get("objective")
        if named is not None and named not in run.objectives:
            raise RoundPermissionError(f"the recipe's permissions.objectives do not list {named!r}")
        rounds = scenario_rounds(dispatcher, credential.scenario, credential.run_id)
        filed = rounds.filed_request(key)
        if filed is not None:
            if filed != fingerprint:
                raise ActionConflictError(f"the run used the key {key!r} for another train request")
            # Filed before: the queue may have dropped the request since, and filing it again would queue it again.
            return {"request_id": request_id}
        try:
            dispatcher.records.file_request(credential.scenario, request, request_id=request_id)
        except RecordConflictError as exc:
            raise ActionConflictError(f"the run used the key {key!r} for another train request") from exc
        rounds.write_filed_request(key, fingerprint)
        try:
            dispatcher.records.wake_trainers(credential.scenario)
        except Exception:
            logger.exception(
                "recipe run %s queued training request %s; its trainer did not wake", credential.run_id, request_id
            )
    return {"request_id": request_id}


def training(dispatcher: Dispatcher, credential: RoundCredential, key: str) -> dict[str, JsonValue]:
    """Where the training of the ``train`` action ``key`` of the run stands (``TrainingProgress``)."""
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
        current = dispatcher.registry.require(credential.scenario)
        progress = train_action_progress(current, dispatcher.queue, credential.run_id, key)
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
            current = dispatcher.registry.require(credential.scenario)
            if train_action_progress(current, dispatcher.queue, credential.run_id, done) is None:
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
