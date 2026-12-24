"""The actions that the scripts of a recipe round take through the round routes (RFC #2370 §5).

This module holds the shared action primitives (``ActionConflictError``, ``action_key``, ``permitted_run``,
``call_view``), record reads, training actions, ``resume_when``, and ``finish``. Trajectory-set registration lives in
``reef.control.operations.recipe_sets``. Evaluations live in ``reef.control.operations.recipe_evaluations``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_rounds import RoundPermissionError, open_round, require_phase
from reef.control.recipe.rounds.access import RoundClosedError
from reef.control.recipe.rounds.models import STATE_KEY_PATTERN, RecipeRun, RoundResume, check_reason, fingerprint_of
from reef.control.recipe.rounds.store import round_evaluation, scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.training import round_request_id, train_action_progress
from reef.core.errors import MissingResourceError, RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.trajectory.atif import make_trajectory
from reef.protocol.base import JsonValue, require_text
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.distill import student_call
from reef.storage.scenario.records import RecordConflictError, RecordStore

logger = logging.getLogger(__name__)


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


def permitted_run(
    dispatcher: Dispatcher, credential: RoundCredential, action: str, *, either_script: bool = False
) -> RecipeRun:
    """The run of ``credential`` when its token opens the current round, its script is ``src``, or either one with
    ``either_script``, and the recipe's ``permissions.actions`` list ``action``; ``RoundClosedError`` or
    ``RoundPermissionError`` otherwise."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
        if not either_script:
            require_phase(credential, "src", f"take the action {action}")
        run = scenario_recipe_runs(current).running()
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
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
    return dispatcher.records.read_records(
        credential.scenario, after_sequence=after_sequence, limit=limit, request_type=request_type
    )


def read_record(dispatcher: Dispatcher, credential: RoundCredential, record_id: str) -> dict[str, JsonValue] | None:
    """The record ``record_id`` of the scenario with its payload, as the scenario's record detail gives it, or None.
    An inference record also has ``call``, the call as a chat template reads it (``call_view``), and ``trajectory``,
    the calls of the trajectory that it ends, oldest first, each ``{record, artifact_id, kept}``: the calls that a
    trajectory of the record holds, such as a multi-turn sample of it. ``kept`` is false, and ``artifact_id`` null,
    for a call that the scenario no longer keeps."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
        detail = dispatcher.records.read_record(credential.scenario, record_id)
        if detail is None or detail.get("request_type") != RequestType.INFERENCE.value:
            return detail
        records = current.records
        stored = records.read_for_audit(credential.scenario, record_id)
        calls = records.trajectory(credential.scenario, record_id)
        read = records.read_many(credential.scenario, calls)
        trajectory = [
            {"record": call, "artifact_id": read[call].artifact_id if call in read else None, "kept": call in read}
            for call in calls
        ]
        return {**detail, "call": None if stored is None else call_view(stored.item), "trajectory": trajectory}


def call_view(record: AgentRecord) -> dict[str, Any] | None:
    """The inference record ``record`` as a chat template reads it, as a distillation sample of it has it
    (``student_call``): ``{messages, tools, reply, reply_message}``, the request's messages normalized for a chat
    template, its tools or None, the text of the reply, and the reply as a normalized assistant message, with its
    reasoning and tool calls. None for a record whose response is no reply."""
    try:
        call = student_call(make_trajectory([record]))
    except ValueError:
        return None
    return {"messages": call.messages, "tools": call.tools, "reply": call.reply, "reply_message": call.reply_message}


def train(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """File a training request of the scenario, as ``POST /reef/train`` does, and answer ``{request_id}``.

    ``body`` is ``{key, sets?, objective, parameters?, train_from?, text?}``. ``sets``, ``train_from`` and ``text``
    are those of a training request, which has no ``sets`` when its text alone gives the job its input (a harness
    method such as ``reefine``); ``parameters`` is a JSON object of job parameters, and ``objective`` goes in it as
    ``parameters.objective``. The request must name it in one of the two places, and it must be one of the run's
    ``objectives``: a backend picks the algorithm of a job without one itself. ``parameters.harness`` is refused: it
    names a method and classes to import, which the run's ``objectives`` do not cover. ``session`` and
    ``artifact_id`` are empty: the request comes from no person's session. The request's ``component`` is the target of
    the run's recipe (``RecipeRun.target``), so the job trains it, whatever else the scenario trains. The text defaults to one of the run and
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
        # A body without the key makes a request without it: a given empty list or null is no list of sets.
        **({"sets": body["sets"]} if "sets" in body else {}),
        "parameters": parameters,
        "text": body.get("text") or f"recipe run {credential.run_id}: {key}",
        **({"train_from": body["train_from"]} if body.get("train_from") is not None else {}),
    }
    request_id = round_request_id(credential.run_id, key)
    # One hold of the lock: the run cannot end, and the scenario cannot unload as idle, between the check, the filing
    # and the wake.
    fingerprint = fingerprint_of({"key": key, **request})
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        run = permitted_run(dispatcher, credential, "train")
        rounds = scenario_recipe_rounds(current, credential.run_id)
        filed = rounds.filed_request(key)
        if filed is not None:
            if filed != fingerprint:
                raise ActionConflictError(f"the run used the key {key!r} for another train request")
            # Filed before: the queue may have dropped the request since, and filing it again would queue it again.
            return {"request_id": request_id}
        requests = current.training_requests
        if requests is None or requests.get(request_id) is None:
            # An older Reef filed requests without an objective. Their repeats pass, also when it stopped between the
            # queue write and the fingerprint.
            named = require_text(parameters.get("objective"), "objective")
            if "harness" in parameters:
                raise ValueError("a train action takes no parameters.harness: objective names the method")
            if named not in run.objectives:
                raise RoundPermissionError(f"the recipe's permissions.objectives do not list {named!r}")
        try:
            # The fingerprint leaves the component out: the run has one target.
            targeted = {**request, "component": run.target}
            dispatcher.records.file_request(credential.scenario, targeted, request_id=request_id)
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
    """Where the training of the ``train`` action ``key`` of the run stands (``TrainingProgress``).
    ``MissingResourceError`` for a key that no ``train`` action of the run has."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
        progress = train_action_progress(current, dispatcher.coordination.work_queue, credential.run_id, key)
        if progress is None:
            raise MissingResourceError(f"the run took no train action with the key {key!r}")
        return progress.document()


def resume_when(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Set when the next round opens: ``{new_records, after_sequence?, request_type?}``, ``{at}`` or ``{done}``
    (``RoundResume``). ``new_records`` counts the records after ``after_sequence``, the script's cursor, or after the
    scenario's newest record now; with ``request_type``, only the records of that type count. With a cursor or a type,
    only the records that the scenario keeps count; without both, also those that retention removes after the call. ``done``
    names a ``train`` action of the run, an evaluation that this script started, or both: the round then opens once
    both ended. Answer the round."""
    conditions = set(body) & {"new_records", "at", "done"}
    if len(conditions) != 1 or not set(body) <= {"new_records", "at", "done", "after_sequence", "request_type"}:
        raise ValueError("resume_when takes exactly one of new_records, at and done")
    if "new_records" not in body and set(body) & {"after_sequence", "request_type"}:
        raise ValueError("after_sequence and request_type go with new_records")
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        rounds, record = open_round(current, credential)
        if "new_records" in body:
            resume = new_records_condition(current.records, credential.scenario, body)
        elif "at" in body:
            at = body["at"]
            if isinstance(at, bool) or not isinstance(at, (int, float)):
                raise ValueError("at is a Unix time in seconds")
            resume = RoundResume(at=float(at))
        else:
            done = require_text(body["done"], "done")
            training = train_action_progress(current, dispatcher.coordination.work_queue, credential.run_id, done)
            evaluation = round_evaluation(current, rounds, credential.phase, done)
            filed = rounds.filed_evaluation(credential.phase, done)
            if filed is not None and filed.evaluation_id is None:
                # The evaluation may run: the wait must not be for a training of the same key alone.
                raise ValueError(f"the evaluate call with the key {done!r} did not finish: repeat it first")
            if training is None and evaluation is None:
                raise ValueError(f"the run took no train or evaluate action with the key {done!r}")
            resume = RoundResume(done=done, script=None if evaluation is None else credential.phase)
        return rounds.resume_when(record, resume).answer()


def new_records_condition(records: RecordStore, scenario: str, body: Mapping[str, JsonValue]) -> RoundResume:
    """The ``new_records`` condition of ``body``, with the counts of the scenario's records that it needs now. The
    caller holds the scenario's lock."""
    new_records, cursor, kind = body["new_records"], body.get("after_sequence"), body.get("request_type")
    if isinstance(new_records, bool) or not isinstance(new_records, int):
        raise ValueError("new_records is an integer from 1")
    if cursor is not None and (isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0):
        raise ValueError("after_sequence is a record sequence, an integer from 0")
    request_type = None if kind is None else RequestType(require_text(kind, "request_type"))
    if cursor is not None or request_type is not None:
        # The script's cursor or a record type: the records that the scenario keeps count. Retention removes the
        # oldest records first, so the records after a recent cursor are the last that it removes.
        after_sequence = records.last_sequence(scenario) if cursor is None else cursor
        kind_name = None if request_type is None else request_type.value
        return RoundResume(new_records=new_records, after_sequence=after_sequence, request_type=kind_name)
    # Every record from now: those that retention removes after the call count too. Read in this order, a record that
    # comes or goes between two reads makes the loop count fewer new records, never more: the next round can open
    # late by one record, never early.
    after_sequence = records.last_sequence(scenario)
    retained_before = records.count(scenario)
    lost_before = records.loss(scenario).record_count
    return RoundResume(
        new_records=new_records,
        after_sequence=after_sequence,
        retained_before=retained_before,
        lost_before=lost_before,
    )


def finish(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Finish the run with ``body["reason"]`` once this round is decided. Answer the round."""
    if set(body) != {"reason"}:
        raise ValueError("finish takes the one key reason")
    reason = check_reason(require_text(body["reason"], "reason"))
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        rounds, record = open_round(current, credential)
        return rounds.finish(record, reason).answer()
