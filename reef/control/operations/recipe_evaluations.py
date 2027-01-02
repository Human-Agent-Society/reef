"""The evaluations of a recipe round (RFC #2370 §5): both scripts start evaluations of the scenario and read them.

``evaluate`` starts one, as ``POST /reef/scenarios/{s}/evaluations`` does, and ``evaluation`` and ``rollout`` read
where it stands and what one of its rollouts left. Each evaluation belongs to the script that started it, under a
``key`` of that script. The tests also read those of ``src``; ``src`` reads its own alone.

``src`` must not learn from the scenario's held-out tasks. So it evaluates a named benchmark only, and only when it
reaches each task of it (``reachable_tasks``). The tests evaluate the scenario's eval split, a collection, or a
benchmark whose tasks they reach.

The evaluation never activates an artifact (``EvaluationRecipeCall.of_round``): the round's decision does. It belongs
to the scenario, like a training that a round started: it goes on when its round fails, ends or its run stops, and the
next attempt or round finds it by its key.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from reef.control.collection_reads import benchmark_task_items
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.reads.calls import rollout_call_metadata
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.control.evaluations.reads.trajectories import call_record, is_title_generation_call
from reef.control.evaluations.service import ArtifactEvaluations
from reef.control.operations.recipe_actions import ActionConflictError, action_key, call_view, permitted_run
from reef.control.operations.recipe_rounds import RoundPermissionError, open_round
from reef.control.operations.recipe_tasks import owner_data, reachable_tasks
from reef.control.recipe.rounds.models import FiledEvaluation, fingerprint_of
from reef.control.recipe.rounds.store import round_evaluation, scenario_recipe_rounds
from reef.core.errors import MissingResourceError
from reef.core.evaluation.calls import EvaluationCall
from reef.core.evaluation.requests import MODEL_FREE_AGENTS
from reef.core.http.auth import RoundCredential, RoundPhase
from reef.core.http.records import RECIPE_CALL_PREFIX
from reef.evaluation.service.harnesses import terminus_agent
from reef.harness.harbor.rollouts import DEFAULT_AGENT
from reef.harness.tree.checks import redact_secret_shaped
from reef.protocol.base import JsonValue, ReefError, require_text
from reef.storage.data.items import ItemNotFoundError, StoredItem
from reef.storage.data.sets import SetNotFoundError
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import EvaluationRecipeCall, EvaluationStartConflictError, StoredEvaluation
from reef.storage.scenario.record_items import stored_evaluation_call

#: The agents that a script names as ``harness``. ``terminus-2`` also takes ``kwargs``, those of ``terminus_agent``
#: alone. Another agent configuration can name a class that the evaluation service imports, a file, or a variable of
#: its environment, so only a client with the service token gives one.
ROUND_AGENTS = (str(DEFAULT_AGENT["name"]), *MODEL_FREE_AGENTS)
#: The fields of an ``evaluate`` request that go to the evaluation as they are.
PASSED_FIELDS = frozenset(
    {
        "artifact_id",
        "component",
        "harness",
        "model",
        "benchmark",
        "collection",
        "task_names",
        "rollouts_per_task",
        "max_concurrent_rollouts",
        "max_failed_fraction",
    }
)
#: The most tasks of a benchmark that one evaluation runs, and the most rollouts of each task.
MAX_EVALUATED_TASKS = 1000
MAX_ROLLOUTS_PER_TASK = 64
#: The most tasks of one page of an evaluation.
MAX_TASK_PAGE = 100
#: The most characters of an error, and of a reply, that a read answers: the last ones of a longer text.
MAX_ERROR_CHARACTERS = 2000
MAX_REPLY_CHARACTERS = 32_768
#: The most characters of one text of a message that the read of a rollout answers, the last ones of a longer text, and
#: of all its messages as JSON.
MAX_MESSAGE_TEXT_CHARACTERS = 8192
MAX_MESSAGES_CHARACTERS = 262_144
#: The most calls of the verifier that the read of a rollout answers.
MAX_VERIFIER_CALLS = 16


def evaluate(
    dispatcher: Dispatcher,
    evaluations: ArtifactEvaluations,
    credential: RoundCredential,
    body: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    """Start the evaluation that ``body`` asks for, and answer ``{evaluation_id}``.

    ``body`` is ``{key, artifact_id?, component?, harness?, model?, benchmark?, collection?, task_names?,
    rollouts_per_task?, max_concurrent_rollouts?, max_failed_fraction?}``: the fields of an evaluation request of the
    scenario, checked as such a request is (``ArtifactEvaluations.start``), and these rules: ``harness`` is
    ``{"name": <one of ROUND_AGENTS>}``, for ``terminus-2`` also with ``kwargs`` (``terminus_agent``); ``src`` names a
    ``benchmark`` and no ``collection``; and the script reaches each task of the benchmark, also when ``task_names``
    picks some of them.

    The run keeps the fingerprint of the request of each key and the tasks that it chose, written before the start, and
    the evaluation's ID, written after it (``FiledEvaluation``). A repeat with the same fingerprint finds the evaluation,
    also when the first call stopped after the start and the benchmark changed since; one with another fingerprint is
    refused (``ActionConflictError``). A request that started no evaluation uses no key: its repeat checks and chooses
    the tasks again. The check of the round, the checks of the tasks and the start hold the scenario's lock once: a run
    that ended starts no evaluation.
    """
    unknown = sorted(set(body) - PASSED_FIELDS - {"key"})
    if unknown:
        raise ValueError(f"evaluate takes key and {', '.join(sorted(PASSED_FIELDS))}, not {unknown}")
    key = action_key(body.get("key"))
    request = {name: value for name, value in body.items() if name != "key" and value is not None}
    harness, count = request.get("harness"), request.get("rollouts_per_task", 1)
    if harness is not None:
        if (
            not isinstance(harness, Mapping)
            or harness.get("name") not in ROUND_AGENTS
            or set(harness) - ({"name", "kwargs"} if harness["name"] == DEFAULT_AGENT["name"] else {"name"})
        ):
            raise ValueError(
                f'harness is {{"name": "..."}}, with one of the names {", ".join(ROUND_AGENTS)}, and for '
                f"{DEFAULT_AGENT['name']} also kwargs"
            )
        if "kwargs" in harness:
            # Refuses each kwarg outside its list.
            terminus_agent(harness["kwargs"])
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_ROLLOUTS_PER_TASK:
        raise ValueError(f"rollouts_per_task is an integer from 1 to {MAX_ROLLOUTS_PER_TASK}")
    if credential.phase == "src" and ("benchmark" not in request or "collection" in request):
        raise ValueError("src evaluates a benchmark: name one whose tasks it reaches")
    fingerprint = fingerprint_of(request)
    conflict = f"{credential.phase} used the key {key!r} for another evaluate request"
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        run = permitted_run(dispatcher, credential, "evaluate", either_script=True)
        rounds = scenario_recipe_rounds(current, credential.run_id)
        filed = rounds.filed_evaluation(credential.phase, key)
        call = EvaluationRecipeCall.of_round(run.target, credential.run_id, credential.phase, key)
        request["start_id"] = RECIPE_CALL_PREFIX + call.call_id
        if filed is not None and (
            filed.evaluation_id is not None or was_started(evaluations, credential.scenario, request, filed, call)
        ):
            if filed.request != fingerprint:
                raise ActionConflictError(conflict)
            if filed.evaluation_id is not None:
                return {"evaluation_id": filed.evaluation_id}
        else:
            # The checked tasks run, and not one that joins the benchmark after the check.
            names = benchmark_tasks_to_run(dispatcher, credential, request) if "benchmark" in request else None
            filed = FiledEvaluation(fingerprint, task_names=names)
            rounds.write_filed_evaluation(credential.phase, key, filed)
        try:
            stored = evaluations.start(credential.scenario, filed.chosen(request), recipe_call=call)
        except EvaluationStartConflictError:
            # Another caller's evaluation has the start ID: this call started nothing.
            rounds.drop_filed_evaluation(credential.phase, key)
            raise
        except (ValueError, ReefError):
            # A refusal started nothing. Another error can come after the start: its filing stays, and says so.
            if not was_started(evaluations, credential.scenario, request, filed, call):
                rounds.drop_filed_evaluation(credential.phase, key)
            raise
        rounds.write_filed_evaluation(credential.phase, key, replace(filed, evaluation_id=stored.evaluation_id))
    return {"evaluation_id": stored.evaluation_id}


def was_started(
    evaluations: ArtifactEvaluations,
    scenario: str,
    request: Mapping[str, JsonValue],
    filed: FiledEvaluation,
    call: EvaluationRecipeCall,
) -> bool:
    """Whether ``call`` started an evaluation, for a ``request`` with the tasks of ``filed`` or for another request."""
    try:
        evaluations.start(scenario, filed.chosen(request), recipe_call=call, existing_only=True)
    except EvaluationStartConflictError:
        return True
    except ValueError:
        return False
    return True


def benchmark_tasks_to_run(
    dispatcher: Dispatcher, credential: RoundCredential, request: Mapping[str, JsonValue]
) -> tuple[str, ...]:
    """The item IDs of the tasks that an evaluation of ``request["benchmark"]`` runs: those of ``task_names``, or all
    of the benchmark, 1 to ``MAX_EVALUATED_TASKS``.

    ``SetNotFoundError`` when the script does not reach one of its tasks (``reachable_tasks``), which names no task, and
    the same for a benchmark without a task: the script learns nothing of a benchmark that it does not reach.
    ``ValueError`` for a task outside it or for more tasks."""
    benchmark = require_text(request["benchmark"], "benchmark")
    data, owner = owner_data(dispatcher, credential.scenario)
    members = tuple(item.item_id for item in benchmark_task_items(data.require_store(), owner, benchmark))
    unreached = f"{credential.phase} reaches no benchmark {benchmark!r} with each of its tasks"
    if not members:
        raise SetNotFoundError(unreached)
    try:
        reachable_tasks(data, credential, owner, members)
    except ItemNotFoundError as exc:
        raise SetNotFoundError(unreached) from exc
    named = request.get("task_names", [])
    if not isinstance(named, list) or not all(isinstance(name, str) for name in named):
        raise ValueError("task_names lists item IDs of tasks of the benchmark")
    named = named or list(members)
    outside = sorted({str(name) for name in named} - set(members))
    if outside:
        raise ValueError(f"the benchmark {benchmark!r} holds no tasks {outside}")
    if len(named) > MAX_EVALUATED_TASKS:
        raise ValueError(f"one evaluation runs at most {MAX_EVALUATED_TASKS} tasks: name some in task_names")
    return tuple(str(name) for name in named)


def filed_evaluation(
    dispatcher: Dispatcher, credential: RoundCredential, script: RoundPhase, key: str
) -> StoredEvaluation:
    """The evaluation that ``script`` started with ``key`` in the run of ``credential``, whose round is open.

    ``RoundPermissionError`` when ``src`` asks for one of the tests, whether or not it exists. ``MissingResourceError``
    for a key that the script used for no evaluation, or whose evaluation the scenario no longer keeps."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        rounds, _ = open_round(current, credential)
        if credential.phase == "src" and script != "src":
            raise RoundPermissionError("only the tests read the evaluations of the tests")
        stored = round_evaluation(current, rounds, script, action_key(key))
    if stored is None:
        raise MissingResourceError(f"{script} started no evaluation with the key {key!r}, or Reef no longer keeps it")
    return stored


def evaluation(
    dispatcher: Dispatcher,
    reads: EvaluationReads,
    credential: RoundCredential,
    script: RoundPhase,
    key: str,
    *,
    after: int,
    limit: int,
) -> dict[str, JsonValue]:
    """Where the evaluation ``key`` of ``script`` stands, with a page of its tasks: the ``limit`` tasks from position
    ``after``.

    ``{evaluation_id, state, error, mean_score, model, model_artifact_id, tasks: [{task, task_index, rollouts: [...]}],
    next}``. ``model`` is the name of the served model that the evaluation calls, and ``model_artifact_id`` the artifact
    whose weights answer it (``StoredEvaluation.model_artifact_id``); each can be None. Each rollout is as
    ``rollout_result`` gives it. ``next`` is the ``after`` of the next page, or None after the last task."""
    stored = filed_evaluation(dispatcher, credential, script, key)
    names, per_task = stored.request.task_names, stored.request.rollouts_per_task
    page = names[after : after + limit]
    rollouts = rollout_results(reads, credential.scenario, stored, after * per_task, len(page) * per_task)
    tasks: list[JsonValue] = [
        {
            "task": name,
            "task_index": after + position,
            "rollouts": [*rollouts[position * per_task : (position + 1) * per_task]],
        }
        for position, name in enumerate(page)
    ]
    return {
        "evaluation_id": stored.evaluation_id,
        "state": stored.state,
        "error": None if stored.error is None else stored.error[-MAX_ERROR_CHARACTERS:],
        "mean_score": stored.mean_score,
        "model": stored.request.model,
        "model_artifact_id": stored.model_artifact_id,
        "tasks": tasks,
        "next": after + limit if after + limit < len(names) else None,
    }


def rollout_results(
    reads: EvaluationReads, scenario: str, stored: StoredEvaluation, offset: int, limit: int
) -> list[dict[str, JsonValue]]:
    """The ``limit`` rollouts of ``stored`` from position ``offset``, in task and repeat order (``rollout_result``)."""
    if not limit:
        return []
    page = reads.rollout_page_json(scenario, stored.evaluation_id, offset=offset, limit=limit, calls=False)
    views = [] if page is None else cast(list[Mapping[str, JsonValue]], page["rollouts"])
    scores = None if stored.result is None else stored.result.scores.rollouts()
    return [
        rollout_result(
            view,
            ended=stored.finished_at is not None,
            stored_score=None if scores is None else scores[offset + position].value,
        )
        for position, view in enumerate(views)
    ]


def rollout_result(view: Mapping[str, JsonValue], *, ended: bool, stored_score: float | None) -> dict[str, JsonValue]:
    """``{repeat, state, score, rewards, error}`` of a rollout ``view`` (``EvaluationReads.rollout_views``) of an
    evaluation that ``ended`` or not. ``state`` is ``waiting``, ``running``, ``scored`` or ``failed``. ``score`` is a
    number exactly when it is ``scored``, and ``error`` a text exactly when it is ``failed``.

    ``stored_score`` is the rollout's score in the result of a finished evaluation, or None. It answers for a rollout
    that the queue no longer holds; its ``rewards`` are then None. A rollout that an ended evaluation never ran is
    ``failed``."""
    state, score, error = view["state"], view["score"], view["error"]
    rewards: JsonValue = view["rewards"]
    if state in ("assigned", "running"):
        state = "running"
    elif isinstance(score, int | float):
        state = "scored"
    elif state in ("finished", "failed"):
        state = "failed"
    elif not ended:
        state = "waiting"
    elif stored_score is not None:
        state, score = "scored", stored_score
    else:
        state, error = "failed", "the rollout has no score, and Reef keeps no more of it"
    return {
        "repeat": view["repeat"],
        "state": state,
        "score": score if state == "scored" else None,
        "rewards": rewards if state == "scored" else None,
        "error": (
            shown_end(str(error or "the rollout gave no score"), MAX_ERROR_CHARACTERS) if state == "failed" else None
        ),
    }


def rollout(
    dispatcher: Dispatcher,
    reads: EvaluationReads,
    credential: RoundCredential,
    script: RoundPhase,
    key: str,
    task_index: int,
    repeat: int,
    *,
    messages: bool = False,
) -> dict[str, JsonValue]:
    """What rollout ``repeat`` of the task at ``task_index`` of the evaluation ``key`` of ``script`` left.

    The fields of ``rollout_result``, ``task`` and ``task_index``, and the texts that Reef keeps of the rollout's last
    attempt that called a model: ``reply``, the agent's last reply with text, or None, and ``verifier_calls``, the first
    ``MAX_VERIFIER_CALLS`` model calls that the task's verifier wrote to ``/logs/verifier/judge/calls.jsonl``, each
    ``{label, reply}``.

    With ``messages``, also ``messages``, the conversation of the agent's last answered call in that attempt: the
    messages of its request and then its reply (``call_view``), or None without such a call, and ``messages_left_out``,
    the number of its oldest messages that ``newest_messages`` left out. A call that a harness makes to title the
    session (``is_title_generation_call``) is no call of the agent here. ``MissingResourceError`` for a rollout that
    the evaluation does not have."""
    stored = filed_evaluation(dispatcher, credential, script, key)
    request, scenario = stored.request, credential.scenario
    if not (0 <= task_index < len(request.task_names) and 0 <= repeat < request.rollouts_per_task):
        raise MissingResourceError(f"the evaluation {key!r} has no rollout {task_index}/{repeat}")
    results = rollout_results(reads, scenario, stored, task_index * request.rollouts_per_task + repeat, 1)
    if not results:
        raise MissingResourceError(f"Reef no longer keeps the evaluation {key!r}")
    place = reads.call_store(scenario)
    calls, verifier = (
        rollout_call_metadata(place, scenario, stored.evaluation_id, task_index, repeat, caller)
        for caller in ("agent", "verifier")
    )
    # The calls come in attempt order, so the last call names the last attempt that made one.
    attempt = max((made[-1][1].attempt for made in (calls, verifier) if made), default=0)
    reply: str | None = None
    conversation: list[dict[str, Any]] | None = None
    # The newest call first. Each call holds its whole conversation, so no other one is read than these fields need.
    for item, summary in reversed(calls):
        if summary.attempt != attempt or (reply and (conversation is not None or not messages)):
            break
        call = kept_call(place, item) if summary.status == 200 else None
        view = None if call is None else answered_view(scenario, stored.evaluation_id, call)
        if call is None or view is None or is_title_generation_call(call):
            continue
        reply = reply or shown_end(str(view["reply"]), MAX_REPLY_CHARACTERS)
        if conversation is None:
            conversation = [*view["messages"], view["reply_message"]]
    judged: list[JsonValue] = []
    for item, summary in [made for made in verifier if made[1].attempt == attempt][:MAX_VERIFIER_CALLS]:
        call = kept_call(place, item)
        view = None if call is None else answered_view(scenario, stored.evaluation_id, call)
        text = None if view is None else shown_end(str(view["reply"]), MAX_REPLY_CHARACTERS)
        label = None if summary.label is None else redact_secret_shaped(summary.label)
        judged.append({"label": label, "reply": text})
    left: dict[str, JsonValue] = {
        "task": request.task_names[task_index],
        "task_index": task_index,
        **results[0],
        "reply": reply or None,
        "verifier_calls": judged,
    }
    if messages:
        newest = None if conversation is None else newest_messages(conversation)
        left["messages"] = newest
        left["messages_left_out"] = 0 if newest is None else len(conversation or []) - len(newest)
    return left


def kept_call(place: tuple[DataStore, str] | None, item: StoredItem) -> EvaluationCall | None:
    """The call of ``item`` with its bodies, or None for one that was removed since ``place``, the data store and the
    owner, listed it."""
    stored = None if place is None else place[0].read(place[1], item.item_id)
    return None if stored is None else stored_evaluation_call(stored)


def answered_view(scenario: str, evaluation_id: str, call: EvaluationCall) -> dict[str, Any] | None:
    """``call_view`` of ``call``; None for a call without a reply."""
    return call_view(call_record(scenario, evaluation_id, call)) if call.summary.status == 200 else None


def shown_end(text: str, limit: int) -> str:
    """The last ``limit`` characters of ``text`` without its credentials (``redact_secret_shaped``), as a script reads
    it, which may show it to a model outside Reef. The cut comes last: a credential that lost its start has no shape.
    """
    return redact_secret_shaped(text)[-limit:]


def newest_messages(messages: Sequence[Mapping[str, Any]]) -> list[JsonValue]:
    """The newest of ``messages``, in their order: as many as ``MAX_MESSAGES_CHARACTERS`` of JSON hold without a gap.

    Each text in a message, also in the arguments of its tool calls, has at most its last
    ``MAX_MESSAGE_TEXT_CHARACTERS`` first, so that one long file or tool result does not push out the other messages.
    """
    newest: list[JsonValue] = []
    size = 0
    for message in reversed(messages):
        short = short_texts(message)
        # Two characters separate two messages of the answer.
        size += len(json.dumps(short)) + 2
        if size > MAX_MESSAGES_CHARACTERS:
            break
        newest.append(short)
    return newest[::-1]


def short_texts(value: Any) -> Any:
    """The JSON value ``value`` with the ``shown_end`` of each text in it, also of its names, at any depth: at most
    ``MAX_MESSAGE_TEXT_CHARACTERS``."""
    if isinstance(value, str):
        return shown_end(value, MAX_MESSAGE_TEXT_CHARACTERS)
    if isinstance(value, Mapping):
        shown: dict[str, Any] = {}
        counts: dict[str, int] = {}
        for name, item in value.items():
            name = unused = short_texts(name)
            # Two names can become the same text: the next ones get a number.
            while unused in shown:
                counts[name] = counts.get(name, 1) + 1
                unused = f"{name} ({counts[name]})"
            shown[unused] = short_texts(item)
        return shown
    if isinstance(value, list):
        return [short_texts(item) for item in value]
    return value


__all__ = ["evaluate", "evaluation", "rollout"]
