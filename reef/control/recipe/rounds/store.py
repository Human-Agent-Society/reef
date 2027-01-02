"""Persistence store for a scenario's recipe runs and of the rounds of each run (RFC #2370).

A scenario runs at most one recipe at a time: a recipe run (``RecipeRun``) holds the recipe directory's source, the
config of the run, and its state. ``ScenarioRecipeRuns`` keeps the runs in the scenario's store of state documents
``recipe-runs``; ``ScenarioRounds`` keeps the rounds of one run there, the state of each of its scripts (``state``
for ``src``, ``tests_state`` for ``tests``), the fingerprint of the training request of each ``train`` key, the
evaluation of each ``evaluate`` key of a script, the plan of each ``register_set`` and ``register_tasks`` key, the
summary of each decided round, the files that the last decided round carried, and what the scripts of the newest rounds
printed. The round loop (``reef.control.recipe.rounds.loop``) opens, moves and decides the rounds; the round routes
(``reef.control.api.routes.recipe_rounds``) serve the scripts. Value types live in
``reef.control.recipe.rounds.models``.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import get_args

from reef.control.recipe.rounds.models import (
    KEPT_OUTPUT_ROUNDS,
    MAX_STATE_VALUE_BYTES,
    OPEN_RUN_KEY_PREFIX,
    OPEN_RUNS_INDEX_KEY,
    RUN_ID_PATTERN,
    RUN_KEY_PREFIX,
    RUNS_STORE_NAME,
    FiledEvaluation,
    RecipeRun,
    RoundAttempt,
    RoundRecord,
    RoundResume,
    RoundStage,
    RoundStoreError,
    RunConflictError,
    RunState,
    SetPlan,
    StateNamespace,
    TaskSetPlan,
    check_reason,
    state_key,
)
from reef.control.scenario.scenario import RunReports, Scenario
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundPhase
from reef.core.recipe_rounds.round_values import RoundSummary
from reef.core.work.recipe_rounds import RoundOutput
from reef.protocol.base import JsonValue, json_copy
from reef.storage.scenario.evaluations import StoredEvaluation
from reef.storage.scenario.state_documents import StateStore, StateStoreReads

RECIPE_RUNS_LOCK = threading.Lock()
SCENARIO_RUNS_GENERATION: dict[str, int] = {}
GLOBAL_RUNS_STATE = {"generation": 0}


def note_runs_changed(scenario: str | None) -> None:
    """Advance the in-memory run generation so ``RoundLoop`` re-checks modified scenarios."""
    with RECIPE_RUNS_LOCK:
        if scenario is None:
            GLOBAL_RUNS_STATE["generation"] += 1
        else:
            SCENARIO_RUNS_GENERATION[scenario] = SCENARIO_RUNS_GENERATION.get(scenario, 0) + 1


def runs_generation(scenario: str) -> tuple[int, int]:
    """Return ``(scenario_generation, global_generation)`` for ``scenario``."""
    with RECIPE_RUNS_LOCK:
        return SCENARIO_RUNS_GENERATION.get(scenario, 0), GLOBAL_RUNS_STATE["generation"]


def read_run(store: StateStoreReads, run_id: str) -> RecipeRun | None:
    """The run ``run_id`` in ``store``, a scenario's store of state documents ``recipe-runs``, or None when it holds no such run."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        return None
    document = store.state_document(f"{RUN_KEY_PREFIX}{run_id}")
    return None if document is None else RecipeRun.from_document(json.loads(document))


def read_newest_rounds(store: StateStoreReads, run_id: str, count: int) -> tuple[RoundRecord, ...]:
    """The records of the ``count`` highest rounds of the run ``run_id`` in ``store``, a scenario's store of state
    documents ``recipe-runs``, in increasing order of round; ``count`` is from 1."""
    documents = store.latest_state_documents(prefix=f"{RUN_KEY_PREFIX}{run_id}/round/", count=count)
    return tuple(RoundRecord.from_document(json.loads(document)) for document in documents.values())


class ScenarioRecipeRuns:
    """The recipe runs of one scenario, in the scenario's store of state documents ``recipe-runs``: one record for each run.

    At most one record has the state ``running``: ``start`` checks it under the scenario's lock, which the caller holds
    around each call. ``reports`` is the loaded scenario's ``run_reports``.
    """

    def __init__(self, store: StateStore, reports: RunReports, *, scenario: str | None = None) -> None:
        self.store = store
        self.reports = reports
        self.scenario = scenario

    def read(self, run_id: str) -> RecipeRun | None:
        """The run ``run_id``, or None when the scenario has no such run."""
        return read_run(self.store, run_id)

    def ensure_open_index(self) -> None:
        """Backfill the ``open-run/`` index once for stores written before the index existed."""
        if self.store.state_document(OPEN_RUNS_INDEX_KEY) is not None:
            return
        for run in self.runs():
            if run.state == "running":
                self.store.write_state_document(key=f"{OPEN_RUN_KEY_PREFIX}{run.run_id}", document="1")
                continue
            record = ScenarioRounds(self.store, run.run_id).current()
            if record is not None and record.stage != "decided":
                self.store.write_state_document(key=f"{OPEN_RUN_KEY_PREFIX}{run.run_id}", document="1")
        self.store.write_state_document(key=OPEN_RUNS_INDEX_KEY, document="1")

    def open_runs(self) -> list[RecipeRun]:
        """Runs that are ``running`` or have not yet been marked closed after ending."""
        self.ensure_open_index()
        keys = self.store.state_document_keys(prefix=OPEN_RUN_KEY_PREFIX)
        runs = (self.read(key.removeprefix(OPEN_RUN_KEY_PREFIX)) for key in keys)
        return [run for run in runs if run is not None]

    def mark_closed(self, run_id: str) -> None:
        """Remove an ended run from the ``open-run/`` index once its open round is decided."""
        self.ensure_open_index()
        self.store.delete_state_document(key=f"{OPEN_RUN_KEY_PREFIX}{run_id}")
        note_runs_changed(self.scenario)

    def running(self) -> RecipeRun | None:
        """The run whose state is ``running``, or None. Each start and end writes one run's record and nothing else,
        so this record alone says which run runs: no second document can disagree with it."""
        return next((run for run in self.open_runs() if run.state == "running"), None)

    def require_no_run(self) -> None:
        """Raise ``RunConflictError`` while a run runs."""
        running = self.running()
        if running is not None:
            raise RunConflictError(f"the scenario runs recipe run {running.run_id}: stop it first")

    def need_steps(self) -> bool:
        """Whether the round loop still has a step to take on the scenario: a run runs, or a run that ended keeps a
        round that is not decided, whose trial the loop cancels (``RoundLoop.close``)."""
        for run in self.open_runs():
            if run.state == "running":
                return True
            record = ScenarioRounds(self.store, run.run_id).current()
            if record is not None and record.stage != "decided":
                return True
        return False

    def runs(self) -> list[RecipeRun]:
        """Every run of the scenario, in the order of their IDs."""
        # The rounds of a run are nested under the key of its record. They are many, and some documents are large.
        documents = self.store.state_documents(prefix=RUN_KEY_PREFIX, nested=False)
        return [RecipeRun.from_document(json.loads(document)) for document in documents.values()]

    def start(
        self,
        source: str,
        target: str,
        config: dict[str, JsonValue],
        *,
        actions: Iterable[str] = (),
        objectives: Sequence[str] = (),
        report_schema: dict[str, JsonValue] | None = None,
        name: str | None = None,
        version: str | None = None,
        deadline: float | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> RecipeRun:
        """Start a run of the recipe source ``source``, which trains the component ``target``, with ``config``, and
        permits ``src`` the ``actions`` and the ``objectives``. While it runs, Reef takes only reports that match
        ``report_schema``, or every report for None. ``name`` and ``version`` are those of the recipe's manifest.
        The round loop ends the run at ``deadline``, a Unix time. ``labels`` are checked labels of the caller.
        ``RunConflictError`` while a run runs."""
        self.require_no_run()
        run = RecipeRun(
            uuid.uuid4().hex,
            source,
            target,
            config,
            actions=tuple(sorted(actions)),
            objectives=tuple(objectives),
            report_schema=report_schema,
            name=name,
            version=version,
            started_at=time.time(),
            deadline=deadline,
            labels=dict(labels or {}),
        )
        return self.write(run)

    def end(self, run: RecipeRun, state: RunState, reason: str, *, commit_number: int | None = None) -> RecipeRun:
        """End ``run``, the run that runs, in ``state`` with ``reason``; ``RunConflictError`` for a run that ended.
        ``commit_number`` is the scenario's present one."""
        stored = self.read(run.run_id)
        if stored is None or stored.state != "running":
            raise RunConflictError(f"recipe run {run.run_id} does not run")
        return self.write(
            replace(stored, state=state, reason=reason, ended_at=time.time(), ended_commit=commit_number)
        )

    def write(self, run: RecipeRun) -> RecipeRun:
        """Index ``run`` as open, store it under its ID, and return it. The index entry comes first: a stop between the
        two writes leaves an entry without a run, which ``open_runs`` skips, never a run that no entry finds. The next
        report reads the runs again (``running_report_schema``), also when a write fails."""
        self.reports.is_known, self.reports.schema = False, None
        self.ensure_open_index()
        self.store.write_state_document(key=f"{OPEN_RUN_KEY_PREFIX}{run.run_id}", document="1")
        self.store.write_state_document(key=f"{RUN_KEY_PREFIX}{run.run_id}", document=json.dumps(run.document()))
        note_runs_changed(self.scenario)
        return run


class ScenarioRounds:
    """The rounds of one recipe run, the state of its two scripts, the summary of each decided round, the files that
    the last decided round carried and the output of the newest rounds, in the scenario's store of state documents
    ``recipe-runs``.

    The current round is the record of the highest round. Each round keeps one record, of its latest attempt, with the
    times and the error of each earlier one. The caller holds the scenario's lock around each call.
    """

    def __init__(self, store: StateStore, run_id: str) -> None:
        self.store = store
        self.run_id = run_id
        self.prefix = f"{RUN_KEY_PREFIX}{run_id}/"

    def current(self) -> RoundRecord | None:
        """The record of the highest round, or None before the first round opens."""
        return next(iter(self.newest(1)), None)

    def newest(self, count: int) -> tuple[RoundRecord, ...]:
        """The records of the ``count`` highest rounds, in increasing order of round; ``count`` is from 1."""
        return read_newest_rounds(self.store, self.run_id, count)

    def read(self, round: int) -> RoundRecord | None:
        """The record of ``round``, or None when the run opened no such round."""
        document = self.store.state_document(f"{self.prefix}round/{round:09d}")
        return None if document is None else RoundRecord.from_document(json.loads(document))

    def open(
        self,
        round: int,
        attempt: int,
        start_artifact: str | None,
        serving_artifact: str | None,
        *,
        error: str | None = None,
    ) -> RoundRecord:
        """Open ``attempt`` of ``round`` in the ``src`` stage, and return its record. ``error`` says why the attempt
        before it failed: one write ends that attempt and opens this one.

        The round is the current round with the next attempt (the current attempt did not decide), or the round after
        a decided current round with attempt 1; the first round is round 0, attempt 1. ``RoundStoreError`` otherwise.
        A new round also removes the outputs that are too old now (``drop_old_outputs``).
        """
        current = self.current()
        now = time.time()
        attempts: tuple[RoundAttempt, ...] = ()
        if current is None:
            expected = (0, 1)
        elif current.stage == "decided":
            expected = (current.round + 1, 1)
        else:
            expected = (current.round, current.attempt + 1)
            attempts = current.ending(now, error).attempts
        if (round, attempt) != expected:
            raise RoundStoreError(f"the next round to open is round {expected[0]}, attempt {expected[1]}")
        if attempt == 1:
            # Before the write: a stop in between leaves a round to open, whose next try removes the rest.
            self.drop_old_outputs(round)
        attempts = (*attempts, RoundAttempt(attempt, now))
        return self.write(RoundRecord(round, attempt, "src", start_artifact, serving_artifact, attempts=attempts))

    def end_attempt(self, record: RoundRecord, error: str) -> RoundRecord:
        """Keep that the attempt of ``record``, the current record, ended with ``error``, and that no other follows. An
        attempt that ended already keeps its end."""
        ended = record.ending(time.time(), error)
        return record if ended == record else self.write(ended)

    def advance(self, record: RoundRecord, stage: RoundStage, *, error: str | None = None) -> RoundRecord:
        """Move ``record``, the current record, to ``stage``: ``src`` to ``tests`` or ``decided``, ``tests`` to
        ``decided``. ``decided`` ends the attempt, with ``error`` when control cancelled it. ``RoundStoreError`` for
        another move or a record that is not current."""
        order = get_args(RoundStage)
        if self.current() != record or order.index(stage) <= order.index(record.stage):
            raise RoundStoreError(f"round {record.round} cannot move from {record.stage} to {stage}")
        if stage == "decided":
            now = time.time()
            return self.write(replace(record.ending(now, error), stage=stage, decided_at=now))
        return self.write(replace(record, stage=stage))

    def propose(self, record: RoundRecord, artifact_id: str) -> RoundRecord:
        """Add ``artifact_id`` to the candidates of ``record``, the current record; a repeat changes nothing."""
        if artifact_id in record.candidates:
            return record
        return self.write(replace(record, candidates=(*record.candidates, artifact_id)))

    def begin_activation(self, record: RoundRecord, commit_number: int) -> RoundRecord:
        """Keep ``commit_number``, the scenario's present one, in ``record``, the current record: control now begins to
        activate the round's choice."""
        return self.write(replace(record, activation_commit=commit_number))

    def resume_when(self, record: RoundRecord, resume: RoundResume) -> RoundRecord:
        """Set ``resume`` as the condition of the round after ``record``, the current record; a later call replaces
        it."""
        return self.write(replace(record, resume=resume))

    def finish(self, record: RoundRecord, reason: str) -> RoundRecord:
        """Finish the run with ``reason`` once ``record``, the current record, is decided; a later call replaces the
        reason."""
        return self.write(replace(record, finish_reason=check_reason(reason)))

    def filed_request(self, key: str) -> str | None:
        """The fingerprint (``fingerprint_of``) of the training request that the ``train`` action ``key`` of the run
        filed, or None when it filed none."""
        return self.store.state_document(f"{self.prefix}train/{key}")

    def write_filed_request(self, key: str, fingerprint: str) -> None:
        """Keep ``fingerprint`` as that of the training request of the ``train`` action ``key``."""
        self.store.write_state_document(key=f"{self.prefix}train/{key}", document=fingerprint)

    def filed_evaluation(self, script: RoundPhase, key: str) -> FiledEvaluation | None:
        """What ``script`` filed under ``key`` in the run before and after its start, or None when it filed nothing."""
        document = self.store.state_document(f"{self.prefix}evaluation/{script}/{key}")
        return None if document is None else FiledEvaluation.from_document(json.loads(document))

    def write_filed_evaluation(self, script: RoundPhase, key: str, filed: FiledEvaluation) -> None:
        """Keep ``filed`` as the evaluation that ``script`` starts with ``key``."""
        document = json.dumps(filed.document())
        self.store.write_state_document(key=f"{self.prefix}evaluation/{script}/{key}", document=document)

    def drop_filed_evaluation(self, script: RoundPhase, key: str) -> None:
        """Forget what ``script`` filed under ``key``: its start was refused."""
        self.store.delete_state_document(key=f"{self.prefix}evaluation/{script}/{key}")

    def set_plan(self, key: str, set_name: str) -> SetPlan | None:
        """The plan that a call of the ``register_set`` action ``key`` of the run kept for the set ``set_name``."""
        document = self.store.state_document(f"{self.prefix}set/{key}/{set_name}")
        return self.earlier_set_plan(key) if document is None else SetPlan.from_document(json.loads(document))

    def earlier_set_plan(self, key: str) -> SetPlan | None:
        """The one plan that an earlier release kept for the ``register_set`` action ``key``, or None."""
        document = self.store.state_document(f"{self.prefix}set/{key}")
        return None if document is None else SetPlan.from_document(json.loads(document))

    def write_set_plan(self, key: str, plan: SetPlan) -> None:
        """Keep ``plan`` of a call of the ``register_set`` action ``key``. Each call plans a set name of its own."""
        document = json.dumps(plan.document())
        if len(document.encode()) > MAX_STATE_VALUE_BYTES:
            raise ValueError("the request skips more records than one set plan holds: register fewer records")
        self.store.write_state_document(key=f"{self.prefix}set/{key}/{plan.set_name}", document=document)

    def task_set_plan(self, key: str) -> TaskSetPlan | None:
        """The plan of the ``register_tasks`` action ``key`` of the run, or None before its first call stored one."""
        document = self.store.state_document(f"{self.prefix}tasks/{key}")
        return None if document is None else TaskSetPlan.from_document(json.loads(document))

    def write_task_set_plan(self, key: str, plan: TaskSetPlan) -> None:
        """Keep ``plan`` as the plan of the ``register_tasks`` action ``key``."""
        document = json.dumps(plan.document())
        if len(document.encode()) > MAX_STATE_VALUE_BYTES:
            raise ValueError("the request names more tasks than one plan holds: register fewer tasks")
        self.store.write_state_document(key=f"{self.prefix}tasks/{key}", document=document)

    def write(self, record: RoundRecord) -> RoundRecord:
        """Store ``record`` as the record of its round, and return it."""
        key = f"{self.prefix}round/{record.round:09d}"
        self.store.write_state_document(key=key, document=json.dumps(record.document()))
        return record

    def write_summary(self, summary: RoundSummary) -> None:
        """Store the summary of the decided round ``summary.round``, which later rounds read (``summaries``)."""
        key = f"{self.prefix}summary/{summary.round:09d}"
        self.store.write_state_document(key=key, document=json.dumps(summary.document(for_tests=True)))

    def summary(self, round: int) -> RoundSummary | None:
        """The summary of ``round``, or None while it is not decided."""
        document = self.store.state_document(f"{self.prefix}summary/{round:09d}")
        return None if document is None else RoundSummary.from_document(json.loads(document))

    def summaries(self) -> tuple[RoundSummary, ...]:
        """The summary of each decided round, in increasing order of round."""
        documents = self.store.state_documents(prefix=f"{self.prefix}summary/")
        return tuple(RoundSummary.from_document(json.loads(document)) for document in documents.values())

    def write_carry(self, carry: str | None) -> None:
        """Store ``carry``, the base64 of the files that the last decided round carried; None removes them."""
        if carry is None:
            self.store.delete_state_document(key=f"{self.prefix}carry")
            return
        self.store.write_state_document(key=f"{self.prefix}carry", document=carry)

    def carry(self) -> str | None:
        """The files that the last decided round carried (``write_carry``), or None."""
        return self.store.state_document(f"{self.prefix}carry")

    def write_output(self, record: RoundRecord, output: RoundOutput) -> None:
        """Store ``output``, what the scripts of the attempt of ``record`` printed. An attempt that has an output keeps
        it. ``open`` removes it once ``KEPT_OUTPUT_ROUNDS`` newer rounds opened."""
        key = f"{self.prefix}output/{record.round:09d}/{record.attempt}"
        if self.store.state_document(key) is None:
            self.store.write_state_document(key=key, document=json.dumps(output.document()))

    def drop_old_outputs(self, newest_round: int) -> None:
        """Remove the output of each round before the ``KEPT_OUTPUT_ROUNDS`` rounds that end with ``newest_round``."""
        prefix = f"{self.prefix}output/"
        for key in self.store.state_document_keys(prefix=prefix):
            if int(key.removeprefix(prefix).split("/")[0]) <= newest_round - KEPT_OUTPUT_ROUNDS:
                self.store.delete_state_document(key=key)

    def output_attempts(self, round: int) -> list[int]:
        """The attempts of ``round`` whose output Reef keeps, in increasing order."""
        prefix = f"{self.prefix}output/{round:09d}/"
        return sorted(int(key.removeprefix(prefix)) for key in self.store.state_document_keys(prefix=prefix))

    def output(self, round: int, attempt: int) -> RoundOutput | None:
        """What the scripts of ``attempt`` of ``round`` printed (``write_output``), or None when Reef keeps none."""
        document = self.store.state_document(f"{self.prefix}output/{round:09d}/{attempt}")
        return None if document is None else RoundOutput.from_document(json.loads(document))

    def read_state(self, namespace: StateNamespace, key: str) -> JsonValue:
        """The value of ``key`` in ``namespace``, or None when it holds none."""
        document = self.store.state_document(self.prefix + state_key(namespace, key))
        return None if document is None else json.loads(document)

    def state_keys(self, namespace: StateNamespace) -> list[str]:
        """The keys of ``namespace``, in increasing order."""
        prefix = f"{self.prefix}{namespace}/"
        return [key.removeprefix(prefix) for key in self.store.state_document_keys(prefix=prefix)]

    def write_state(self, namespace: StateNamespace, key: str, value: JsonValue) -> None:
        """Store the JSON ``value`` under ``key`` of ``namespace``; None removes the key."""
        if value is None:
            self.store.delete_state_document(key=self.prefix + state_key(namespace, key))
            return
        document = json.dumps(json_copy(value), allow_nan=False)
        if len(document.encode()) > MAX_STATE_VALUE_BYTES:
            raise RequestStatusError(
                "a state value is at most 1 MiB of JSON",
                code="limit_exceeded",
                status=413,
                max_body_bytes=MAX_STATE_VALUE_BYTES,
            )
        self.store.write_state_document(key=self.prefix + state_key(namespace, key), document=document)


def scenario_recipe_runs(current: Scenario) -> ScenarioRecipeRuns:
    """The recipe runs of the scenario ``current``. The caller holds the scenario's lock."""
    return ScenarioRecipeRuns(current.store.states.open(RUNS_STORE_NAME), current.run_reports, scenario=current.name)


def running_report_schema(current: Scenario) -> dict[str, JsonValue] | None:
    """The JSON Schema that the running run of ``current`` checks reports with, or None when no run runs or its recipe
    names none. The first call after a load or a change of a run reads the store; the others read memory. Only the
    process that runs control may call it, since it alone changes the runs. The caller holds the scenario's lock."""
    reports = current.run_reports
    if not reports.is_known:
        run = scenario_recipe_runs(current).running()
        reports.schema = None if run is None else run.report_schema
        reports.is_known = True
    return reports.schema


def scenario_recipe_rounds(current: Scenario, run_id: str) -> ScenarioRounds:
    """The rounds of the run ``run_id`` of the scenario ``current``. The caller holds the scenario's lock."""
    return ScenarioRounds(current.store.states.open(RUNS_STORE_NAME), run_id)


def round_evaluation(
    current: Scenario, rounds: ScenarioRounds, script: RoundPhase, key: str
) -> StoredEvaluation | None:
    """The evaluation that ``script`` started with ``key`` in the run of ``rounds``, a run of ``current``. None when it
    started none, or when the scenario no longer keeps it. The caller holds the scenario's lock."""
    filed = rounds.filed_evaluation(script, key)
    if filed is None or filed.evaluation_id is None:
        return None
    return current.store.evaluations.read(filed.evaluation_id)
