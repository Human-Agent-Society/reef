"""The store of a scenario's recipe runs and of the rounds of each run (RFC #2370).

A scenario runs at most one recipe at a time: a recipe run (``RecipeRun``) holds the recipe directory's source, the
config of the run, and its state. ``ScenarioRecipeRuns`` keeps the runs in the scenario's task store
``recipe-runs``; ``ScenarioRounds`` keeps the rounds of one run there, the state of each of its scripts (``state``
for ``src``, ``tests_state`` for ``tests``), the fingerprint of the training request of each ``train`` key, the
evaluation of each ``evaluate`` key of a script, the plan of each ``register_set`` and ``register_tasks`` key, the summary of each decided round and the files that the last decided round carried. The round loop (``reef.control.recipe.round_loop``) opens, moves and decides the rounds; the round
routes (``reef.control.api.routes.recipe_rounds``) serve the scripts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, get_args

from reef.control.scenario.scenario import RunReports, Scenario
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundPhase
from reef.core.recipe_rounds.round_values import RoundSummary
from reef.protocol.base import JsonValue, ReefError, canonical_json, json_copy, object_copy
from reef.storage.data.tasks import TaskStore
from reef.storage.scenario.evaluations import StoredEvaluation

RUNS_STORE_NAME = "recipe-runs"
#: A Unix time that never comes: the start of the year 10000 (``RoundResume.document``).
NEVER = 253402300800
RunState = Literal["running", "finished", "stopped", "failed"]
RoundStage = Literal["src", "tests", "decided"]
StateNamespace = Literal["state", "tests_state"]
STATE_KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
#: The most bytes of the JSON of one state value.
MAX_STATE_VALUE_BYTES = 1 << 20
#: The most candidates that the src of one round proposes.
MAX_CANDIDATES = 64
RUN_KEY_PREFIX = "run/"
#: The most characters of the reason of a ``finish``.
MAX_REASON_CHARACTERS = 1000


class RoundStoreError(ReefError, ValueError):
    """A change of the rounds that breaks their order: a round that is not the next one, or a stage out of turn."""


@dataclass(frozen=True)
class RoundResume:
    """When the round after a decided round opens: the condition that a script of the round set (``resume_when``).

    Values: exactly one of three conditions.

    - ``new_records`` is an integer from 1 and ``after_sequence`` an integer from 0, an append sequence of the
      scenario's records: the script's own cursor, or the sequence of the newest record when the script asked. The
      next round opens once at least ``new_records`` records come after it. ``request_type`` is None, or a record type,
      such as ``report``: only the records of that type count. ``retained_before`` and ``lost_before`` are None, or
      integers from 0 when the condition counts every record from the call: the records that the scenario kept, and
      the count of its records that retention had removed (``RecordLoss.record_count``), when the script asked.
      Retention removes the oldest records first, so of the records that it removes after the call, the first
      ``retained_before`` are older ones, and the others came after the call: they count too. Without them, only the
      records that the scenario keeps count.
    - ``at`` is a finite positive Unix time in seconds: the next round opens at or after it.
    - ``done`` is the key of a ``train`` action of the run, of an evaluation that ``script`` started, or of both: the
      next round opens once each of them ended, in success or failure. ``script`` is None when ``done`` names a
      training alone.

    ``after_sequence`` and ``request_type`` are None when ``new_records`` is, and ``script`` when ``done`` is.
    Purpose: the resume route makes it; the round loop reads it before it opens the next round.
    """

    new_records: int | None = None
    after_sequence: int | None = None
    retained_before: int | None = None
    lost_before: int | None = None
    request_type: str | None = None
    at: float | None = None
    done: str | None = None
    script: RoundPhase | None = None

    def __post_init__(self) -> None:
        if sum(value is not None for value in (self.new_records, self.at, self.done)) != 1:
            raise ValueError("resume_when takes exactly one of new_records, at and done")
        if self.new_records is not None and not is_whole(self.new_records, 1):
            raise ValueError("new_records is an integer from 1")
        if (self.after_sequence is None) != (self.new_records is None):
            raise RoundStoreError("after_sequence comes with new_records alone")
        if self.request_type is not None and (self.new_records is None or not isinstance(self.request_type, str)):
            raise RoundStoreError("request_type is the name of a record type, beside new_records")
        if (self.retained_before is None) != (self.lost_before is None):
            raise RoundStoreError("retained_before and lost_before come together")
        if self.retained_before is not None and (self.new_records is None or self.request_type is not None):
            raise RoundStoreError("retained_before and lost_before come with new_records of every record type")
        counts = (self.after_sequence, self.retained_before, self.lost_before)
        if not all(count is None or is_whole(count, 0) for count in counts):
            raise RoundStoreError("after_sequence, retained_before and lost_before are integers from 0")
        if self.at is not None and (
            isinstance(self.at, bool) or not isinstance(self.at, (int, float)) or not math.isfinite(self.at)
        ):
            raise ValueError("at is a Unix time in seconds")
        if self.at is not None and self.at <= 0:
            raise ValueError("at is a positive Unix time in seconds")
        if self.done is not None and not STATE_KEY_PATTERN.fullmatch(self.done):
            raise ValueError("done is the key of a train or evaluate action of the run")
        if self.script is not None and (self.done is None or self.script not in get_args(RoundPhase)):
            raise RoundStoreError("script is src or tests, beside done")

    def document(self) -> dict[str, JsonValue]:
        """The condition as the JSON object that the store keeps: its one condition, with the three counts beside
        ``new_records``."""
        if self.new_records is not None:
            document: dict[str, JsonValue] = {"new_records": self.new_records, "after_sequence": self.after_sequence}
            if self.request_type is not None:
                document["request_type"] = self.request_type
            if self.retained_before is not None:
                document.update(retained_before=self.retained_before, lost_before=self.lost_before)
            return document
        if self.at is not None:
            return {"at": self.at}
        if self.script is not None:
            # A release without evaluations reads "at" alone. Its run waits until the newer release is back, and does
            # not open the round while the evaluation runs, as it would with "done".
            return {"evaluation": self.done, "script": self.script, "at": NEVER}
        return {"done": self.done}

    def answer(self) -> dict[str, JsonValue]:
        """The condition as the JSON object that the round routes answer: ``document``, without the ``at`` that it adds
        for an evaluation. That time never comes and is for an older release alone."""
        document = self.document()
        if self.script is not None:
            document.pop("at")
        return document

    @classmethod
    def from_document(cls, document: JsonValue) -> RoundResume:
        """The condition of ``document``, an object that ``document`` made."""
        if not isinstance(document, dict):
            raise RoundStoreError("a stored resume condition is an object")
        at, done = document.get("at"), document.get("done")
        if "evaluation" in document:
            at, done = None, document["evaluation"]
        new_records, after_sequence, retained_before, lost_before = (
            None if document.get(name) is None else require_int(document[name])
            for name in ("new_records", "after_sequence", "retained_before", "lost_before")
        )
        return cls(
            new_records=new_records,
            after_sequence=after_sequence,
            retained_before=retained_before,
            lost_before=lost_before,
            request_type=optional_text(document.get("request_type")),
            at=None if at is None else float(require_number(at)),
            done=optional_text(done),
            script=None if document.get("script") is None else round_phase_of(document["script"]),
        )


def fingerprint_of(request: Mapping[str, JsonValue]) -> str:
    """The SHA-256 hex of the canonical JSON of ``request``: two requests with the same JSON have the same one. An
    action stores it with what it writes, so a repeat of its key can tell the same request from another."""
    return hashlib.sha256(canonical_json(dict(request)).encode()).hexdigest()


@dataclass(frozen=True)
class FiledEvaluation:
    """The evaluation that a script of the run starts with one key.

    Values: ``request`` is the fingerprint of the request (``fingerprint_of``). ``evaluation_id`` is the non-empty ID
    of the evaluation, or None before the start. ``task_names`` holds the item IDs of the tasks that the request chose
    from its benchmark, at least one, or None for a request without a benchmark. Purpose: ``evaluate`` stores it in the
    run before the start, and with the ID after it (``ScenarioRounds.write_filed_evaluation``). A repeat of the key
    compares its fingerprint and finds a start that a stopped call left by its tasks; the reads and the round loop find
    the evaluation by its ID.
    """

    request: str
    evaluation_id: str | None = None
    task_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.request):
            raise RoundStoreError("a filed evaluation's request is a fingerprint of 64 lowercase hexadecimal digits")
        if self.evaluation_id is not None and (not isinstance(self.evaluation_id, str) or not self.evaluation_id):
            raise RoundStoreError("a filed evaluation's ID is a non-empty string or None")
        if self.task_names is not None and not (
            self.task_names and all(isinstance(name, str) and name for name in self.task_names)
        ):
            raise RoundStoreError("a filed evaluation's tasks are non-empty item IDs, at least one")

    def chosen(self, request: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """``request`` with the tasks that this one chose."""
        return {**request, **({} if self.task_names is None else {"task_names": [*self.task_names]})}

    def document(self) -> dict[str, JsonValue]:
        """The filing as the JSON object that the store keeps."""
        return self.chosen({"request": self.request, "evaluation_id": self.evaluation_id})

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> FiledEvaluation:
        """The filing of ``document``, an object that ``document`` made."""
        names = document.get("task_names")
        return cls(
            str(document["request"]),
            optional_text(document["evaluation_id"]),
            tuple(str(name) for name in names) if isinstance(names, list) else None,
        )


@dataclass(frozen=True)
class SetPlan:
    """What a ``register_set`` request writes, kept once its records are read and before its first item is written.

    Values: ``request`` is the fingerprint of the request (``fingerprint_of``). ``set_name`` is the non-empty name of
    its trajectory set, which each of its items names. ``records`` is the number of records of the request, from 1;
    ``trajectory_count`` the number of the set's items, from 0; ``skipped`` the distinct records that gave
    no trajectory. ``title`` is the set's title, or None in a plan of a release that did not keep it. Purpose: the
    first call of a request stores it in the run (``ScenarioRounds.write_set_plan``); a later call with the key compares
    its fingerprint, writes the items or the set that a stopped call left unwritten, and answers ``result``; and
    ``registered_set`` finds the set by it.
    """

    request: str
    set_name: str
    records: int
    trajectory_count: int
    skipped: tuple[str, ...]
    title: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.request):
            raise RoundStoreError("a set plan's request is a fingerprint of 64 lowercase hexadecimal digits")
        if not isinstance(self.set_name, str) or not self.set_name:
            raise RoundStoreError("a set plan names its set")
        if not is_whole(self.records, 1) or not is_whole(self.trajectory_count, 0):
            raise RoundStoreError("a set plan counts its records from 1 and its trajectories from 0")
        if len(set(self.skipped)) != len(self.skipped) or not all(
            isinstance(name, str) and name for name in self.skipped
        ):
            raise RoundStoreError("a set plan's skipped are distinct record IDs")
        if self.title is not None and (not isinstance(self.title, str) or not self.title):
            raise RoundStoreError("a set plan's title is a non-empty text or None")

    def result(self) -> dict[str, JsonValue]:
        """What ``register_set`` answers: ``{set, records, trajectory_count, skipped}``."""
        return {
            "set": self.set_name,
            "records": self.records,
            "trajectory_count": self.trajectory_count,
            "skipped": list(self.skipped),
        }

    def document(self) -> dict[str, JsonValue]:
        """The plan as the JSON object that the store keeps."""
        return {"request": self.request, **self.result(), "title": self.title}

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> SetPlan:
        """The plan of ``document``, an object that ``document`` made."""
        return cls(
            str(document["request"]),
            str(document["set"]),
            require_int(document["records"]),
            require_int(document["trajectory_count"]),
            text_tuple(document["skipped"]),
            optional_text(document.get("title")),
        )


@dataclass(frozen=True)
class TaskSetPlan:
    """What a ``register_tasks`` request writes, kept once the request is checked and before it writes anything else.

    Values: ``request`` is the fingerprint of the request (``fingerprint_of``). ``set_name`` is the non-empty name of
    its benchmark. ``tasks`` maps the name of each task of the request to the non-empty ID of its task item, and has
    at least one entry. Purpose: the first call of a request stores it in the run
    (``ScenarioRounds.write_task_set_plan``); a later call with the key compares its fingerprint, writes what a
    stopped call left unwritten, and answers ``result``.
    """

    request: str
    set_name: str
    tasks: Mapping[str, str]

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.request):
            raise RoundStoreError("a task set plan's request is a fingerprint of 64 lowercase hexadecimal digits")
        if not isinstance(self.set_name, str) or not self.set_name:
            raise RoundStoreError("a task set plan names its set")
        if not self.tasks or not all(isinstance(text, str) and text for entry in self.tasks.items() for text in entry):
            raise RoundStoreError("a task set plan maps the name of each task to its item ID")

    def result(self) -> dict[str, JsonValue]:
        """What ``register_tasks`` answers: ``{set, tasks}``."""
        return {"set": self.set_name, "tasks": dict(self.tasks)}

    def document(self) -> dict[str, JsonValue]:
        """The plan as the JSON object that the store keeps."""
        return {"request": self.request, **self.result()}

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> TaskSetPlan:
        """The plan of ``document``, an object that ``document`` made."""
        tasks = document["tasks"]
        if not isinstance(tasks, dict):
            raise RoundStoreError("a stored task set plan's tasks are an object")
        return cls(
            str(document["request"]), str(document["set"]), {name: str(item_id) for name, item_id in tasks.items()}
        )


@dataclass(frozen=True)
class RoundRecord:
    """One attempt of one round of a scenario's recipe, as the round store keeps it.

    Values: ``round`` is an integer from 0 and ``attempt`` an integer from 1. ``stage`` is ``src`` while ``src``
    runs, ``tests`` while the tests run, and ``decided`` after control applied the decision. ``start_artifact`` is
    the training start when the attempt opened, also when it did not serve, and ``serving_artifact`` the active
    artifact then, also while its runtime was stopped (``RoundContext``); each is None while the scenario had none.
    ``candidates`` holds the distinct non-empty artifact IDs that ``src`` proposed, in order, at most
    ``MAX_CANDIDATES``. ``resume`` is the condition of the next round that a script set, or None: the next round
    opens once this round is decided. ``finish_reason`` is the non-empty reason, at most ``MAX_REASON_CHARACTERS``
    long, with which a script finished the run, or None: the run ends as ``finished`` once this round is decided. An
    attempt that fails keeps neither: the next attempt's record starts without them. Purpose: ``ScenarioRounds``
    writes and reads it; the routes check tokens against it, and the round loop reads ``resume`` and
    ``finish_reason``.

    ``activation_commit`` is the scenario's commit number, an integer from 0, when control first began to activate the
    round's choice, or None before it did. Purpose: a decision that runs again, since control stopped
    before the round was decided, reads from it whether the choice went live (``Scenario.was_active``).
    """

    round: int
    attempt: int
    stage: RoundStage
    start_artifact: str | None = None
    serving_artifact: str | None = None
    candidates: tuple[str, ...] = ()
    resume: RoundResume | None = None
    finish_reason: str | None = None
    activation_commit: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.round, bool) or not isinstance(self.round, int) or self.round < 0:
            raise RoundStoreError("a round is an integer from 0")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise RoundStoreError("an attempt is an integer from 1")
        if self.stage not in get_args(RoundStage):
            raise RoundStoreError(f"a round's stage is one of {list(get_args(RoundStage))}")
        if len(self.candidates) > MAX_CANDIDATES:
            raise RoundStoreError(f"a round has at most {MAX_CANDIDATES} candidates")
        if len(set(self.candidates)) != len(self.candidates) or not all(self.candidates):
            raise RoundStoreError("a round's candidates are distinct artifact IDs")
        if self.finish_reason is not None:
            check_reason(self.finish_reason)
        if self.activation_commit is not None and self.activation_commit < 0:
            raise RoundStoreError("a round's activation commit is an integer from 0")

    def document(self) -> dict[str, JsonValue]:
        """The record as the JSON object that the store keeps. ``activation_commit`` is left out while it is None, so
        the scripts of a round, which end before control decides it, never see it."""
        document: dict[str, JsonValue] = {
            "round": self.round,
            "attempt": self.attempt,
            "stage": self.stage,
            "start_artifact": self.start_artifact,
            "serving_artifact": self.serving_artifact,
            "candidates": list(self.candidates),
            "resume": None if self.resume is None else self.resume.document(),
            "finish_reason": self.finish_reason,
        }
        if self.activation_commit is not None:
            document["activation_commit"] = self.activation_commit
        return document

    def answer(self) -> dict[str, JsonValue]:
        """The record as the JSON object that the routes answer: ``document`` with ``RoundResume.answer``."""
        return self.document() | {"resume": None if self.resume is None else self.resume.answer()}

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> RoundRecord:
        """The record of ``document``, an object that ``document`` made."""
        candidates = document["candidates"]
        activation_commit = document.get("activation_commit")
        if not isinstance(candidates, list) or not all(isinstance(item, str) for item in candidates):
            raise RoundStoreError("a stored round's candidates are a list of artifact IDs")
        return cls(
            round=require_int(document["round"]),
            attempt=require_int(document["attempt"]),
            stage=stage_of(document["stage"]),
            start_artifact=optional_text(document["start_artifact"]),
            serving_artifact=optional_text(document["serving_artifact"]),
            candidates=tuple(str(item) for item in candidates),
            # A record of a release before the actions has neither key.
            resume=None if document.get("resume") is None else RoundResume.from_document(document["resume"]),
            finish_reason=optional_text(document.get("finish_reason")),
            activation_commit=None if activation_commit is None else require_int(activation_commit),
        )


class RunConflictError(RequestStatusError):
    """A start of a recipe run while another run of the scenario runs, or a stop of a run that does not run."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="run_conflict", status=409)


@dataclass(frozen=True)
class RecipeRun:
    """One run of a recipe directory on a scenario.

    Values: ``run_id`` is 32 lowercase hexadecimal digits. ``source`` is the SHA-256 of the recipe source that holds
    the directory. ``target`` is the non-empty name of the scenario component that the recipe trains (``target`` of
    its manifest): each candidate of a round is an artifact of it. ``config`` is the manifest's ``config`` with the
    config that started the run merged in. ``actions`` and ``objectives`` are the manifest's ``permissions.actions``,
    sorted, and ``permissions.objectives``: the actions that ``src`` may take and the objectives that ``train`` may
    name. ``report_schema`` is the JSON Schema of client reports that the manifest's ``report`` names, or None for a
    recipe that takes every report. ``state`` is ``running`` until the run ends: ``finished`` (a script finished it),
    ``stopped`` (a person stopped it) or ``failed``. ``reason`` explains an ended run, and is None while it runs.
    Purpose: ``ScenarioRecipeRuns`` keeps it; the run routes answer it, and the round loop runs the running one.
    """

    run_id: str
    source: str
    target: str
    config: dict[str, JsonValue]
    state: RunState = "running"
    reason: str | None = None
    actions: tuple[str, ...] = ()
    objectives: tuple[str, ...] = ()
    report_schema: dict[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise RoundStoreError("a run ID is 32 lowercase hexadecimal digits")
        if not isinstance(self.target, str) or not self.target:
            raise RoundStoreError("a run names the component that its recipe trains")
        if self.state not in get_args(RunState):
            raise RoundStoreError(f"a run's state is one of {list(get_args(RunState))}")
        if (self.state == "running") != (self.reason is None):
            raise RoundStoreError("a run has a reason exactly when it ended")

    def document(self) -> dict[str, JsonValue]:
        """The run as the JSON object that the store keeps and the run routes answer."""
        return {
            "run_id": self.run_id,
            "source": self.source,
            "target": self.target,
            "config": object_copy(self.config),
            "state": self.state,
            "reason": self.reason,
            "actions": list(self.actions),
            "objectives": list(self.objectives),
            "report_schema": None if self.report_schema is None else object_copy(self.report_schema),
        }

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> RecipeRun:
        """The run of ``document``, an object that ``document`` made."""
        config = document["config"]
        if not isinstance(config, dict):
            raise RoundStoreError("a stored run's config is an object")
        # A run of a release before the report schemas has none, and takes every report.
        report_schema = document.get("report_schema")
        if report_schema is not None and not isinstance(report_schema, dict):
            raise RoundStoreError("a stored run's report_schema is an object or null")
        return cls(
            run_id=str(document["run_id"]),
            source=str(document["source"]),
            target=str(document["target"]),
            config=config,
            state=run_state_of(document["state"]),
            reason=optional_text(document["reason"]),
            # A run of a release before the actions permits none.
            actions=text_tuple(document.get("actions", [])),
            objectives=text_tuple(document.get("objectives", [])),
            report_schema=report_schema,
        )


def read_run(store: TaskStore, run_id: str) -> RecipeRun | None:
    """The run ``run_id`` in ``store``, a scenario's task store ``recipe-runs``, or None when it holds no such run."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        return None
    document = store.state_document(f"{RUN_KEY_PREFIX}{run_id}")
    return None if document is None else RecipeRun.from_document(json.loads(document))


class ScenarioRecipeRuns:
    """The recipe runs of one scenario, in the scenario's task store ``recipe-runs``: one record for each run.

    At most one record has the state ``running``: ``start`` checks it under the scenario's lock, which the caller holds
    around each call. ``reports`` is the loaded scenario's ``run_reports``.
    """

    def __init__(self, store: TaskStore, reports: RunReports) -> None:
        self.store = store
        self.reports = reports

    def read(self, run_id: str) -> RecipeRun | None:
        """The run ``run_id``, or None when the scenario has no such run."""
        return read_run(self.store, run_id)

    def running(self) -> RecipeRun | None:
        """The run whose state is ``running``, or None. Each start and end writes one run's record and nothing else,
        so this record alone says which run runs: no second document can disagree with it."""
        return next((run for run in self.runs() if run.state == "running"), None)

    def require_no_run(self) -> None:
        """Raise ``RunConflictError`` while a run runs."""
        running = self.running()
        if running is not None:
            raise RunConflictError(f"the scenario runs recipe run {running.run_id}: stop it first")

    def need_steps(self) -> bool:
        """Whether the round loop still has a step to take on the scenario: a run runs, or a run that ended keeps a
        round that is not decided, whose trial the loop cancels (``RoundLoop.close``)."""
        for run in self.runs():
            if run.state == "running":
                return True
            record = ScenarioRounds(self.store, run.run_id).current()
            if record is not None and record.stage != "decided":
                return True
        return False

    def runs(self) -> list[RecipeRun]:
        """Every run of the scenario, in the order of their IDs."""
        keys = self.store.state_document_keys(prefix=RUN_KEY_PREFIX)
        runs = (self.read(key.removeprefix(RUN_KEY_PREFIX)) for key in keys if key.count("/") == 1)
        return [run for run in runs if run is not None]

    def start(
        self,
        source: str,
        target: str,
        config: dict[str, JsonValue],
        *,
        actions: Iterable[str] = (),
        objectives: Sequence[str] = (),
        report_schema: dict[str, JsonValue] | None = None,
    ) -> RecipeRun:
        """Start a run of the recipe source ``source``, which trains the component ``target``, with ``config``, and
        permits ``src`` the ``actions`` and the ``objectives``. While it runs, Reef takes only reports that match
        ``report_schema``, or every report for None. ``RunConflictError`` while a run runs."""
        self.require_no_run()
        run = RecipeRun(
            uuid.uuid4().hex,
            source,
            target,
            config,
            actions=tuple(sorted(actions)),
            objectives=tuple(objectives),
            report_schema=report_schema,
        )
        return self.write(run)

    def end(self, run: RecipeRun, state: RunState, reason: str) -> RecipeRun:
        """End ``run``, the run that runs, in ``state`` with ``reason``; ``RunConflictError`` for a run that ended."""
        stored = self.read(run.run_id)
        if stored is None or stored.state != "running":
            raise RunConflictError(f"recipe run {run.run_id} does not run")
        return self.write(replace(stored, state=state, reason=reason))

    def write(self, run: RecipeRun) -> RecipeRun:
        """Store ``run`` under its ID, and return it. The next report reads the runs again (``running_report_schema``),
        also when the write fails."""
        self.reports.is_known, self.reports.schema = False, None
        self.store.write_state_document(key=f"{RUN_KEY_PREFIX}{run.run_id}", document=json.dumps(run.document()))
        return run


class ScenarioRounds:
    """The rounds of one recipe run, the state of its two scripts, the summary of each decided round and the files
    that the last decided round carried, in the scenario's task store ``recipe-runs``.

    The current round is the record of the highest round. Each round keeps the record of its latest attempt. The
    caller holds the scenario's lock around each call.
    """

    def __init__(self, store: TaskStore, run_id: str) -> None:
        self.store = store
        self.run_id = run_id
        self.prefix = f"{RUN_KEY_PREFIX}{run_id}/"

    def current(self) -> RoundRecord | None:
        """The record of the highest round, or None before the first round opens."""
        keys = self.store.state_document_keys(prefix=f"{self.prefix}round/")
        if not keys:
            return None
        document = self.store.state_document(keys[-1])
        if document is None:
            return None
        return RoundRecord.from_document(json.loads(document))

    def newest(self, count: int) -> tuple[RoundRecord, ...]:
        """The records of the ``count`` highest rounds, in increasing order of round; ``count`` is from 1."""
        keys = self.store.state_document_keys(prefix=f"{self.prefix}round/")[-count:]
        documents = (self.store.state_document(key) for key in keys)
        return tuple(RoundRecord.from_document(json.loads(item)) for item in documents if item is not None)

    def open(self, round: int, attempt: int, start_artifact: str | None, serving_artifact: str | None) -> RoundRecord:
        """Open ``attempt`` of ``round`` in the ``src`` stage, and return its record.

        The round is the current round with the next attempt (the current attempt did not decide), or the round after
        a decided current round with attempt 1; the first round is round 0, attempt 1. ``RoundStoreError`` otherwise.
        """
        current = self.current()
        if current is None:
            expected = (0, 1)
        elif current.stage == "decided":
            expected = (current.round + 1, 1)
        else:
            expected = (current.round, current.attempt + 1)
        if (round, attempt) != expected:
            raise RoundStoreError(f"the next round to open is round {expected[0]}, attempt {expected[1]}")
        return self.write(RoundRecord(round, attempt, "src", start_artifact, serving_artifact))

    def advance(self, record: RoundRecord, stage: RoundStage) -> RoundRecord:
        """Move ``record``, the current record, to ``stage``: ``src`` to ``tests`` or ``decided``, ``tests`` to
        ``decided``. ``RoundStoreError`` for another move or a record that is not current."""
        order = get_args(RoundStage)
        if self.current() != record or order.index(stage) <= order.index(record.stage):
            raise RoundStoreError(f"round {record.round} cannot move from {record.stage} to {stage}")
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

    def set_plan(self, key: str) -> SetPlan | None:
        """The plan of the ``register_set`` action ``key`` of the run, or None before its first call stored one."""
        document = self.store.state_document(f"{self.prefix}set/{key}")
        return None if document is None else SetPlan.from_document(json.loads(document))

    def write_set_plan(self, key: str, plan: SetPlan) -> None:
        """Keep ``plan`` as the plan of the ``register_set`` action ``key``."""
        document = json.dumps(plan.document())
        if len(document.encode()) > MAX_STATE_VALUE_BYTES:
            raise ValueError("the request skips more records than one set plan holds: register fewer records")
        self.store.write_state_document(key=f"{self.prefix}set/{key}", document=document)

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
        keys = self.store.state_document_keys(prefix=f"{self.prefix}summary/")
        documents = (self.store.state_document(key) for key in keys)
        return tuple(RoundSummary.from_document(json.loads(item)) for item in documents if item is not None)

    def write_carry(self, carry: str | None) -> None:
        """Store ``carry``, the base64 of the files that the last decided round carried; None removes them."""
        if carry is None:
            self.store.delete_state_document(key=f"{self.prefix}carry")
            return
        self.store.write_state_document(key=f"{self.prefix}carry", document=carry)

    def carry(self) -> str | None:
        """The files that the last decided round carried (``write_carry``), or None."""
        return self.store.state_document(f"{self.prefix}carry")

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


def state_key(namespace: StateNamespace, key: str) -> str:
    """The store key of ``key`` in ``namespace``; ``ValueError`` for a key outside ``STATE_KEY_PATTERN``."""
    if not STATE_KEY_PATTERN.fullmatch(key):
        raise ValueError("a state key is 1 to 128 letters, digits, '.', '_' or '-', and starts with a letter or digit")
    return f"{namespace}/{key}"


def text_tuple(value: JsonValue) -> tuple[str, ...]:
    """``value`` as a tuple of strings when it is a list of strings; else ``RoundStoreError``."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise RoundStoreError("a stored list of names is a list of strings")
    return tuple(str(item) for item in value)


def is_whole(value: object, minimum: int) -> bool:
    """Whether ``value`` is an int, not a bool, of at least ``minimum``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def check_reason(reason: str) -> str:
    """``reason`` when it is a non-empty string of at most ``MAX_REASON_CHARACTERS``; else ``ValueError``."""
    if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_REASON_CHARACTERS:
        raise ValueError(f"a reason is a non-empty text of at most {MAX_REASON_CHARACTERS} characters")
    return reason


def require_number(value: JsonValue) -> int | float:
    """``value`` when it is an int or a float and not a bool; else ``RoundStoreError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RoundStoreError("a stored time is a number")
    return value


def stage_of(value: JsonValue) -> RoundStage:
    """``value`` as a ``RoundStage``; ``RoundStoreError`` for any other value."""
    if value == "src":
        return "src"
    if value == "tests":
        return "tests"
    if value == "decided":
        return "decided"
    raise RoundStoreError(f"a round's stage is one of {list(get_args(RoundStage))}")


def round_phase_of(value: JsonValue) -> RoundPhase:
    """``value`` as a ``RoundPhase``; ``RoundStoreError`` for any other value."""
    if value == "src":
        return "src"
    if value == "tests":
        return "tests"
    raise RoundStoreError("a script of a round is src or tests")


def run_state_of(value: JsonValue) -> RunState:
    """``value`` as a ``RunState``; ``RoundStoreError`` for any other value."""
    if value == "running":
        return "running"
    if value == "finished":
        return "finished"
    if value == "stopped":
        return "stopped"
    if value == "failed":
        return "failed"
    raise RoundStoreError(f"a run's state is one of {list(get_args(RunState))}")


def require_int(value: JsonValue) -> int:
    """``value`` when it is an int and not a bool; else ``RoundStoreError``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RoundStoreError("a stored round number is an integer")
    return value


def optional_text(value: JsonValue) -> str | None:
    """``value`` when it is a string or None; else ``RoundStoreError``."""
    if value is not None and not isinstance(value, str):
        raise RoundStoreError("a stored artifact ID is a string")
    return value


def scenario_recipe_runs(current: Scenario) -> ScenarioRecipeRuns:
    """The recipe runs of the scenario ``current``. The caller holds the scenario's lock."""
    return ScenarioRecipeRuns(current.store.tasks.open(RUNS_STORE_NAME), current.run_reports)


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
    return ScenarioRounds(current.store.tasks.open(RUNS_STORE_NAME), run_id)


def round_evaluation(
    current: Scenario, rounds: ScenarioRounds, script: RoundPhase, key: str
) -> StoredEvaluation | None:
    """The evaluation that ``script`` started with ``key`` in the run of ``rounds``, a run of ``current``. None when it
    started none, or when the scenario no longer keeps it. The caller holds the scenario's lock."""
    filed = rounds.filed_evaluation(script, key)
    if filed is None or filed.evaluation_id is None:
        return None
    return current.store.evaluations.read(filed.evaluation_id)
