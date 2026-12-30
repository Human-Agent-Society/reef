"""Value types, constants, errors, and parsers for recipe runs and rounds (RFC #2370).

``reef.control.recipe.rounds.store`` persists these values in a scenario's
``recipe-runs`` store of state documents. ``reef.control.recipe.rounds.loop`` and
``reef.control.api.routes.recipe_rounds`` read and validate them.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, get_args

from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundPhase
from reef.protocol.base import JsonValue, ReefError, canonical_json, object_copy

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
OPEN_RUN_KEY_PREFIX = "open-run/"
OPEN_RUNS_INDEX_KEY = "open-runs-indexed"
#: The most characters of the reason of a ``finish``.
MAX_REASON_CHARACTERS = 1000
#: The most characters of the error of one attempt that its record keeps: the start.
MAX_ATTEMPT_ERROR_CHARACTERS = 2000
#: The newest rounds of a run whose output Reef keeps. A round has at most three attempts, and an attempt at most twice
#: ``reef.core.work.recipe_rounds.MAX_OUTPUT_BYTES`` of text: so a run keeps at most about 8 MiB.
KEPT_OUTPUT_ROUNDS = 20


class RoundStoreError(ReefError, ValueError):
    """A change of the rounds that breaks their order: a round that is not the next one, or a stage out of turn."""


class RunConflictError(RequestStatusError):
    """A start of a recipe run while another run of the scenario runs, or a stop of a run that does not run."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="run_conflict", status=409)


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
class RoundAttempt:
    """When one attempt of a round ran, and why it failed.

    Values: ``attempt`` is an integer from 1. ``started_at`` is the finite Unix time in seconds when control opened the
    attempt, and ``ended_at`` the one when control took its end, or None while it runs. ``error`` says why the attempt
    failed, or why control cancelled it: a non-empty text of at most ``MAX_ATTEMPT_ERROR_CHARACTERS``, or None.
    ``started_at`` and ``ended_at`` are also None for an attempt of a release that kept no times. Purpose:
    ``RoundRecord`` holds one for each attempt of its round, so a person sees why the round ran again.
    """

    attempt: int
    started_at: float | None = None
    ended_at: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not is_whole(self.attempt, 1):
            raise RoundStoreError("an attempt is an integer from 1")
        check_time(self.started_at, "started_at")
        check_time(self.ended_at, "ended_at")
        if self.error is not None and (not self.error or len(self.error) > MAX_ATTEMPT_ERROR_CHARACTERS):
            raise RoundStoreError(f"an attempt's error is 1 to {MAX_ATTEMPT_ERROR_CHARACTERS} characters")
        if self.error is not None and self.ended_at is None:
            raise RoundStoreError("an attempt with an error ended")

    def document(self) -> dict[str, JsonValue]:
        """The attempt as a JSON object: each field under its name."""
        return {
            "attempt": self.attempt,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "error": self.error,
        }

    @classmethod
    def from_document(cls, document: JsonValue) -> RoundAttempt:
        """The attempt of ``document``, an object that ``document`` made."""
        if not isinstance(document, dict):
            raise RoundStoreError("a stored attempt is an object")
        return cls(
            require_int(document["attempt"]),
            optional_time(document["started_at"]),
            optional_time(document["ended_at"]),
            optional_text(document["error"]),
        )


@dataclass(frozen=True)
class RoundRecord:
    """One round of a scenario's recipe with its newest attempt, as the round store keeps it.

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

    ``attempts`` holds each attempt of the round, 1 to ``attempt`` in order, or nothing in a record of a release that
    kept none. ``decided_at`` is the finite Unix time in seconds when control decided the round, or None before it did
    and in such a record. Purpose: a person reads them with the run (``history``). The scripts of a round never see
    them: an attempt's error can say what the tests did.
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
    attempts: tuple[RoundAttempt, ...] = ()
    decided_at: float | None = None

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
        numbers = [entry.attempt for entry in self.attempts]
        if numbers and numbers != [*range(1, self.attempt + 1)]:
            raise RoundStoreError("a round's attempts are 1 to its attempt, in order")
        check_time(self.decided_at, "decided_at")
        if self.decided_at is not None and self.stage != "decided":
            raise RoundStoreError("only a decided round has a decided_at")

    def ending(self, ended_at: float, error: str | None = None) -> RoundRecord:
        """This record, whose attempt ended at ``ended_at``, with the start of ``error`` when it failed. An attempt that
        ended already keeps its end."""
        attempts = self.attempts or tuple(RoundAttempt(number) for number in range(1, self.attempt + 1))
        last = attempts[-1]
        if last.ended_at is not None:
            return self
        text = None if error is None else error[:MAX_ATTEMPT_ERROR_CHARACTERS]
        return replace(self, attempts=(*attempts[:-1], replace(last, ended_at=ended_at, error=text or None)))

    def document(self) -> dict[str, JsonValue]:
        """The record as the JSON object that the store keeps."""
        return self.fields() | {
            "attempts": [entry.document() for entry in self.attempts],
            "decided_at": self.decided_at,
        }

    def fields(self) -> dict[str, JsonValue]:
        """The keys of the record without ``attempts`` and ``decided_at``. ``activation_commit`` is left out while it is
        None, so the scripts of a round, which end before control decides it, never see it."""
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
        """The record as the JSON object that the round routes answer to a script: ``fields`` with
        ``RoundResume.answer``."""
        return self.fields() | {"resume": None if self.resume is None else self.resume.answer()}

    def history(self) -> dict[str, JsonValue]:
        """The times and the attempts of the round, which the run routes answer to a person beside ``answer``:
        ``started_at`` of the newest attempt, ``decided_at``, and ``attempts``. Each is null in a record of a release
        that kept none."""
        return {
            "started_at": self.attempts[-1].started_at if self.attempts else None,
            "decided_at": self.decided_at,
            "attempts": [entry.document() for entry in self.attempts] or None,
        }

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> RoundRecord:
        """The record of ``document``, an object that ``document`` made."""
        candidates = document["candidates"]
        activation_commit = document.get("activation_commit")
        if not isinstance(candidates, list) or not all(isinstance(item, str) for item in candidates):
            raise RoundStoreError("a stored round's candidates are a list of artifact IDs")
        # A record of a release that kept no attempts has neither attempts nor decided_at.
        attempts = document.get("attempts", [])
        if not isinstance(attempts, list):
            raise RoundStoreError("a stored round's attempts are a list")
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
            attempts=tuple(RoundAttempt.from_document(entry) for entry in attempts),
            decided_at=optional_time(document.get("decided_at")),
        )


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
    ``name`` and ``version`` are the non-empty ones of the manifest. ``started_at`` and ``ended_at`` are finite Unix
    times in seconds, and ``ended_at`` is None while the run runs. These four are None in a run of a release that did
    not keep them. ``deadline`` is the finite Unix time at which the run ends, or None for a run without one.
    ``ended_commit`` is the scenario's commit number, an integer from 0, when the run ended: what a later commit activates
    is no result of the run. None while it runs, and for a run of a release that did not keep it. ``labels`` are strings by name that the caller of the start gave (``reef.core.labels.check_labels``): Reef keeps and answers
    them, and the scripts do not see them.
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
    name: str | None = None
    version: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    deadline: float | None = None
    ended_commit: int | None = None
    labels: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise RoundStoreError("a run ID is 32 lowercase hexadecimal digits")
        if not isinstance(self.target, str) or not self.target:
            raise RoundStoreError("a run names the component that its recipe trains")
        if self.state not in get_args(RunState):
            raise RoundStoreError(f"a run's state is one of {list(get_args(RunState))}")
        if (self.state == "running") != (self.reason is None):
            raise RoundStoreError("a run has a reason exactly when it ended")
        if self.name == "" or self.version == "":
            raise RoundStoreError("a run's name and version are non-empty texts or None")
        check_time(self.started_at, "started_at")
        check_time(self.ended_at, "ended_at")
        check_time(self.deadline, "deadline")
        if self.state == "running" and self.ended_at is not None:
            raise RoundStoreError("a run that runs has no ended_at")
        if self.ended_commit is not None and (self.state == "running" or self.ended_commit < 0):
            raise RoundStoreError("a run's ended_commit is an integer from 0, and only an ended run has one")

    def document(self) -> dict[str, JsonValue]:
        """The run as the JSON object that the store keeps and the run routes answer."""
        return {
            "run_id": self.run_id,
            "name": self.name,
            "version": self.version,
            "source": self.source,
            "target": self.target,
            "config": object_copy(self.config),
            "state": self.state,
            "reason": self.reason,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "ended_commit": self.ended_commit,
            "deadline": self.deadline,
            "labels": dict(self.labels),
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
        ended_commit = document.get("ended_commit")
        labels = document.get("labels", {})
        if not isinstance(labels, dict) or not all(isinstance(value, str) for value in labels.values()):
            raise RoundStoreError("a stored run's labels are an object of strings")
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
            # A run of a release that did not keep these has none of them.
            name=optional_text(document.get("name")),
            version=optional_text(document.get("version")),
            started_at=optional_time(document.get("started_at")),
            ended_at=optional_time(document.get("ended_at")),
            deadline=optional_time(document.get("deadline")),
            ended_commit=None if ended_commit is None else require_int(ended_commit),
            labels={name: str(value) for name, value in labels.items()},
        )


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


def optional_time(value: JsonValue) -> float | None:
    """``value`` as a float when it is a number, or None when it is None; else ``RoundStoreError``."""
    return None if value is None else float(require_number(value))


def check_time(value: float | None, name: str) -> None:
    """Raise ``RoundStoreError`` unless ``value``, the time ``name``, is a finite number or None."""
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
    ):
        raise RoundStoreError(f"{name} is a finite Unix time in seconds or None")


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
        raise RoundStoreError("a stored ID or text is a string")
    return value
