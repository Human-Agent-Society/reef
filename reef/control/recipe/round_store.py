"""The store of a scenario's recipe runs and of the rounds of each run (RFC #2370).

A scenario runs at most one recipe at a time: a recipe run (``RecipeRun``) holds the recipe directory's source, the
config of the run, and its state. ``ScenarioRecipeRuns`` keeps the runs in the scenario's task store
``recipe-runs``; ``ScenarioRounds`` keeps the rounds of one run there, the state of each of its scripts (``state``
for ``src``, ``tests_state`` for ``tests``), the summary of each decided round and the files that the last decided
round carried. The round loop (``reef.control.recipe.round_loop``) opens, moves and decides the rounds; the round
routes (``reef.control.api.routes.recipe_rounds``) serve the scripts.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, replace
from typing import Literal, get_args

from reef.control.scenario.scenario import Scenario
from reef.core.errors import RequestStatusError
from reef.core.recipe_rounds.round_values import RoundSummary
from reef.protocol.base import JsonValue, ReefError, json_copy, object_copy
from reef.storage.data.tasks import TaskStore

RUNS_STORE_NAME = "recipe-runs"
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


class RoundStoreError(ReefError, ValueError):
    """A change of the rounds that breaks their order: a round that is not the next one, or a stage out of turn."""


@dataclass(frozen=True)
class RoundRecord:
    """One attempt of one round of a scenario's recipe, as the round store keeps it.

    Values: ``round`` is an integer from 0 and ``attempt`` an integer from 1. ``stage`` is ``src`` while ``src``
    runs, ``tests`` while the tests run, and ``decided`` after control applied the decision. ``start_artifact`` and
    ``serving_artifact`` are the artifacts of the round's context, each None while the runtime has none.
    ``candidates`` holds the distinct non-empty artifact IDs that ``src`` proposed, in order, at most
    ``MAX_CANDIDATES``. Purpose: ``ScenarioRounds`` writes and reads it; the routes check tokens against it.
    """

    round: int
    attempt: int
    stage: RoundStage
    start_artifact: str | None = None
    serving_artifact: str | None = None
    candidates: tuple[str, ...] = ()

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

    def document(self) -> dict[str, JsonValue]:
        """The record as the JSON object that the store keeps and the routes answer."""
        return {
            "round": self.round,
            "attempt": self.attempt,
            "stage": self.stage,
            "start_artifact": self.start_artifact,
            "serving_artifact": self.serving_artifact,
            "candidates": list(self.candidates),
        }

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> RoundRecord:
        """The record of ``document``, an object that ``document`` made."""
        candidates = document["candidates"]
        if not isinstance(candidates, list) or not all(isinstance(item, str) for item in candidates):
            raise RoundStoreError("a stored round's candidates are a list of artifact IDs")
        return cls(
            round=require_int(document["round"]),
            attempt=require_int(document["attempt"]),
            stage=stage_of(document["stage"]),
            start_artifact=optional_text(document["start_artifact"]),
            serving_artifact=optional_text(document["serving_artifact"]),
            candidates=tuple(str(item) for item in candidates),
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
    its manifest): each candidate of a round is an artifact of it. ``config`` is the manifest's ``config`` with the config that started the run merged in. ``state``
    is ``running`` until the run ends: ``finished`` (a script finished it), ``stopped`` (a person stopped it) or
    ``failed``. ``reason`` explains an ended run, and is None while it runs.
    Purpose: ``ScenarioRecipeRuns`` keeps it; the run routes answer it, and the round loop runs the running one.
    """

    run_id: str
    source: str
    target: str
    config: dict[str, JsonValue]
    state: RunState = "running"
    reason: str | None = None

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
        }

    @classmethod
    def from_document(cls, document: dict[str, JsonValue]) -> RecipeRun:
        """The run of ``document``, an object that ``document`` made."""
        config = document["config"]
        if not isinstance(config, dict):
            raise RoundStoreError("a stored run's config is an object")
        return cls(
            run_id=str(document["run_id"]),
            source=str(document["source"]),
            target=str(document["target"]),
            config=config,
            state=run_state_of(document["state"]),
            reason=optional_text(document["reason"]),
        )


class ScenarioRecipeRuns:
    """The recipe runs of one scenario, in the scenario's task store ``recipe-runs``: one record for each run.

    At most one record has the state ``running``: ``start`` checks it under the scenario's lock, which the caller holds
    around each call.
    """

    def __init__(self, store: TaskStore) -> None:
        self.store = store

    def read(self, run_id: str) -> RecipeRun | None:
        """The run ``run_id``, or None when the scenario has no such run."""
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        document = self.store.state_document(f"{RUN_KEY_PREFIX}{run_id}")
        return None if document is None else RecipeRun.from_document(json.loads(document))

    def running(self) -> RecipeRun | None:
        """The run whose state is ``running``, or None. Each start and end writes one run's record and nothing else,
        so this record alone says which run runs: no second document can disagree with it."""
        return next((run for run in self.runs() if run.state == "running"), None)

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

    def start(self, source: str, target: str, config: dict[str, JsonValue]) -> RecipeRun:
        """Start a run of the recipe source ``source``, which trains the component ``target``, with ``config``;
        ``RunConflictError`` while a run runs."""
        running = self.running()
        if running is not None:
            raise RunConflictError(f"the scenario runs recipe run {running.run_id}: stop it first")
        return self.write(RecipeRun(uuid.uuid4().hex, source, target, config))

    def end(self, run: RecipeRun, state: RunState, reason: str) -> RecipeRun:
        """End ``run``, the run that runs, in ``state`` with ``reason``; ``RunConflictError`` for a run that ended."""
        stored = self.read(run.run_id)
        if stored is None or stored.state != "running":
            raise RunConflictError(f"recipe run {run.run_id} does not run")
        return self.write(replace(stored, state=state, reason=reason))

    def write(self, run: RecipeRun) -> RecipeRun:
        """Store ``run`` under its ID, and return it."""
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

    def write(self, record: RoundRecord) -> RoundRecord:
        """Store ``record`` as the record of its round, and return it."""
        key = f"{self.prefix}round/{record.round:09d}"
        self.store.write_state_document(key=key, document=json.dumps(record.document()))
        return record

    def write_summary(self, summary: RoundSummary) -> None:
        """Store the summary of the decided round ``summary.round``, which later rounds read (``summaries``)."""
        key = f"{self.prefix}summary/{summary.round:09d}"
        self.store.write_state_document(key=key, document=json.dumps(summary.document(for_tests=True)))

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


def stage_of(value: JsonValue) -> RoundStage:
    """``value`` as a ``RoundStage``; ``RoundStoreError`` for any other value."""
    if value == "src":
        return "src"
    if value == "tests":
        return "tests"
    if value == "decided":
        return "decided"
    raise RoundStoreError(f"a round's stage is one of {list(get_args(RoundStage))}")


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
    return ScenarioRecipeRuns(current.store.tasks.open(RUNS_STORE_NAME))


def scenario_recipe_rounds(current: Scenario, run_id: str) -> ScenarioRounds:
    """The rounds of the run ``run_id`` of the scenario ``current``. The caller holds the scenario's lock."""
    return ScenarioRounds(current.store.tasks.open(RUNS_STORE_NAME), run_id)
