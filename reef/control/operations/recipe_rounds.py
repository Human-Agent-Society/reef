"""The rounds of a scenario's recipe and what the scripts of a round may read and write (RFC #2370).

``ScenarioRounds`` keeps the rounds in the scenario's task store ``recipe-rounds``: one state document for each
round, and the state of each script (``state`` for ``src``, ``tests_state`` for ``tests``). The round loop opens a
round, moves it from ``src`` to ``tests`` and decides it; the round routes (``reef.control.api.routes.recipe_rounds``)
serve the scripts. A round token opens a route only while its round and attempt are the current ones and the round
is in the token's phase (``open_round``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import Literal, get_args

from reef.control.dispatcher import Dispatcher
from reef.core.errors import ReefError, RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.protocol.base import JsonValue, json_copy
from reef.storage.data.tasks import TaskStore

ROUNDS_STORE_NAME = "recipe-rounds"
RoundStage = Literal["src", "tests", "decided"]
StateNamespace = Literal["state", "tests_state"]
STATE_KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
#: The most bytes of the JSON of one state value.
MAX_STATE_VALUE_BYTES = 1 << 20
#: The most candidates that the src of one round proposes.
MAX_CANDIDATES = 64
ROUND_KEY_PREFIX = "round/"


class RoundClosedError(RequestStatusError):
    """A round token whose round, attempt or phase is not the current one: the round moved on, or never opened."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="round_closed", status=403)


class RoundPermissionError(RequestStatusError):
    """A request that the token's phase may not make, such as ``src`` writing ``tests_state``."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="round_forbidden", status=403)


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


class ScenarioRounds:
    """The rounds of one scenario and the state of its two scripts, in the scenario's task store ``recipe-rounds``.

    The current round is the record of the highest round. Each round keeps the record of its latest attempt. The
    caller holds the scenario's lock around each call.
    """

    def __init__(self, store: TaskStore) -> None:
        self.store = store

    def current(self) -> RoundRecord | None:
        """The record of the highest round, or None before the first round opens."""
        keys = self.store.state_document_keys(prefix=ROUND_KEY_PREFIX)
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
        key = f"{ROUND_KEY_PREFIX}{record.round:09d}"
        self.store.write_state_document(key=key, document=json.dumps(record.document()))
        return record

    def read_state(self, namespace: StateNamespace, key: str) -> JsonValue:
        """The value of ``key`` in ``namespace``, or None when it holds none."""
        document = self.store.state_document(state_key(namespace, key))
        return None if document is None else json.loads(document)

    def state_keys(self, namespace: StateNamespace) -> list[str]:
        """The keys of ``namespace``, in increasing order."""
        prefix = f"{namespace}/"
        return [key.removeprefix(prefix) for key in self.store.state_document_keys(prefix=prefix)]

    def write_state(self, namespace: StateNamespace, key: str, value: JsonValue) -> None:
        """Store the JSON ``value`` under ``key`` of ``namespace``; None removes the key."""
        if value is None:
            self.store.delete_state_document(key=state_key(namespace, key))
            return
        document = json.dumps(json_copy(value), allow_nan=False)
        if len(document.encode()) > MAX_STATE_VALUE_BYTES:
            raise RequestStatusError(
                "a state value is at most 1 MiB of JSON",
                code="limit_exceeded",
                status=413,
                max_body_bytes=MAX_STATE_VALUE_BYTES,
            )
        self.store.write_state_document(key=state_key(namespace, key), document=document)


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


def scenario_rounds(dispatcher: Dispatcher, scenario: str) -> ScenarioRounds:
    """The rounds of ``scenario``. The caller holds the scenario's lock."""
    return ScenarioRounds(dispatcher.registry.require(scenario).store.tasks.open(ROUNDS_STORE_NAME))


def open_round(dispatcher: Dispatcher, credential: RoundCredential) -> tuple[ScenarioRounds, RoundRecord]:
    """The rounds of the credential's scenario and its current record, when the credential opens it.

    The current record must have the credential's round and attempt, and be in the credential's phase: ``src``
    while ``src`` runs, ``tests`` while the tests run. ``RoundClosedError`` otherwise. The caller holds the
    scenario's lock.
    """
    rounds = scenario_rounds(dispatcher, credential.scenario)
    record = rounds.current()
    if record is None or (record.round, record.attempt) != (credential.round, credential.attempt):
        raise RoundClosedError(f"round {credential.round}, attempt {credential.attempt} is not the current round")
    if record.stage != credential.phase:
        raise RoundClosedError(f"round {record.round} is in the {record.stage} stage, not {credential.phase}")
    return rounds, record


def require_phase(credential: RoundCredential, phase: Literal["src", "tests"], action: str) -> None:
    """Raise ``RoundPermissionError`` unless the credential is of ``phase``."""
    if credential.phase != phase:
        raise RoundPermissionError(f"only {phase} may {action}")
