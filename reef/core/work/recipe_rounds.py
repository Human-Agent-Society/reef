"""The messages of the round trials of recipe runs, which control queues and the evaluation service runs (RFC #2370).

Control's round loop queues one item for each attempt of each round of a recipe run: ``recipe_round``, or
``recipe_round_isolated`` in a deployment that gives each round a sandbox of its own. The evaluation
service writes the round's Harbor task, runs it, and answers with what the scripts left: an error, the decision of
the tests, the files that the next round carries, and the end of what each script printed. The item ID is
``<run_id>:<round>:<attempt>``. The queue's contract is ``reef.core.work.evaluation.RECIPE_ROUNDS_CONTRACT``, with the
evaluation service's other queues.
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.core.messages import (
    Message,
    read_bool,
    read_int,
    read_object,
    read_optional_object,
    read_optional_text,
    read_string,
    read_text,
)
from reef.core.recipe_rounds.round_values import RoundCheckResult, RoundSummary, RoundValueError
from reef.protocol.base import JsonValue, MessageError, object_copy

#: The queue of the round trials, and the kinds of its items.
RECIPE_ROUNDS_QUEUE = "recipe_rounds"
RECIPE_ROUND_KIND = "recipe_round"
#: A round that only a worker with a sandbox of its own for each round (``sandbox.recipe-rounds``) takes.
ISOLATED_RECIPE_ROUND_KIND = "recipe_round_isolated"
#: The most characters of the base64 text of the files that one round carries to the next.
MAX_CARRY_CHARACTERS = 1 << 20
#: The most UTF-8 bytes that Reef keeps of the text that one script of one attempt printed: its end. The JSON of both
#: scripts stays below 1 MiB, also when it escapes every byte.
MAX_OUTPUT_BYTES = 64 * 1024
RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
SOURCE_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def round_item_id(run_id: str, round_number: int, attempt: int) -> str:
    """The ID of the item of ``attempt`` of round ``round_number`` of the run ``run_id``."""
    return f"{run_id}:{round_number}:{attempt}"


def read_carry(value: Mapping[str, JsonValue], key: str) -> str | None:
    """The base64 text under ``key``, or None; ``MessageError`` for text that is not base64 or longer than
    ``MAX_CARRY_CHARACTERS``."""
    text = read_optional_text(value, key)
    if text is None:
        return None
    if len(text) > MAX_CARRY_CHARACTERS:
        raise MessageError(f"{key} is at most {MAX_CARRY_CHARACTERS} characters of base64")
    try:
        base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MessageError(f"{key} is base64 text") from exc
    return text


@dataclass(frozen=True)
class RoundWork(Message):
    """The payload of an item of the queue: one attempt of one round of a recipe run of the item's scenario.

    JSON keys:

    - ``run_id`` (string): the ID of the recipe run, 32 lowercase hexadecimal digits.
    - ``round`` (integer): the round, from 0.
    - ``attempt`` (integer): the attempt of the round, from 1.
    - ``source`` (string): the SHA-256 of the recipe source that holds the recipe directory, as 64 lowercase
      hexadecimal digits.
    - ``config`` (object): the recipe's config with the run's config merged in.
    - ``start_artifact`` (string or null): the training start when the attempt opens: the artifact that a
      training without ``train_from`` continues, also when it does not serve; null while the runtime has none.
    - ``serving_artifact`` (string or null): the active artifact when the attempt opens, also
      while its runtime is stopped; null while the scenario has none.
    - ``history`` (list of object): a summary of each earlier decided round, in increasing order of ``round``
      (``RoundSummary``, with its metrics and reason).
    - ``carry`` (string or null): the base64 of the gzip tar of the files that the previous round carried, at most
      ``MAX_CARRY_CHARACTERS`` characters; null when it carried none.
    - ``expires_at`` (integer): the Unix time in whole seconds after which the round's tokens open nothing.

    Purpose: control's round loop queues it; the evaluation service's round worker writes and runs the round from it.
    """

    run_id: str
    round: int
    attempt: int
    source: str
    config: dict[str, JsonValue]
    start_artifact: str | None
    serving_artifact: str | None
    history: tuple[RoundSummary, ...]
    carry: str | None
    expires_at: int

    def __post_init__(self) -> None:
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise MessageError("run_id is 32 lowercase hexadecimal digits")
        if not SOURCE_PATTERN.fullmatch(self.source):
            raise MessageError("source is 64 lowercase hexadecimal digits")
        if isinstance(self.round, bool) or not isinstance(self.round, int) or self.round < 0:
            raise MessageError("round is an integer from 0")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise MessageError("attempt is an integer from 1")
        if isinstance(self.expires_at, bool) or not isinstance(self.expires_at, int) or self.expires_at < 1:
            raise MessageError("expires_at is a positive Unix time")
        rounds = [summary.round for summary in self.history]
        if rounds != sorted(set(rounds)) or (rounds and rounds[-1] >= self.round):
            raise MessageError("history holds earlier rounds in increasing order")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "run_id": self.run_id,
            "round": self.round,
            "attempt": self.attempt,
            "source": self.source,
            "config": object_copy(self.config),
            "start_artifact": self.start_artifact,
            "serving_artifact": self.serving_artifact,
            "history": [summary.document(for_tests=True) for summary in self.history],
            "carry": self.carry,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        history = value.get("history")
        if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
            raise MessageError("history is a list of round summaries")
        try:
            summaries = tuple(RoundSummary.from_document(item) for item in history if isinstance(item, dict))
        except RoundValueError as exc:
            raise MessageError(str(exc)) from exc
        return cls(
            run_id=read_text(value, "run_id"),
            round=read_int(value, "round"),
            attempt=read_int(value, "attempt", minimum=1),
            source=read_text(value, "source"),
            config=read_object(value, "config"),
            start_artifact=read_optional_text(value, "start_artifact"),
            serving_artifact=read_optional_text(value, "serving_artifact"),
            history=summaries,
            carry=read_carry(value, "carry"),
            expires_at=read_int(value, "expires_at", minimum=1),
        )


@dataclass(frozen=True)
class ScriptOutput:
    """The end of what one script of a round printed.

    Values: ``text`` is what the script wrote to its standard output and standard error, in the order of the writes,
    without its start when it was longer than ``MAX_OUTPUT_BYTES`` of UTF-8. ``truncated`` says whether the start is
    missing. Purpose: ``reef.execution.sandbox.round_output`` makes it from the file of Harbor; ``RoundOutput`` holds
    one for each script. ``document`` and ``from_document`` are inverse on these values.
    """

    text: str
    truncated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not isinstance(self.truncated, bool):
            raise MessageError("the output of a script is a text, and whether its start is missing")
        if len(self.text.encode("utf-8", "replace")) > MAX_OUTPUT_BYTES:
            raise MessageError(f"the output of a script is at most {MAX_OUTPUT_BYTES} bytes")

    @classmethod
    def end_of(cls, text: str, *, truncated: bool = False) -> Self:
        """The output whose text is the end of ``text``. ``truncated`` says that ``text`` itself misses its start."""
        data = text.encode("utf-8", "replace")
        if len(data) <= MAX_OUTPUT_BYTES:
            return cls(text, truncated)
        # The cut can fall inside a character, whose rest is left out.
        return cls(data[-MAX_OUTPUT_BYTES:].decode("utf-8", "ignore"), True)

    def document(self) -> dict[str, JsonValue]:
        """The output as a JSON object: each field under its name."""
        return {"text": self.text, "truncated": self.truncated}

    @classmethod
    def from_document(cls, value: Mapping[str, JsonValue]) -> Self:
        """The output of ``value``, an object that ``document`` made. A release with a higher limit can have made it:
        this keeps the end of a longer text."""
        return cls.end_of(read_string(value, "text"), truncated=read_bool(value, "truncated"))


@dataclass(frozen=True)
class RoundOutput:
    """What the two scripts of one attempt of a round printed.

    Values: ``src`` and ``tests`` are the outputs of the scripts. Each is None when Harbor stored none: the script did
    not run, or the recipe has no tests. Purpose: the evaluation service's round worker reads it from the trial, also
    from a failed one; control keeps it for a person, and no script reads it.
    """

    src: ScriptOutput | None = None
    tests: ScriptOutput | None = None

    def document(self) -> dict[str, JsonValue]:
        """The outputs as a JSON object: each script's ``ScriptOutput.document`` or null under its name."""
        return {
            "src": None if self.src is None else self.src.document(),
            "tests": None if self.tests is None else self.tests.document(),
        }

    @classmethod
    def from_document(cls, value: Mapping[str, JsonValue]) -> Self:
        """The outputs of ``value``, an object that ``document`` made."""
        src, tests = read_optional_object(value, "src"), read_optional_object(value, "tests")
        return cls(
            None if src is None else ScriptOutput.from_document(src),
            None if tests is None else ScriptOutput.from_document(tests),
        )


@dataclass(frozen=True)
class RoundTrialResult(Message):
    """The result of an item of the queue: what the round's Harbor trial left.

    JSON keys:

    - ``error`` (string or null): why the round failed: ``src`` exited with an error, or Harbor ran no trial; null
      when ``src`` ran to its end.
    - ``check`` (object or null): the decision of the tests (``RoundCheckResult``), or null for a recipe without
      tests or a failed round.
    - ``carry`` (string or null): the base64 of the gzip tar of the files that the round carries to the next, at most
      ``MAX_CARRY_CHARACTERS`` characters; null when it carries none.
    - ``output`` (object): the end of what each script printed (``RoundOutput``), at most ``MAX_OUTPUT_BYTES`` bytes
      for each script, also of a failed round. Left out when Harbor stored none.

    Purpose: the evaluation service's round worker stores it; control's round loop decides the round from it. An
    evaluation service of an earlier release gives no ``output``.
    """

    error: str | None
    check: RoundCheckResult | None = None
    carry: str | None = None
    output: RoundOutput | None = None

    def __post_init__(self) -> None:
        if self.error is not None and (not isinstance(self.error, str) or not self.error.strip()):
            raise MessageError("error is a non-empty string or null")
        if self.error is not None and self.check is not None:
            raise MessageError("a failed round has no check")
        if self.check is not None and not isinstance(self.check, RoundCheckResult):
            raise MessageError("check is a round check result")
        if self.carry is not None:
            read_carry({"carry": self.carry}, "carry")
        if self.output is not None and not isinstance(self.output, RoundOutput):
            raise MessageError("output is the output of a round's scripts")

    def to_json(self) -> dict[str, JsonValue]:
        result: dict[str, JsonValue] = {
            "error": self.error,
            "check": None if self.check is None else self.check.document(),
            "carry": self.carry,
        }
        if self.output is not None:
            result["output"] = self.output.document()
        return result

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        check = read_optional_object(value, "check")
        try:
            decided = None if check is None else RoundCheckResult.from_document(check)
        except RoundValueError as exc:
            raise MessageError(str(exc)) from exc
        output = read_optional_object(value, "output")
        return cls(
            read_optional_text(value, "error"),
            decided,
            read_carry(value, "carry"),
            None if output is None else RoundOutput.from_document(output),
        )


__all__ = [
    "ISOLATED_RECIPE_ROUND_KIND",
    "MAX_CARRY_CHARACTERS",
    "MAX_OUTPUT_BYTES",
    "RECIPE_ROUNDS_QUEUE",
    "RECIPE_ROUND_KIND",
    "RoundOutput",
    "RoundTrialResult",
    "RoundWork",
    "ScriptOutput",
    "round_item_id",
]
