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
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.core.message_fields import (
    INTEGER,
    POSITIVE_INTEGER,
    TEXT,
    FieldCodec,
    ObjectCodec,
    PatternCodec,
    TextCodec,
    TypeCodec,
    nullable,
)
from reef.core.messages import (
    DeclarativeMessage,
    message_field,
    read_bool,
    read_optional_object,
    read_string,
    stored_object,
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


class CarryCodec(TextCodec):
    """Base64 text of at most ``MAX_CARRY_CHARACTERS`` characters."""

    def read(self, value: object, key: str) -> str:
        text = super().read(value, key)
        if len(text) > MAX_CARRY_CHARACTERS:
            raise MessageError(f"{key} is at most {MAX_CARRY_CHARACTERS} characters of base64", key=key)
        try:
            base64.b64decode(text, validate=True)
        except ValueError as exc:
            raise MessageError(f"{key} is base64 text", key=key) from exc
        return text


class RecipeConfigCodec(ObjectCodec):
    """A recipe's config. Its JSON has its keys in one order (``object_copy``), so each replay reads the same text."""

    def write(self, value: dict[str, JsonValue]) -> JsonValue:
        return object_copy(value)


class RoundHistoryCodec(FieldCodec[tuple[RoundSummary, ...]]):
    """The summaries of earlier rounds, with their metrics and reason."""

    json_type = "list of object"

    def read(self, value: object, key: str) -> tuple[RoundSummary, ...]:
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            raise MessageError(f"{key} is a list of round summaries", key=key)
        try:
            return tuple(RoundSummary.from_document(item) for item in value)
        except RoundValueError as exc:
            raise MessageError(str(exc), key=key) from exc

    def write(self, value: tuple[RoundSummary, ...]) -> JsonValue:
        return [summary.document(for_tests=True) for summary in value]

    def check(self, value: object, key: str) -> None:
        if not isinstance(value, tuple) or not all(isinstance(summary, RoundSummary) for summary in value):
            raise MessageError(f"{key} is a tuple of round summaries", key=key)


class RoundCheckCodec(TypeCodec[RoundCheckResult]):
    """The checks of a round: the document of a ``RoundCheckResult``, which refuses any other object."""

    def decode(self, value: object) -> RoundCheckResult:
        try:
            return RoundCheckResult.from_document(stored_object(value, "it"))
        except RoundValueError as exc:
            raise MessageError(str(exc)) from exc

    def write(self, value: RoundCheckResult) -> JsonValue:
        return value.document()


class RoundWork(DeclarativeMessage):
    """The payload of an item of the queue: one attempt of one round of a recipe run of the item's scenario.

    Purpose: control's round loop queues it; the evaluation service's round worker writes and runs the round from it.
    """

    run_id: str = message_field(
        "run_id",
        PatternCodec(RUN_ID_PATTERN, "32 lowercase hexadecimal digits"),
        "the ID of the recipe run, 32 lowercase hexadecimal digits.",
    )
    round: int = message_field("round", INTEGER, "the round, from 0.")
    attempt: int = message_field("attempt", POSITIVE_INTEGER, "the attempt of the round, from 1.")
    source: str = message_field(
        "source",
        PatternCodec(SOURCE_PATTERN, "64 lowercase hexadecimal digits"),
        "the SHA-256 of the recipe source that holds the recipe directory, as 64 lowercase hexadecimal digits.",
    )
    config: dict[str, JsonValue] = message_field(
        "config", RecipeConfigCodec(), "the recipe's config with the run's config merged in."
    )
    start_artifact: str | None = message_field(
        "start_artifact",
        nullable(TEXT),
        "the training start when the attempt opens: the artifact that a training without ``train_from`` continues, "
        "also when it does not serve; null while the runtime has none.",
        missing=None,
    )
    serving_artifact: str | None = message_field(
        "serving_artifact",
        nullable(TEXT),
        "the active artifact when the attempt opens, also while its runtime is stopped; null while the scenario has "
        "none.",
        missing=None,
    )
    history: tuple[RoundSummary, ...] = message_field(
        "history",
        RoundHistoryCodec(),
        "a summary of each earlier decided round, in increasing order of ``round`` (``RoundSummary``, with its "
        "metrics and reason).",
    )
    carry: str | None = message_field(
        "carry",
        nullable(CarryCodec()),
        "the base64 of the gzip tar of the files that the previous round carried, at most ``MAX_CARRY_CHARACTERS`` "
        "characters; null when it carried none.",
        missing=None,
    )
    expires_at: int = message_field(
        "expires_at",
        POSITIVE_INTEGER,
        "the Unix time in whole seconds after which the round's tokens open nothing.",
    )

    def check_values(self) -> None:
        rounds = [summary.round for summary in self.history]
        if rounds != sorted(set(rounds)) or (rounds and rounds[-1] >= self.round):
            raise MessageError("history holds earlier rounds in increasing order", key="history")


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


class RoundOutputCodec(TypeCodec[RoundOutput]):
    """The output of a round: the document of a ``RoundOutput``, which refuses any other object."""

    def decode(self, value: object) -> RoundOutput:
        return RoundOutput.from_document(stored_object(value, "it"))

    def write(self, value: RoundOutput) -> JsonValue:
        return value.document()


class RoundTrialResult(DeclarativeMessage):
    """The result of an item of the queue: what the round's Harbor trial left.

    Purpose: the evaluation service's round worker stores it; control's round loop decides the round from it. An
    evaluation service of an earlier release gives no ``output``.
    """

    error: str | None = message_field(
        "error",
        nullable(TEXT),
        "why the round failed: ``src`` exited with an error, or Harbor ran no trial; null when ``src`` ran to its "
        "end.",
        missing=None,
    )
    check: RoundCheckResult | None = message_field(
        "check",
        nullable(RoundCheckCodec(RoundCheckResult, "object")),
        "the decision of the tests (``RoundCheckResult``), or null for a recipe without tests or a failed round.",
        default=None,
    )
    carry: str | None = message_field(
        "carry",
        nullable(CarryCodec()),
        "the base64 of the gzip tar of the files that the round carries to the next, at most "
        "``MAX_CARRY_CHARACTERS`` characters; null when it carries none.",
        default=None,
    )
    output: RoundOutput | None = message_field(
        "output",
        nullable(RoundOutputCodec(RoundOutput, "object")),
        "the end of what each script printed (``RoundOutput``), at most ``MAX_OUTPUT_BYTES`` bytes for each script, "
        "also of a failed round. Left out when Harbor stored none.",
        default=None,
        omit_default=True,
    )

    def check_values(self) -> None:
        if self.error is not None and not self.error.strip():
            raise MessageError("error is a non-empty string or null", key="error")
        if self.error is not None and self.check is not None:
            raise MessageError("a failed round has no check", key="check")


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
