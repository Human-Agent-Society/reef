"""Harness imports shared by the HTTP routes, the harness service and Control.

The item ID covers every field of the submitted body. A result carries either
the committed tree's identity or the reason Control refused the import.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Self, TypeGuard, get_args

from reef.core.message_fields import BOOLEAN, STRING, TEXT, choice, listed
from reef.core.messages import (
    DeclarativeMessage,
    EmptyMessage,
    Message,
    message_field,
    read_object,
    read_optional_object,
)
from reef.core.work.queue import QueueContract, WorkKind
from reef.protocol.base import JsonValue, MessageError

#: The queue of control's harness syncs, and the kind of its items.
HARNESS_SYNC_QUEUE = "harness_sync"
HARNESS_SYNC_KIND = "harness_sync"
#: The kinds of a refused import, by the HTTP status that the harness service answers: 409, 404, 404 and 400.
RefusalKind = Literal["conflict", "scenario_not_found", "not_found", "invalid"]
REFUSAL_KINDS: tuple[RefusalKind, ...] = get_args(RefusalKind)
#: The error of a ``base_artifact_id`` that is not a non-empty string, in the words of ``harness_artifact``.
BASE_ARTIFACT_ERROR = "artifact_id must be a non-empty string"


class HarnessImportAnswer(DeclarativeMessage):
    """The answer of a harness sync: the ``answer`` object of a ``HarnessSyncResult``, and the body of a
    ``POST /reef/harness/import`` response.

    Purpose: control makes it in ``harness_import``, and its ``HarnessSyncWorker`` stores it in a
    ``HarnessSyncResult``; the harness service's ``import_answer`` reads it, and the harness routes send it to the
    client.
    """

    parent_artifact_id: str = message_field(
        "parent_artifact_id", TEXT, "the non-empty ID of the active artifact that the sync merged the files onto."
    )
    merged: bool = message_field(
        "merged",
        BOOLEAN,
        "whether the active tree differs from the tree of the artifact that the client installed, so that the sync "
        "merged the client's changes onto a newer tree.",
    )
    files: tuple[str, ...] = message_field(
        "files", listed(TEXT), "the non-empty paths of the tree after the sync, sorted."
    )
    ignored: tuple[str, ...] = message_field(
        "ignored",
        listed(STRING),
        "the client's paths that no part of the harness takes, sorted; a path can be empty.",
    )
    artifact_id: str = message_field(
        "artifact_id", TEXT, "the non-empty ID of the active harness artifact after the sync."
    )
    changed: bool = message_field(
        "changed",
        BOOLEAN,
        "whether the sync published a new artifact; when false, ``artifact_id`` is ``parent_artifact_id``.",
    )


def is_file_map(value: object) -> TypeGuard[Mapping[str, str]]:
    """Each submitted path has file text. The adapter decides which paths it accepts."""
    return isinstance(value, Mapping) and all(
        isinstance(path, str) and isinstance(text, str) for path, text in value.items()
    )


@dataclass(frozen=True)
class HarnessSyncRequest(Message):
    """The payload of a ``harness_sync`` item: a sync of a person's harness files, the body of
    ``POST /reef/harness/import`` as the client sent it.

    The item keeps every key of the body, because the hash in the item's ID covers the whole body.

    JSON keys:

    - ``files`` (object): each file's path under the adapter's render roots, mapped to the file's text (a string).
    - ``base_artifact_id`` (string or null): the non-empty ID of the harness artifact that the client installed. Left
      out when null, except that a null that the client sent stays. Control refuses a sync without it once it found
      the scenario.
    - ``<other key>`` (any JSON type): another key of the body, as the client sent it. It is written but not read.

    Purpose: the harness service's routes parse the body (``from_json``) and its ``QueuedImports`` stores it;
    control's ``HarnessSyncWorker`` reads it and commits it with ``harness_import``. Control's own app
    (``DirectImports``) commits the body without the queue.
    """

    files: dict[str, str]
    base_artifact_id: str | None = None
    extra: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not is_file_map(self.files):
            raise MessageError("files must map each path under the adapter's roots to the file's text")
        if self.base_artifact_id is not None and (
            not isinstance(self.base_artifact_id, str) or not self.base_artifact_id
        ):
            raise MessageError(BASE_ARTIFACT_ERROR)
        if (
            not isinstance(self.extra, Mapping)
            or "files" in self.extra
            or (
                "base_artifact_id" in self.extra
                and (self.extra["base_artifact_id"] is not None or self.base_artifact_id is not None)
            )
        ):
            raise MessageError("extra holds no files, and a base_artifact_id only as null and without the field")

    def to_json(self) -> dict[str, JsonValue]:
        base: dict[str, JsonValue] = {}
        if self.base_artifact_id is not None:
            base["base_artifact_id"] = self.base_artifact_id
        return {**self.extra, "files": dict(self.files), **base}

    def base_id(self, scenario: str) -> str:
        """Hash the complete body and scenario before the producer adds any retry suffix."""
        encoded = json.dumps({"scenario": scenario, "payload": self.to_json()}, sort_keys=True, separators=(",", ":"))
        return f"{HARNESS_SYNC_KIND}:{hashlib.sha256(encoded.encode()).hexdigest()}"

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        files = value.get("files")
        if not is_file_map(files):
            raise MessageError("files must map each path under the adapter's roots to the file's text")
        base_artifact_id = value.get("base_artifact_id")
        if base_artifact_id is not None and not isinstance(base_artifact_id, str):
            raise MessageError(BASE_ARTIFACT_ERROR)
        fields = {"files"} if base_artifact_id is None else {"files", "base_artifact_id"}
        extra = {key: item for key, item in value.items() if key not in fields}
        return cls(dict(files), base_artifact_id, extra)


class ImportRefusal(DeclarativeMessage):
    """Why control refused a harness sync: the ``refused`` object of a ``HarnessSyncResult``.

    Purpose: control's ``HarnessSyncWorker`` stores it in a ``HarnessSyncResult``; the harness service's
    ``import_answer`` reads it and raises its error.
    """

    kind: RefusalKind = message_field(
        "kind",
        choice(REFUSAL_KINDS),
        '``"conflict"`` (the active tree and the files both changed one file; HTTP 409), '
        '``"scenario_not_found"`` (no such scenario; 404), ``"not_found"`` (no such harness component or '
        'artifact; 404) or ``"invalid"`` (the files or the scenario refuse the sync; 400).',
    )
    message: str = message_field("message", STRING, "the error, for the person.")


@dataclass(frozen=True)
class HarnessSyncResult(Message):
    """The result of a ``harness_sync`` item: control's answer to the sync, or why it refused the sync.

    Exactly one of ``answer`` and ``refused`` is present. A reader that finds ``refused`` not null ignores ``answer``.

    JSON keys:

    - ``answer`` (object, a ``HarnessImportAnswer``): present when control committed the sync; the answer of the sync.
    - ``refused`` (object, an ``ImportRefusal``): present when control refused the sync; why it refused.

    Purpose: control's ``HarnessSyncWorker`` stores it; the harness service's ``import_answer`` reads it.
    """

    outcome: HarnessImportAnswer | ImportRefusal

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, HarnessImportAnswer | ImportRefusal):
            raise MessageError("a harness sync result needs an answer or a refusal")

    def to_json(self) -> dict[str, JsonValue]:
        if isinstance(self.outcome, ImportRefusal):
            return {"refused": self.outcome.to_json()}
        return {"answer": self.outcome.to_json()}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        refused = read_optional_object(value, "refused")
        if refused is not None:
            return cls(ImportRefusal.from_json(refused))
        return cls(HarnessImportAnswer.from_json(read_object(value, "answer")))


#: A ``harness_sync`` item. Its ID is ``harness_sync:<sha256 of the scenario and the payload>``, with ``:<n>`` after
#: it for the n-th item of the same sync.
HARNESS_SYNC_KIND_CONTRACT = WorkKind(
    HARNESS_SYNC_KIND,
    "Commit a sync of a person's harness files onto the active harness of the item's scenario, and answer the "
    "harness service.",
    HarnessSyncRequest,
    HarnessSyncResult,
    EmptyMessage,
)
#: The queue of control's harness syncs.
HARNESS_SYNC_CONTRACT = QueueContract(
    HARNESS_SYNC_QUEUE,
    "The harness syncs that the harness service asks control to commit, for POST /reef/harness/import.",
    ("harness",),
    ("control",),
    (HARNESS_SYNC_KIND_CONTRACT,),
)


#: The variables of a run's environment that set the binding's token limits for the harness: ``REEF_CONTEXT_WINDOW``
#: the context window and ``REEF_MAX_OUTPUT_TOKENS`` the reply budget, each a positive number of tokens.
CONTEXT_WINDOW_ENV = "REEF_CONTEXT_WINDOW"
MAX_OUTPUT_TOKENS_ENV = "REEF_MAX_OUTPUT_TOKENS"


def token_limits(env: Mapping[str, str]) -> tuple[int | None, int | None]:
    """The ``(context window, reply budget)`` in tokens that ``env`` sets with ``CONTEXT_WINDOW_ENV`` and
    ``MAX_OUTPUT_TOKENS_ENV``, None for a variable it does not set. ``ValueError`` for a value that is not a positive
    integer."""
    limits: list[int | None] = []
    for name in (CONTEXT_WINDOW_ENV, MAX_OUTPUT_TOKENS_ENV):
        value = env.get(name)
        if value is None:
            limits.append(None)
            continue
        if not value.strip().isdecimal() or int(value) <= 0:
            raise ValueError(f"{name} must be a positive number of tokens, not {value!r}")
        limits.append(int(value))
    return limits[0], limits[1]
