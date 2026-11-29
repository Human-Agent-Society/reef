"""Training-request validation and the queued request value."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from reef.core.messages import Message, MessageError
from reef.core.requirements import parse_requires
from reef.core.values import JsonValue

ClientReport = dict[str, str | dict[str, bool]]


#: At most this many commands in one report.
MAX_CLIENT_COMMANDS = 64
#: At most this many bytes of JSON in a request's job parameters.
MAX_PARAMETERS_BYTES = 16384
CLIENT_WORD = re.compile(r"[A-Za-z0-9._+\- ()]{1,64}")
COMMAND_NAME = re.compile(r"[A-Za-z0-9._+\-]{1,40}")


def parse_client(value: object) -> ClientReport:
    """A client's report of its machine: ``platform``, ``arch`` and ``release`` as short words, and ``commands``
    mapping a command name to whether it is on the PATH, at most ``MAX_CLIENT_COMMANDS``. The report only
    informs a proposer, so what does not fit that shape is dropped rather than refusing the request; it is the
    client's word, data a proposer reads, never a request."""
    if not isinstance(value, Mapping):
        return {}
    parsed: ClientReport = {}
    for key in ("platform", "arch", "release"):
        word = value.get(key)
        if isinstance(word, str) and CLIENT_WORD.fullmatch(word.strip()):
            parsed[key] = word.strip()
    commands = value.get("commands")
    if isinstance(commands, Mapping):
        kept = {
            name: present
            for name, present in commands.items()
            if isinstance(name, str) and COMMAND_NAME.fullmatch(name) and isinstance(present, bool)
        }
        if kept:
            parsed["commands"] = dict(list(kept.items())[:MAX_CLIENT_COMMANDS])
    return parsed


def request_parameter(request: TrainingRequest) -> dict[str, Any]:
    """``request`` as the ``request`` job parameter of a stage that reads training requests: its ID and its fields
    without ``samples``, which the job data directory holds."""
    fields = {key: value for key, value in request.to_json().items() if key != "samples"}
    return {"id": request.id, **fields}


def request_from_parameters(parameters: Mapping[str, Any]) -> TrainingRequest | None:
    """The training request of the ``request`` parameter that ``request_parameter`` wrote, or None; ``ValueError``
    for another value."""
    value = parameters.get("request")
    if value is None:
        return None
    if not isinstance(value, Mapping) or not isinstance(value.get("id"), str) or not value["id"]:
        raise ValueError("parameters.request must be a training request with its id, or null")
    return TrainingRequest.from_json(value, request_id=value["id"])


@dataclass(frozen=True)
class TrainingRequest(Message):
    """A training request, independent of inference batches and feedback.

    ``id`` is the request ID (``reef.train.training_requests``), or empty when the caller gave none.
    Session and artifact identify the request's source; they do not select an inference batch.
    ``requires`` is what the change needs from the person's machine, at most
    ``MAX_REQUIRES`` ``{name, kind, check}`` items of the shape
    ``reef.core.requirements.parse_requires`` admits; default none.
    ``client`` is the requesting client's report of its machine (see
    :func:`reef.core.training_request.parse_client`); empty when it sent none.
    ``parameters`` are the parameters of the request's training job, merged into the recipe's; empty when it sent none.
    ``samples`` are the IDs of the samples that the request's job trains; empty when it named none.
    ``train_from`` is the ID of the artifact that the request's job starts from, or None: the job then starts from
    the scenario's training start.

    As a message, a request is the payload of one item of the training request queue. Its JSON holds every field
    but ``id``, because the item ID is the request ID:

    - ``text`` (string): what the person asks the training to change; not blank, at most 4000 characters.
    - ``session`` (string): the session that the request came from; can be empty.
    - ``artifact_id`` (string): the artifact that the person used when they asked; can be empty.
    - ``requires`` (list of objects): the ``{name, kind, check?, prompt?}`` items; can be empty.
    - ``client`` (object, left out when empty): ``platform``, ``arch`` and ``release`` (strings) and ``commands``
      (an object of booleans) that the client reported.
    - ``parameters`` (object, left out when empty): at most ``MAX_PARAMETERS_BYTES`` bytes of JSON.
    - ``samples`` (list of strings, left out when empty): distinct non-empty sample IDs.
    - ``train_from`` (string, left out when None): a non-empty artifact ID.

    So ``from_json(request.to_json(), request_id=request.id) == request``. For a request with an empty ID, this is
    the round trip that ``Message`` states. A reader of a queue item sets the item ID (``request_of``).

    Purpose: ``POST /reef/train`` and the training manager make one (``from_json``), control files it in the
    training request queue (``ScenarioTrainingRequests.file``), and the trainers read the queued ones.
    ``from_json`` checks a body, so it is the check of a new request as well as the reader of a stored one. The
    constructor takes values that are already valid and does not check them again.
    """

    text: str
    session: str
    artifact_id: str
    id: str = ""
    # Out of the hash: the items are dicts, and the frozen contract is what the other fields carry.
    requires: tuple[Mapping[str, str], ...] = field(default=(), hash=False)
    client: Mapping[str, str | dict[str, bool]] = field(default_factory=dict, hash=False)
    parameters: Mapping[str, Any] = field(default_factory=dict, hash=False)
    samples: tuple[str, ...] = ()
    train_from: str | None = None

    @classmethod
    def from_json(cls, value: Mapping[str, Any], *, request_id: str = "") -> Self:
        """Check a request body and build the request, with ``request_id`` as its ID.

        Keys that are not fields, such as an ``id`` that a client sent, are ignored. The text is kept as it is,
        missing ``requires`` give none, and a ``client`` report keeps only the entries that fit its shape. Every
        other bad field raises ``MessageError`` naming it.
        """
        fields: dict[str, str] = {}
        for key in ("text", "session", "artifact_id"):
            text = value.get(key)
            if not isinstance(text, str):
                raise MessageError(f"{key} must be a string")
            fields[key] = text
        if not fields["text"].strip():
            raise MessageError("text must be a non-empty string")
        if len(fields["text"]) > 4000:
            raise MessageError("text must not exceed 4000 characters")
        try:
            requires = parse_requires(value.get("requires"))
        except ValueError as exc:
            raise MessageError(str(exc)) from exc
        parameters = value.get("parameters", {})
        if not isinstance(parameters, Mapping) or not all(isinstance(key, str) for key in parameters):
            raise MessageError("parameters must be a JSON object")
        try:
            encoded = json.dumps(parameters, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise MessageError(f"parameters must be JSON: {exc}") from exc
        if len(encoded.encode()) > MAX_PARAMETERS_BYTES:
            raise MessageError(f"parameters must not exceed {MAX_PARAMETERS_BYTES} bytes of JSON")
        samples = value.get("samples", ())
        if "samples" in value and (
            not isinstance(samples, list)
            or not samples
            or any(not isinstance(sample_id, str) or not sample_id for sample_id in samples)
            or len(set(samples)) != len(samples)
        ):
            raise MessageError("samples must be a non-empty list of distinct non-empty sample IDs")
        train_from = value.get("train_from")
        if "train_from" in value and (not isinstance(train_from, str) or not train_from):
            raise MessageError("train_from must be a non-empty artifact ID")
        return cls(
            text=fields["text"],
            session=fields["session"],
            artifact_id=fields["artifact_id"],
            id=request_id,
            requires=tuple(requires),
            client=parse_client(value.get("client")),
            parameters=json.loads(encoded),
            samples=tuple(samples),
            train_from=train_from,
        )

    def to_json(self) -> dict[str, JsonValue]:
        """The JSON of the request without its ID: the payload of its queue item."""
        client: dict[str, JsonValue] = {
            key: word if isinstance(word, str) else dict(word) for key, word in self.client.items()
        }
        return {
            "text": self.text,
            "session": self.session,
            "artifact_id": self.artifact_id,
            "requires": [dict(item) for item in self.requires],
            # Only when the client reported one, so a request without it keeps its earlier shape.
            **({"client": client} if client else {}),
            **({"parameters": dict(self.parameters)} if self.parameters else {}),
            **({"samples": list(self.samples)} if self.samples else {}),
            **({"train_from": self.train_from} if self.train_from else {}),
        }
