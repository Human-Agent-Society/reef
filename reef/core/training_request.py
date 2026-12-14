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
class TrainingRequestSet:
    """A trajectory set that the body of ``POST /reef/train`` names in ``sets``.

    Values: ``name`` is a non-empty set name. ``scenario`` is None or a non-empty scenario name. The value stands for
    the trajectory items of the training scenario's owner whose metadata ``trajectory_sets`` holds ``name``, only
    those that ``scenario`` uses when it is not None.

    JSON keys:

    - ``name`` (string): the set's name; not empty.
    - ``scenario`` (string): the scenario whose items of the set count. Missing, null or empty reads as None.

    Purpose: ``request_sets`` reads them from the body, and ``reef.control.ingest.file_request`` adds the IDs of their
    items to the request's ``samples``. A queued request holds no set, only the samples.
    """

    name: str
    scenario: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise MessageError("a set's name must be a non-empty string")
        if self.scenario == "":
            raise MessageError("a set's scenario must be None or a non-empty string")


def request_sets(value: object) -> tuple[TrainingRequestSet, ...]:
    """The sets of the ``sets`` key of a ``POST /reef/train`` body: none for a missing or null value, else a non-empty
    list of distinct ``TrainingRequestSet`` objects in JSON. Raise ``MessageError`` for another value."""
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise MessageError("sets must be a non-empty list of {name, scenario?}")
    sets: list[TrainingRequestSet] = []
    for chosen in value:
        if not isinstance(chosen, Mapping) or not isinstance(chosen.get("name"), str):
            raise MessageError("each set must be {name, scenario?} with a string name")
        scenario = chosen.get("scenario")
        if scenario is not None and not isinstance(scenario, str):
            raise MessageError("a set's scenario must be a string")
        sets.append(TrainingRequestSet(chosen["name"], scenario or None))
    if len(set(sets)) != len(sets):
        raise MessageError("sets must not name one set twice")
    return tuple(sets)


@dataclass(frozen=True)
class TrainingRequest(Message):
    """The payload of a ``training_requests`` item: what a person asks one training of the scenario to change.

    The JSON holds every field but ``id``, the request ID, because the item ID is the request ID; ``request_of`` sets
    it, and it is empty when the caller gave none. ``from_json`` also checks the body of ``POST /reef/train``: it
    ignores keys that are not listed here, such as an ``id`` that a client sent, and ``sets``, which control reads
    with ``request_sets`` and adds to ``samples`` before it queues the request.

    JSON keys:

    - ``text`` (string): what the person asks the training to change; not blank, at most 4000 characters.
    - ``session`` (string): the session that the request came from; can be empty. With ``artifact_id`` it names the
      request's source; it does not select an inference batch.
    - ``artifact_id`` (string): the artifact that the person used when they asked; can be empty.
    - ``requires`` (list of object): what the change needs from the person's machine: at most ``MAX_REQUIRES``
      ``{name, kind, check?, prompt?}`` items (``reef.core.requirements.parse_requires``); can be empty. Missing or
      null reads as none.
    - ``client`` (object): the requesting client's report of its machine (``parse_client``): ``platform``, ``arch``
      and ``release`` (strings) and ``commands`` (an object of booleans). Left out when empty. A reader keeps only the
      entries that fit this shape.
    - ``parameters`` (object): the parameters of the request's training job, merged into the recipe's; at most
      ``MAX_PARAMETERS_BYTES`` bytes of JSON. Left out when empty; missing reads as ``{}``.
    - ``samples`` (list of string): the distinct non-empty IDs of the samples that the request's job trains; not empty
      when present. Left out when empty; missing reads as none.
    - ``train_from`` (string): the non-empty ID of the artifact that the request's job starts from. Left out when
      null; when it is missing, the job starts from the scenario's training start.
    - ``isolated`` (boolean): true for a recipe's candidate job. Requires ``train_from``. Its checkpoints
      never activate automatically. Left out when false, the default.

    Purpose: control makes it in ``POST /reef/train`` (``reef.control.ingest.file_request``) and in the training
    manager (``from_json``), and files it in the queue (``ScenarioTrainingRequests.file``); control's trainers read the
    queued requests (``ScenarioTrainingRequests.queued``).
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
    isolated: bool = False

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
        isolated = value.get("isolated", False)
        if not isinstance(isolated, bool):
            raise MessageError("isolated must be a boolean")
        if isolated and train_from is None:
            raise MessageError("isolated training requires train_from")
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
            isolated=isolated,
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
            **({"isolated": True} if self.isolated else {}),
        }
