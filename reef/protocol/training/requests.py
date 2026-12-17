"""Training requests from admission through the commit that consumes them.

Control resolves public selectors to sample IDs before enqueueing. The queue item
carries the request ID and orders work within one scenario. Public summaries
report counts without disclosing the stored sample IDs or their positions.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Self

from reef.protocol.base import JsonValue
from reef.protocol.message import EmptyMessage, Message, MessageError
from reef.protocol.queue import NewWork, QueueContract, WorkItem, WorkKind
from reef.protocol.training import SourceCounts, TrainingSource, command_sets, source_fields, utc_time
from reef.protocol.training.requirements import parse_requires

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
    without the sample IDs or their source positions."""
    fields = {key: value for key, value in request.to_json().items() if key not in ("samples", "sources")}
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


# Positions point into the request's distinct sample IDs. Overlapping sources share positions.
SourceMembers = tuple[tuple[TrainingSource, tuple[int, ...]], ...]


def read_members(value: object, size: int) -> SourceMembers:
    """Read a stored selection. Each source is non-empty and their union covers every sample."""
    members = decode_members(value)
    validate_members(members, size)
    return members


def decode_members(value: object) -> SourceMembers:
    """Convert the stored selectors and position arrays to the request's tuple representation."""
    if not isinstance(value, list) or not value:
        raise MessageError("sources must be a non-empty list")
    members: list[tuple[TrainingSource, tuple[int, ...]]] = []
    for entry in value:
        if not isinstance(entry, dict):
            raise MessageError("a source must be an object")
        positions = entry.get("positions")
        if not isinstance(positions, list):
            raise MessageError("invalid source positions")
        members.append((TrainingSource.from_json(entry), tuple(positions)))
    return tuple(members)


def validate_members(members: SourceMembers, size: int) -> None:
    """Every source contributes distinct positions and together they cover the selection."""
    seen: set[TrainingSource] = set()
    covered: set[int] = set()
    for source, positions in members:
        if (
            not isinstance(source, TrainingSource)
            or source in seen
            or not isinstance(positions, tuple)
            or not positions
            or any(type(index) is not int or not 0 <= index < size for index in positions)
            or len(set(positions)) != len(positions)
        ):
            raise MessageError("invalid source positions")
        seen.add(source)
        covered.update(positions)
    if len(covered) != size:
        raise MessageError("sources must cover all samples")


@dataclass(frozen=True)
class TrainingRequest(Message):
    """The payload of a ``training_requests`` item: what a person asks one training of the scenario to change.

    The JSON holds every field but ``id``, the request ID, because the item ID is the request ID; ``request_of`` sets
    it, and it is empty when the caller gave none. ``from_command`` checks the external request. Control
    resolves its sets and records their membership before it queues this internal message.

    JSON keys:

    - ``text`` (string): what the person asks the training to change; not blank, at most 4000 characters.
    - ``session`` (string): the session that the request came from; can be empty. With ``artifact_id`` it names the
      request's source; it does not select an inference batch.
    - ``artifact_id`` (string): the artifact that the person used when they asked; can be empty.
    - ``requires`` (list of object): what the change needs from the person's machine: at most ``MAX_REQUIRES``
      ``{name, kind, check?, prompt?}`` items (``reef.protocol.training.requirements.parse_requires``).
      A missing or null list reads as an empty list.
    - ``client`` (object): the requesting client's report of its machine (``parse_client``): ``platform``, ``arch``
      and ``release`` (strings) and ``commands`` (an object of booleans). Left out when empty. A reader keeps only the
      entries that fit this shape.
    - ``parameters`` (object): the parameters of the request's training job, merged into the recipe's; at most
      ``MAX_PARAMETERS_BYTES`` bytes of JSON. Left out when empty; missing reads as ``{}``.
    - ``samples`` (list of string): the distinct non-empty IDs of the samples that the request's job trains; not empty
      when present. Left out when empty; missing reads as none.
    - ``sources`` (list of object): control's snapshot. Each entry gives the source ``kind`` (set or
      benchmark), its ``name``, optional set ``scenario`` and non-empty
      ``positions`` (distinct zero-based indices in ``samples``). Sources can overlap. Missing on old requests.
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
    sources: SourceMembers = ()

    def __post_init__(self) -> None:
        for key, text in (
            ("text", self.text),
            ("session", self.session),
            ("artifact_id", self.artifact_id),
            ("id", self.id),
        ):
            if not isinstance(text, str):
                raise MessageError(f"{key} must be a string")
        if not self.text.strip():
            raise MessageError("text must be a non-empty string")
        if len(self.text) > 4000:
            raise MessageError("text must not exceed 4000 characters")
        try:
            requires = parse_requires(self.requires)
        except ValueError as exc:
            raise MessageError(str(exc)) from exc
        object.__setattr__(self, "requires", tuple(requires))
        object.__setattr__(self, "client", parse_client(self.client))
        if not isinstance(self.parameters, Mapping) or not all(isinstance(key, str) for key in self.parameters):
            raise MessageError("parameters must be a JSON object")
        try:
            encoded = json.dumps(self.parameters, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise MessageError(f"parameters must be JSON: {exc}") from exc
        if len(encoded.encode()) > MAX_PARAMETERS_BYTES:
            raise MessageError(f"parameters must not exceed {MAX_PARAMETERS_BYTES} bytes of JSON")
        object.__setattr__(self, "parameters", json.loads(encoded))
        if (
            not isinstance(self.samples, tuple)
            or any(not isinstance(sample_id, str) or not sample_id for sample_id in self.samples)
            or len(set(self.samples)) != len(self.samples)
        ):
            raise MessageError("samples must be a non-empty list of distinct non-empty sample IDs")
        if self.train_from is not None and (not isinstance(self.train_from, str) or not self.train_from):
            raise MessageError("train_from must be a non-empty artifact ID")
        if not isinstance(self.isolated, bool):
            raise MessageError("isolated must be a boolean")
        if self.isolated and self.train_from is None:
            raise MessageError("isolated training requires train_from")
        if self.sources:
            validate_members(self.sources, len(self.samples))

    @property
    def source_counts(self) -> SourceCounts:
        return tuple((source, len(positions)) for source, positions in self.sources)

    @classmethod
    def from_command(cls, body: Mapping[str, Any], *, request_id: str = "") -> tuple[Self, tuple[TrainingSource, ...]]:
        """Parse a public or recipe command. Only persisted messages can contain resolved input IDs."""
        sets = command_sets(body)
        return cls.from_json(body, request_id=request_id), sets

    @classmethod
    def from_json(cls, value: Mapping[str, Any], *, request_id: str = "") -> Self:
        """Read a stored request or the fields checked by ``from_command``, with ``request_id`` as its ID.

        Keys that are not fields, such as an ``id`` that a client sent, are ignored. The text is kept as it is,
        missing ``requires`` give none, and a ``client`` report keeps only the entries that fit its shape. Every
        other bad field raises ``MessageError`` naming it.
        """
        samples = value.get("samples", ())
        if "samples" in value and (not isinstance(samples, list) or not samples):
            raise MessageError("samples must be a non-empty list of distinct non-empty sample IDs")
        if "train_from" in value and value["train_from"] is None:
            raise MessageError("train_from must be a non-empty artifact ID")
        return cls(
            text=value.get("text", None),
            session=value.get("session", None),
            artifact_id=value.get("artifact_id", None),
            id=request_id,
            requires=value.get("requires", ()),
            client=value.get("client", {}),
            parameters=value.get("parameters", {}),
            samples=tuple(samples),
            train_from=value.get("train_from"),
            isolated=value.get("isolated", False),
            sources=decode_members(value["sources"]) if "sources" in value else (),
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
            **(
                {"sources": [{**source.to_json(), "positions": list(indices)} for source, indices in self.sources]}
                if self.sources
                else {}
            ),
            **({"train_from": self.train_from} if self.train_from else {}),
            **({"isolated": True} if self.isolated else {}),
        }


#: The queue of training requests.
TRAINING_REQUESTS_QUEUE = "training_requests"
REQUEST_KIND_PREFIX = "training_request:"
#: The ``WorkItem.metadata`` key that holds what the failed step of a request said.
REQUEST_FAILURE_KEY = "failure"
#: The failure of a request that a client cancelled (``ScenarioTrainingRequests.cancel``).
REQUEST_CANCELLED_ERROR = "cancelled by request"


def training_request_kind(scenario: str) -> str:
    """The work-item kind of the requests of ``scenario``."""
    return REQUEST_KIND_PREFIX + scenario


@dataclass(frozen=True)
class RequestConsumed(Message):
    """The result of a ``training_requests`` item whose request a training commit consumed.

    JSON keys:

    - ``consumed`` (boolean): always true. No code reads it; the item's state ``finished`` says the same.

    Purpose: control's ``ScenarioTrainingRequests.settle`` stores it when it finishes the item of a consumed request;
    no code reads it.
    """

    def to_json(self) -> dict[str, JsonValue]:
        return {"consumed": True}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if value.get("consumed") is not True:
            raise MessageError("consumed must be true")
        return cls()


#: The one kind of item of the training request queue: a request of one scenario.
TRAINING_REQUEST_KIND_CONTRACT = WorkKind(
    REQUEST_KIND_PREFIX + "{scenario}",
    "Train once on what the person asked for; the item ID is the request ID, and the item waits until a training "
    "commit consumes the request.",
    TrainingRequest,
    RequestConsumed,
    EmptyMessage,
)

#: The training request queue: control files each ``POST /reef/train`` request and gives it to the trainers.
TRAINING_REQUESTS_CONTRACT = QueueContract(
    TRAINING_REQUESTS_QUEUE,
    "The training requests that wait for a commit, in the order they came, one serial key per scenario.",
    producers=("control",),
    consumers=("control",),
    kinds=(TRAINING_REQUEST_KIND_CONTRACT,),
    metadata={
        REQUEST_FAILURE_KEY: "A string: what the failed step of the request said, or REQUEST_CANCELLED_ERROR when a "
        "client cancelled it. Control writes it; the trainers then consume the request with a skip row and no job, "
        "and a job of the request that control submits later is cancelled.",
    },
)


def request_work(scenario: str, request: TrainingRequest) -> NewWork:
    """Use the scenario for both the work kind suffix and the ordering key."""
    return TRAINING_REQUEST_KIND_CONTRACT.new_work(
        TRAINING_REQUESTS_QUEUE, request.id, scenario, training_request_kind(scenario), request, serial_key=scenario
    )


def request_of(item: WorkItem) -> TrainingRequest:
    """The training request of the queue item ``item``, with the item ID as its ID.

    Raises:
        MessageError: ``item`` is not a training request item, or its payload is not a valid request.
    """
    return replace(TRAINING_REQUEST_KIND_CONTRACT.payload_of(item), id=item.id)


def request_failure(item: WorkItem) -> str | None:
    """What the failed step of the request ``item`` said (``metadata["failure"]``), or None while no step failed."""
    if REQUEST_FAILURE_KEY not in item.metadata:
        return None
    return str(item.metadata[REQUEST_FAILURE_KEY])


@dataclass(frozen=True)
class RequestCancel:
    """The result of one cancel of a training request.

    Values: ``queued`` is whether no commit had consumed the request, so the cancel made it fail and it trains no
    job. ``job`` is the newest training job of the request after the cancel, as ``job_json`` gives it, or None for a
    request with no job.
    Purpose: ``Dispatcher.cancel_request`` makes it, and the cancel route answers with it.
    """

    queued: bool
    job: dict[str, JsonValue] | None

    def to_json(self, scenario: str, request_id: str) -> dict[str, JsonValue]:
        """Include the request identity and the latest job, if the request started one."""
        return {"scenario": scenario, "request_id": request_id, "queued": self.queued, "job": self.job}


def request_json(item: WorkItem) -> dict[str, JsonValue]:
    """The training request of the ``training_requests`` item ``item`` as ``GET /reef/scenarios/{scenario}/requests``
    lists it.

    JSON keys:

    - ``id``: the request's ID, which the ``request.id`` of its job repeats.
    - ``text``: what the person asked.
    - ``sources``: the selectors and counts at admission, when known.
    - ``sample_count``: the number of samples that the request names, 0 or more.
    - ``train_from``: the artifact that the job starts from, or None.
    - ``created_at``: the ISO 8601 UTC time at which control stored the request.
    - ``state``: ``queued`` while no commit consumed the request and its step did not fail; ``failed`` when its step
      failed or a person cancelled it, before or after a commit consumed it; ``consumed`` when a commit consumed it
      otherwise, so its job is in the scenario's jobs.
    - ``error``: what the failed step said, ``REQUEST_CANCELLED_ERROR`` for a cancelled request; None unless
      ``state`` is ``failed``.
    """
    request = request_of(item)
    failure = request_failure(item)
    return {
        "id": request.id,
        "text": request.text,
        "sample_count": len(request.samples),
        **source_fields(request.source_counts),
        "train_from": request.train_from,
        "created_at": utc_time(item.created_at),
        "state": "failed" if failure is not None else "consumed" if item.final else "queued",
        "error": failure,
    }
