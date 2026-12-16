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


@dataclass(frozen=True)
class TrainingSource:
    """One selector of a training request.

    Values: a trajectory set has a name and an optional scenario filter. A benchmark has a name.
    Both refer to the scenario owner's store. A benchmark selects its training uses in the active scenario.

    Purpose: admission records which selected IDs each source contributed. Job listings repeat the
    selectors with counts, without exposing IDs or depending on current membership.
    """

    kind: str
    name: str
    scenario: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("set", "benchmark"):
            raise MessageError("unknown training source")
        if not isinstance(self.name, str) or not self.name.strip():
            raise MessageError("a set or benchmark needs a non-empty name")
        if self.scenario is not None and (
            self.kind != "set" or not isinstance(self.scenario, str) or not self.scenario
        ):
            raise MessageError("only a trajectory set can name a non-empty scenario")

    def selector(self) -> dict[str, JsonValue]:
        """The public selector. Only the queue stores the positions of resolved samples."""
        if self.kind == "benchmark":
            return {"benchmark": self.name}
        return {"name": self.name, **({"scenario": self.scenario} if self.scenario else {})}

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "kind": self.kind,
            "name": self.name,
            **({"scenario": self.scenario} if self.scenario else {}),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Self:
        return cls(value.get("kind", ""), value.get("name", ""), value.get("scenario"))


def command_sets(body: Mapping[str, Any]) -> tuple[TrainingSource, ...]:
    """Validate selectors before a recipe step or an external command can supply inputs."""
    if body.keys() & {"samples", "sample_ids", "sources", "datasets", "task_datasets"}:
        raise MessageError("select training data with sets, using trajectory sets or benchmarks")
    if "sets" in body and body["sets"] is None:
        raise MessageError("sets must be a non-empty list")
    return request_sets(body.get("sets"))


def request_sets(value: object) -> tuple[TrainingSource, ...]:
    """The distinct selectors of a train call. Tasks always use the training scenario's train split."""
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise MessageError("sets must be a non-empty list")
    sets: list[TrainingSource] = []
    for chosen in value:
        if not isinstance(chosen, Mapping):
            raise MessageError("each set must be an object")
        if set(chosen) == {"benchmark"}:
            sets.append(TrainingSource("benchmark", chosen["benchmark"]))
        elif "name" in chosen and chosen.keys() <= {"name", "scenario"}:
            scenario = chosen.get("scenario")
            sets.append(TrainingSource("set", chosen["name"], None if scenario == "" else scenario))
        else:
            raise MessageError("each set must name a trajectory set or benchmark")
    if len(set(sets)) != len(sets):
        raise MessageError("sets must not name one set twice")
    if len({source.kind for source in sets}) > 1:
        raise MessageError("sets cannot mix trajectories and tasks")
    return tuple(sets)


# Positions point into the request's distinct sample IDs. Overlapping sources share positions.
SourceMembers = tuple[tuple[TrainingSource, tuple[int, ...]], ...]
SourceCounts = tuple[tuple[TrainingSource, int], ...]


def read_members(value: object, size: int) -> SourceMembers:
    """Read a stored selection. Each source is non-empty and their union covers every sample."""
    if not isinstance(value, list) or not value:
        raise MessageError("sources must be a non-empty list")
    members: dict[TrainingSource, tuple[int, ...]] = {}
    covered: set[int] = set()
    for entry in value:
        if not isinstance(entry, dict):
            raise MessageError("a source must be an object")
        source = TrainingSource.from_json(entry)
        positions = entry.get("positions")
        if (
            source in members
            or not isinstance(positions, list)
            or not positions
            or any(type(index) is not int or not 0 <= index < size for index in positions)
            or len(set(positions)) != len(positions)
        ):
            raise MessageError("invalid source positions")
        members[source] = tuple(positions)
        covered.update(positions)
    if len(covered) != size:
        raise MessageError("sources must cover all samples")
    return tuple(members.items())


def source_fields(counts: SourceCounts) -> dict[str, JsonValue]:
    """Omit sources for an older request with no saved selection."""
    if not counts:
        return {}
    return {"sources": [{**source.to_json(), "count": count} for source, count in counts]}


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
      ``{name, kind, check?, prompt?}`` items (``reef.core.requirements.parse_requires``); can be empty. Missing or
      null reads as none.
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
            sources=read_members(value["sources"], len(samples)) if "sources" in value else (),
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
