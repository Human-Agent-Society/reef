"""The resolved training request shared by Control and Data.

The service message extends the learning request with client context and
sample positions. Its original name is part of the published queue schema.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Self

from reef.core.messages import Message
from reef.protocol.base import JsonValue, MessageError
from reef.protocol.training import TrainingSource, command_sets
from reef.protocol.training.requests import TrainingRequest as LearningRequest

SourceCounts = tuple[tuple[TrainingSource, int], ...]
ClientReport = dict[str, str | dict[str, bool]]


#: At most this many commands in one report.
MAX_CLIENT_COMMANDS = 64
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


def request_parameter(request: LearningRequest) -> dict[str, Any]:
    """``request`` as the ``request`` job parameter of a job that reads its request: its ID and its fields
    without the sample IDs, their source positions, and the component, which the job itself names."""
    left_out = ("samples", "sources", "extra_positions", "component", "selection_digest")
    fields = {key: value for key, value in request.to_json().items() if key not in left_out}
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


def source_fields(counts: SourceCounts) -> dict[str, JsonValue]:
    """Omit sources for an older request with no saved selection."""
    if not counts:
        return {}
    return {"sources": [{**source.to_json(), "count": count} for source, count in counts]}


def utc_time(seconds: float) -> str:
    """Format Unix seconds as an ISO 8601 UTC timestamp for job and request listings."""
    return datetime.fromtimestamp(seconds, UTC).isoformat()


@dataclass(frozen=True, kw_only=True)
class TrainingRequest(LearningRequest, Message):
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
    - ``parameters`` (object): the parameters of the request's training job, merged into the scenario's defaults; at most
      ``MAX_PARAMETERS_BYTES`` bytes of JSON. Left out when empty; missing reads as ``{}``.
    - ``samples`` (list of string): the distinct non-empty IDs of the samples that the request's job trains; not empty
      when present. Left out when empty; missing reads as none.
    - ``sources`` (list of object): control's snapshot. Each entry gives the source ``kind`` (set or
      benchmark), its ``name``, optional set ``scenario`` and ``repeat`` (``TrainingSource``, left out when 1) and
      non-empty ``positions`` (distinct zero-based indices in ``samples``). ``positions`` holds only the members that
      train, so a source with a ``repeat`` below 1 lists that share. Sources can overlap. Missing on old requests.
    - ``extra_positions`` (list of integer): the distinct zero-based indices in ``samples`` of the members that train one time
      more than the integer part of their source's ``repeat``. Left out when empty.
    - ``selection_digest`` (string): the SHA-256 of the admitted listing, trainer and repeats. Control alone sets
      it. Omitted on older requests and requests without samples.
    - ``train_from`` (string): the non-empty ID of the artifact that the request's job starts from. Left out when
      null; when it is missing, the job starts from the scenario's training start.
    - ``component`` (string): the scenario component that the request's job trains, a non-empty name such as ``weights``
      or ``harness``. Left out when null: the scenario's one trainer takes the request.
    - ``isolated`` (boolean): true for a job that leaves the training start as it is. Requires ``train_from``. Its checkpoints
      never activate automatically. Left out when false, the default.

    Purpose: control makes it in ``POST /reef/train`` (``reef.control.ingest.file_request``) and in the training
    manager (``from_json``), and files it in the queue (``ScenarioTrainingRequests.file``); control's trainers read the
    queued requests (``ScenarioTrainingRequests.queued``).
    """

    client: Mapping[str, str | dict[str, bool]] = field(default_factory=dict, hash=False)
    samples: tuple[str, ...] = ()
    sources: SourceMembers = ()
    extra_positions: tuple[int, ...] = ()
    component: str | None = None
    selection_digest: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise MessageError("component must be a non-empty component name")
        object.__setattr__(self, "client", parse_client(self.client))
        if (
            not isinstance(self.samples, tuple)
            or any(not isinstance(sample_id, str) or not sample_id for sample_id in self.samples)
            or len(set(self.samples)) != len(self.samples)
        ):
            raise MessageError("samples must be a non-empty list of distinct non-empty sample IDs")
        if self.selection_digest is not None and (
            not self.samples
            or not isinstance(self.selection_digest, str)
            or not re.fullmatch("[0-9a-f]{64}", self.selection_digest)
        ):
            raise MessageError("selection_digest needs samples and a lowercase SHA-256 digest")
        if self.sources:
            validate_members(self.sources, len(self.samples))
        fractional = {
            position
            for source, positions in self.sources
            if source.repeat > 1 and isinstance(source.repeat, float)
            for position in positions
        }
        if (
            not isinstance(self.extra_positions, tuple)
            or any(type(position) is not int for position in self.extra_positions)
            or len(set(self.extra_positions)) != len(self.extra_positions)
            or not fractional.issuperset(self.extra_positions)
        ):
            raise MessageError(
                "extra_positions must hold distinct positions of sources with a fractional repeat above 1"
            )

    @property
    def source_counts(self) -> SourceCounts:
        return tuple((source, len(positions)) for source, positions in self.sources)

    @property
    def repeated_samples(self) -> dict[str, int]:
        """The number of times that the job trains each sample, by ID, for the samples that train more than once."""
        extra = frozenset(self.extra_positions)
        counts = {
            self.samples[position]: int(source.repeat) + (position in extra)
            for source, positions in self.sources
            if source.repeat > 1
            for position in positions
        }
        return {sample_id: count for sample_id, count in counts.items() if count > 1}

    @property
    def trained_count(self) -> int:
        """The number of rows of a job that trains every named sample, each as often as the request asks."""
        repeats = self.repeated_samples
        return sum(repeats.get(sample_id, 1) for sample_id in self.samples)

    @classmethod
    def from_command(cls, body: Mapping[str, Any], *, request_id: str = "") -> tuple[Self, tuple[TrainingSource, ...]]:
        """Parse the training request of a client or of a recipe round.

        Only persisted messages can contain resolved input IDs.
        """
        sets = command_sets(body)
        return cls.from_json(body, request_id=request_id), sets

    @classmethod
    def from_json(cls, value: Mapping[str, Any], *, request_id: str = "") -> Self:
        """Read the queue payload and attach the separately stored request ID."""
        samples = value.get("samples", ())
        if "samples" in value and (not isinstance(samples, list) or not samples):
            raise MessageError("samples must be a non-empty list of distinct non-empty sample IDs")
        if "selection_digest" in value and value["selection_digest"] is None:
            raise MessageError("selection_digest cannot be null")
        extra = value.get("extra_positions", [])
        if not isinstance(extra, list):
            raise MessageError("extra_positions must be a list of positions")
        return replace(
            super().from_json(value, request_id=request_id),
            client=value.get("client", {}),
            samples=tuple(samples),
            sources=decode_members(value["sources"]) if "sources" in value else (),
            extra_positions=tuple(extra),
            component=value.get("component"),
            selection_digest=value.get("selection_digest"),
        )

    def to_json(self) -> dict[str, JsonValue]:
        client: dict[str, JsonValue] = {
            key: word if isinstance(word, str) else dict(word) for key, word in self.client.items()
        }
        return {
            **super().to_json(),
            **({"client": client} if client else {}),
            **({"samples": list(self.samples)} if self.samples else {}),
            **({"selection_digest": self.selection_digest} if self.selection_digest is not None else {}),
            **(
                {"sources": [{**source.to_json(), "positions": list(indices)} for source, indices in self.sources]}
                if self.sources
                else {}
            ),
            **({"extra_positions": list(self.extra_positions)} if self.extra_positions else {}),
            **({"component": self.component} if self.component is not None else {}),
        }


__all__ = [
    "CLIENT_WORD",
    "COMMAND_NAME",
    "MAX_CLIENT_COMMANDS",
    "ClientReport",
    "SourceCounts",
    "SourceMembers",
    "TrainingRequest",
    "parse_client",
    "request_from_parameters",
    "request_parameter",
    "source_fields",
    "utc_time",
]
