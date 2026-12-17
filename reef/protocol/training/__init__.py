"""Training contracts shared by Control, Data and training workers.

Requests select trajectory sets or benchmarks. Control resolves the selectors
before it queues work. The requests module owns the request and its receipt.
The requirements module checks the requirements attached to a request.
The job_data module defines samples on disk, their digest and job outcomes.
The local module defines snapshot starts and local job files.
The jobs module defines the job messages and checkpoints.
The queues module defines work kinds, contracts and item metadata.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Self

from reef.protocol.base import JsonValue
from reef.protocol.message import MessageError

JobDataKind = Literal["trajectory", "task"]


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


SourceCounts = tuple[tuple[TrainingSource, int], ...]


def source_fields(counts: SourceCounts) -> dict[str, JsonValue]:
    """Omit sources for an older request with no saved selection."""
    if not counts:
        return {}
    return {"sources": [{**source.to_json(), "count": count} for source, count in counts]}


def utc_time(seconds: float) -> str:
    """Format Unix seconds as an ISO 8601 UTC timestamp for job and request listings."""
    return datetime.fromtimestamp(seconds, UTC).isoformat()


__all__ = [
    "JobDataKind",
    "SourceCounts",
    "TrainingSource",
    "command_sets",
    "request_sets",
    "source_fields",
    "utc_time",
]
