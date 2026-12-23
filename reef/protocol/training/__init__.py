"""Training requests and job inputs and outputs for component authors.

Requests select trajectory sets or benchmarks. Control resolves the selectors
before it queues work. The requests module defines a training request.
The requirements module checks the requirements attached to a request.
The job_data module defines job inputs and outcomes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from reef.protocol.base import JsonValue, MessageError
from reef.protocol.samples import SampleKind as JobDataKind
from reef.protocol.training.job_data import JobData, JobOutcome, trajectories, trajectory_groups
from reef.protocol.training.requests import TrainingRequest


#: The most times that one job trains each trajectory of a set.
MAX_REPEAT = 100


@dataclass(frozen=True)
class TrainingSource:
    """One selector of a training request.

    Values: a trajectory set has a name and an optional scenario filter. A benchmark has a name.
    Both refer to the scenario owner's store. A benchmark selects its training uses in the active scenario.
    ``repeat`` sets how much of a trajectory set trains: an integer from 1 to ``MAX_REPEAT``, or a float in that range
    or between 0 and 1 that is no whole number. The job trains each trajectory as often as the integer part of
    ``repeat``, and a share of the trajectories one time more, the share that is the fractional part. So 0.5 trains one
    half of the set once, and 2.5 trains the set twice and one half of it a third time. A benchmark has ``repeat`` 1.
    It is an option of the selection and no part of its identity, so two sources
    that differ only in ``repeat`` are equal.

    Pass the result of ``selector()`` in the ``sets`` list of a train call.
    """

    kind: str
    name: str
    scenario: str | None = None
    repeat: int | float = field(default=1, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in ("set", "benchmark"):
            raise MessageError("unknown training source")
        if not isinstance(self.name, str) or not self.name.strip():
            raise MessageError("a set or benchmark needs a non-empty name")
        if self.scenario is not None and (
            self.kind != "set" or not isinstance(self.scenario, str) or not self.scenario
        ):
            raise MessageError("only a trajectory set can name a non-empty scenario")
        is_count = type(self.repeat) is int and 1 <= self.repeat <= MAX_REPEAT
        is_fraction = type(self.repeat) is float and 0 < self.repeat < MAX_REPEAT and not self.repeat.is_integer()
        if not (is_count or is_fraction):
            raise MessageError(
                f"repeat must be a number above 0 and at most {MAX_REPEAT}, with a whole number as an integer"
            )
        if self.repeat != 1 and self.kind != "set":
            raise MessageError("only a trajectory set can repeat")

    def selector(self) -> dict[str, JsonValue]:
        """The public selector. Only the queue stores the positions of resolved samples."""
        if self.kind == "benchmark":
            return {"benchmark": self.name}
        return {"name": self.name, **self.options()}

    def options(self) -> dict[str, JsonValue]:
        """The optional fields that this source sets, as both JSON forms hold them."""
        return {
            **({"scenario": self.scenario} if self.scenario else {}),
            **({"repeat": self.repeat} if self.repeat != 1 else {}),
        }

    def to_json(self) -> dict[str, JsonValue]:
        return {"kind": self.kind, "name": self.name, **self.options()}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Self:
        return cls(value.get("kind", ""), value.get("name", ""), value.get("scenario"), value.get("repeat", 1))


def command_sets(body: Mapping[str, Any]) -> tuple[TrainingSource, ...]:
    """Validate selectors before a recipe step or an external command can supply inputs."""
    if body.keys() & {"samples", "sample_ids", "sources", "extra_positions", "datasets", "task_datasets"}:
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
        elif "name" in chosen and chosen.keys() <= {"name", "scenario", "repeat"}:
            scenario = chosen.get("scenario")
            repeat = chosen.get("repeat", 1)
            sets.append(TrainingSource("set", chosen["name"], None if scenario == "" else scenario, repeat))
        else:
            raise MessageError("each set must name a trajectory set or benchmark")
    if len(set(sets)) != len(sets):
        raise MessageError("sets must not name one set twice")
    if len({source.kind for source in sets}) > 1:
        raise MessageError("sets cannot mix trajectories and tasks")
    return tuple(sets)


__all__ = [
    "MAX_REPEAT",
    "JobData",
    "JobDataKind",
    "JobOutcome",
    "TrainingRequest",
    "TrainingSource",
    "trajectories",
    "trajectory_groups",
]
