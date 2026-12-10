"""The recipe's side of the decision interface, and the reads that control answers for it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from reef.control.recipe.interface.decisions import RecipeDecision
from reef.control.recipe.interface.events import RecipeEvent
from reef.core.job_data import SAMPLE_KINDS, Sample, SampleKind
from reef.core.records_types import AgentRecord
from reef.core.values import JsonValue
from reef.samples.staleness import ServedArtifacts

#: Where an untrained sample came from: the recipe made it, a client uploaded the trajectory, or the scenario
#: imported the task.
SampleOrigin = Literal["recipe", "upload", "imported"]


@dataclass(frozen=True)
class SampleSummary:
    """One stored sample that the recipe's trainer has not trained, without its content.

    Values: ``sample_id`` is the non-empty ID. ``kind`` is ``trajectory`` or ``task``. ``group`` is the non-empty
    group that trains together, or None. ``origin`` is a ``SampleOrigin``. ``split`` is ``train`` or ``eval``; only
    an imported task can be ``eval``. Purpose: ``ControlQueries.untrained_samples`` gives it, so that a recipe can
    choose the samples of a job without reading their content.
    """

    sample_id: str
    kind: SampleKind
    group: str | None
    origin: SampleOrigin
    split: Literal["train", "eval"] = "train"

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("a sample summary names a non-empty sample_id")
        if self.kind not in SAMPLE_KINDS:
            raise ValueError(f"kind is one of {SAMPLE_KINDS}, not {self.kind!r}")
        if self.group is not None and (not isinstance(self.group, str) or not self.group):
            raise ValueError("group is a non-empty string or None")
        if self.origin not in ("recipe", "upload", "imported"):
            raise ValueError(f"origin is recipe, upload or imported, not {self.origin!r}")
        if self.split not in ("train", "eval"):
            raise ValueError(f"split is train or eval, not {self.split!r}")

    def to_json(self) -> dict[str, Any]:
        """This summary as a JSON object, which ``from_json`` reads back."""
        return {
            "sample_id": self.sample_id,
            "kind": self.kind,
            "group": self.group,
            "origin": self.origin,
            "split": self.split,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> SampleSummary:
        """The summary that ``to_json`` wrote. ``KeyError`` or ``ValueError`` for a malformed value."""
        return cls(value["sample_id"], value["kind"], value["group"], value["origin"], value["split"])


class ControlQueries(ABC):
    """The reads that control answers for the recipe of one scenario, while the recipe handles an event.

    Operations: each read returns the scenario's current value and changes nothing. A read names only the
    scenario's own records, samples and state; an ID of another scenario, or an unknown ID, raises ``KeyError``.
    Purpose: control gives one to ``RecipeAlgorithm.handle``; it is the recipe's only view of the scenario.
    """

    @abstractmethod
    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        """The records ``record_ids``, in that order."""

    @abstractmethod
    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Sample, ...]:
        """The stored samples ``sample_ids``, in that order."""

    @abstractmethod
    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        """At most ``limit`` (a positive int) stored samples that the recipe's trainer has not trained, that carry no
        stale mark and that no running job holds, in the order control stored them: the recipe's own samples, uploads
        and imported tasks; another trainer's samples are left out. With ``after``, the samples that follow the sample
        ``after`` in that order: the last ID of the previous page."""

    @abstractmethod
    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple[SampleSummary, ...]:
        """The summaries of the stored samples ``sample_ids``, whether or not they trained: each one once, in the order
        that control stored them, without the IDs that name no stored sample."""

    @abstractmethod
    def imported_tasks(self, split: Literal["train", "eval"]) -> tuple[SampleSummary, ...]:
        """The summaries of the tasks of ``split`` that the scenario imported, whether or not they trained: each one
        once, in the order that control stored them. A recipe reads the content with ``samples``."""

    @abstractmethod
    def running_job_ids(self) -> tuple[str, ...]:
        """The IDs of the scenario's jobs that have not ended."""

    @abstractmethod
    def served(self) -> ServedArtifacts:
        """The artifacts that the scenario serves."""

    @abstractmethod
    def state(self, key: str) -> JsonValue:
        """The value that the recipe stored under ``key`` (``PutState``), or None."""


class RecipeAlgorithm(ABC):
    """A recipe: control's algorithm for one scenario.

    Operations: ``handle(event, control)`` returns the recipe's decisions for ``event``, a tuple of
    ``RecipeDecision`` in the order control carries them out. It reads the scenario only through ``control``, and it
    acts only through its decisions: it calls no service and opens no store. Control gives the events of one scenario
    one at a time, in order, to the same object.

    Purpose: control mounts one on each scenario (RFC #1861).
    """

    @abstractmethod
    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        """The decisions for ``event``."""
