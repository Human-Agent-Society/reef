"""The recipe's side of the decision interface, and the reads that control answers for it."""

from __future__ import annotations

from abc import ABC, abstractmethod

from reef.core.job_data import Sample
from reef.core.records_types import AgentRecord
from reef.core.values import JsonValue
from reef.recipe.interface.decisions import RecipeDecision
from reef.recipe.interface.events import RecipeEvent
from reef.samples.staleness import ServedArtifacts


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
    def untrained_sample_ids(self, limit: int) -> tuple[str, ...]:
        """At most ``limit`` (a positive int) IDs of stored samples that no job trained and that are not stale, in the
        order control stored them."""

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
