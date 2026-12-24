"""The recipe's side of the decision interface, and the reads that control answers for it."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from reef.control.recipe.interface.decisions import RecipeAnswer
from reef.control.recipe.interface.events import ScenarioEvent
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import SAMPLE_KINDS, Sample, SampleKind, TrajectorySample
from reef.samples.generated_tasks.settings import GenerationSettings

#: Where an untrained sample came from: the recipe made it, a client uploaded the trajectory, or the scenario
#: imported the task.
SampleOrigin = Literal["recipe", "upload", "imported"]


@dataclass(frozen=True)
class SampleSummary:
    """One stored sample that the recipe's trainer has not trained, without its content.

    Values: ``sample_id`` is the non-empty ID. ``kind`` is ``trajectory`` or ``task``. ``group`` is the non-empty
    group that trains together, or None. ``origin`` is a ``SampleOrigin``. ``split`` is ``train`` or ``eval``; only
    an imported task can be ``eval``. ``digest`` is the non-empty digest of the stored content
    (``ListedSample.digest``), which changes when the store replaces the content under the same ID; or None when the
    control does not give it, and then a recipe cannot tell whether the content changed. Purpose:
    ``ControlQueries.untrained_samples`` gives it, so that a recipe can choose the samples of a job without reading
    their content, and can keep what it read of a content until the digest changes.
    """

    sample_id: str
    kind: SampleKind
    group: str | None
    origin: SampleOrigin
    split: Literal["train", "eval"] = "train"
    digest: str | None = None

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
        if self.digest is not None and (not isinstance(self.digest, str) or not self.digest):
            raise ValueError("digest is a non-empty string or None")

    def to_json(self) -> dict[str, Any]:
        """This summary as a JSON object, which ``from_json`` reads back."""
        return {
            "sample_id": self.sample_id,
            "kind": self.kind,
            "group": self.group,
            "origin": self.origin,
            "split": self.split,
            "digest": self.digest,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> SampleSummary:
        """The summary that ``to_json`` wrote. ``KeyError`` or ``ValueError`` for a malformed value."""
        return cls(value["sample_id"], value["kind"], value["group"], value["origin"], value["split"], value["digest"])


TRAINING_MODES = ("auto", "manual")


@dataclass(frozen=True)
class RecipeFacts:
    """What control reads of a recipe once, when it mounts the recipe: the facts that do not change while the recipe
    runs.

    Values: ``training_modes`` is a non-empty subset of ``auto`` and ``manual``. ``request_types`` is a non-empty set
    of the request types whose records the recipe reads. ``accepts_trajectories`` and ``accepts_imported_tasks`` say
    whether a job trains uploaded trajectories and imported tasks. ``reads_requests`` says whether a manual job
    reads the training request. ``buffer_size``, ``job_samples`` and ``max_job_samples`` are positive integers or
    None: the samples that the recipe keeps ready, the fewest and the most samples of one job.
    ``builds_job_data_in_batches`` says whether the recipe builds a job's data in several answers.
    ``model_call_concurrency`` is the non-negative number of sample sets whose samples the samples service makes at
    once. ``samples_class`` is the non-empty ``package.module:ClassName`` of the samples class, which the samples
    service builds to make samples, and which names the staleness rule when the stages name none; ``jobs_class`` is
    that of the jobs class.
    ``generation`` is the settings of the recipe's generation runner (``GenerationSettings``), or None for a recipe
    that generates no tasks (``GenerateTasks``). ``task_jobs_only`` says whether every job of the recipe is a task job
    (``Jobs.task_jobs_only``); control reads it of a jobs class that it does not import, one of a recipe source.
    ``commands`` is the set of the non-empty names of the commands that a client can give the recipe.
    Purpose: ``RecipeAlgorithm.facts`` holds it, so that control reads no object of the recipe (RFC #1861
    step 2).
    """

    training_modes: frozenset[str]
    request_types: frozenset[RequestType]
    accepts_trajectories: bool
    accepts_imported_tasks: bool
    reads_requests: bool
    buffer_size: int | None
    job_samples: int | None
    max_job_samples: int | None
    builds_job_data_in_batches: bool
    model_call_concurrency: int
    samples_class: str
    generation: GenerationSettings | None
    jobs_class: str
    task_jobs_only: bool
    commands: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.training_modes or not self.training_modes <= set(TRAINING_MODES):
            raise ValueError(f"training_modes is a non-empty subset of {TRAINING_MODES}")
        if not self.request_types or not all(isinstance(kind, RequestType) for kind in self.request_types):
            raise ValueError("request_types is a non-empty set of RequestType")
        for name in (
            "accepts_trajectories",
            "accepts_imported_tasks",
            "reads_requests",
            "builds_job_data_in_batches",
            "task_jobs_only",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} is a bool")
        for name in ("buffer_size", "job_samples", "max_job_samples"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} is a positive integer or None")
        concurrency = self.model_call_concurrency
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 0:
            raise ValueError("model_call_concurrency is a non-negative integer")
        for name in ("samples_class", "jobs_class"):
            if not isinstance(getattr(self, name), str) or ":" not in getattr(self, name):
                raise ValueError(f"{name} is a package.module:ClassName")
        if self.generation is not None and not isinstance(self.generation, GenerationSettings):
            raise ValueError("generation is GenerationSettings or None")
        if not all(isinstance(command, str) and command for command in self.commands):
            raise ValueError("commands is a set of non-empty strings")

    def to_json(self) -> dict[str, Any]:
        """These facts as a JSON object, which ``from_json`` reads back. The sets are sorted lists."""
        return {
            "training_modes": sorted(self.training_modes),
            "request_types": sorted(kind.value for kind in self.request_types),
            "accepts_trajectories": self.accepts_trajectories,
            "accepts_imported_tasks": self.accepts_imported_tasks,
            "reads_requests": self.reads_requests,
            "buffer_size": self.buffer_size,
            "job_samples": self.job_samples,
            "max_job_samples": self.max_job_samples,
            "builds_job_data_in_batches": self.builds_job_data_in_batches,
            "model_call_concurrency": self.model_call_concurrency,
            "samples_class": self.samples_class,
            "generation": None if self.generation is None else self.generation.to_json(),
            "jobs_class": self.jobs_class,
            "task_jobs_only": self.task_jobs_only,
            "commands": sorted(self.commands),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> RecipeFacts:
        """The facts that ``to_json`` wrote. ``KeyError`` or ``ValueError`` for a malformed value."""
        return cls(
            training_modes=frozenset(value["training_modes"]),
            request_types=frozenset(RequestType(kind) for kind in value["request_types"]),
            accepts_trajectories=value["accepts_trajectories"],
            accepts_imported_tasks=value["accepts_imported_tasks"],
            reads_requests=value["reads_requests"],
            buffer_size=value["buffer_size"],
            job_samples=value["job_samples"],
            max_job_samples=value["max_job_samples"],
            builds_job_data_in_batches=value["builds_job_data_in_batches"],
            model_call_concurrency=value["model_call_concurrency"],
            samples_class=value["samples_class"],
            generation=None if value["generation"] is None else GenerationSettings.from_json(value["generation"]),
            jobs_class=value["jobs_class"],
            task_jobs_only=value["task_jobs_only"],
            commands=frozenset(value["commands"]),
        )


@dataclass(frozen=True)
class RecipeProgress:
    """The recipe's progress after it handled an event: what control needs to know when to give it the next one.

    Values: ``due_in_seconds`` is None, or the non-negative, finite number of seconds after which the recipe can make
    progress without a new record, so control gives it ``TimePassed`` then. ``background_work`` says whether work of
    the recipe runs that can make it ready without a new record, such as a judgment; control then polls it at a fixed
    interval. ``metrics`` maps names to numbers: the recipe's queue state. Purpose: ``RecipeAlgorithm.progress``
    gives it, so that control calls no method of the recipe's stage (RFC #1861 step 2). It is cheap to make, and
    a recipe in another process sends it with each answer.
    """

    due_in_seconds: float | None
    background_work: bool
    metrics: Mapping[str, float | int]

    def __post_init__(self) -> None:
        due = self.due_in_seconds
        if due is not None and (
            isinstance(due, bool) or not isinstance(due, (int, float)) or not math.isfinite(due) or due < 0
        ):
            raise ValueError("due_in_seconds is a non-negative finite number or None")
        if not isinstance(self.background_work, bool):
            raise ValueError("background_work is a bool")
        if not all(
            isinstance(name, str) and not isinstance(value, bool) and isinstance(value, (int, float))
            for name, value in self.metrics.items()
        ):
            raise ValueError("metrics maps names to numbers")
        object.__setattr__(self, "metrics", dict(self.metrics))

    def to_json(self) -> dict[str, Any]:
        """This progress as a JSON object, which ``from_json`` reads back."""
        return {
            "due_in_seconds": self.due_in_seconds,
            "background_work": self.background_work,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> RecipeProgress:
        """The progress that ``to_json`` wrote. ``KeyError`` or ``ValueError`` for a malformed value."""
        return cls(value["due_in_seconds"], value["background_work"], value["metrics"])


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
    def state(self, key: str) -> JsonValue:
        """The value that the recipe stored under ``key`` (``PutState``), or None."""


class RecipeAlgorithm(ABC):
    """A recipe: control's algorithm for one scenario.

    Data: ``facts`` is the recipe's ``RecipeFacts``. A subclass sets it when a value is made. It does not change
    while the recipe runs, and control reads it once, when it mounts the recipe.

    Operations: ``progress()`` gives the recipe's ``RecipeProgress``, and ``status()`` its status for a client.
    ``automatic_job_samples(control)`` and ``trains_upload(sample_id, sample)`` answer the polls of control without a
    change of state. ``handle(event, control)`` returns the recipe's decisions for ``event``, a tuple of
    ``RecipeAnswer`` in the order control carries them out. It reads the scenario only through ``control``, and it
    acts only through its decisions: it calls no service and opens no store. Control gives the events of one scenario
    one at a time, in order, to the same object.

    Purpose: control mounts one on each scenario (RFC #1861).
    """

    facts: RecipeFacts

    @abstractmethod
    def handle(self, event: ScenarioEvent, control: ControlQueries) -> tuple[RecipeAnswer, ...]:
        """The decisions for ``event``."""

    @abstractmethod
    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        """The IDs of the stored samples that the next automatic job would take, in store order, whatever their
        number: the samples that ``JobSlotFree`` would plan a job of now. It plans no job and changes no state, so
        control asks it on each poll."""

    @abstractmethod
    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        """Whether the recipe can train ``sample``, the uploaded trajectory of the stored sample ``sample_id``, now. It
        changes no state."""

    @abstractmethod
    def progress(self) -> RecipeProgress:
        """The recipe's progress now. Control reads it after each ``handle``; it must be cheap."""

    @abstractmethod
    def close(self) -> None:
        """Stop the recipe's own work. After it returns, no background work of the recipe delivers a result. Safe to
        call more than once."""

    @abstractmethod
    def status(self) -> Mapping[str, JsonValue]:
        """The recipe's status for a client: a JSON object, such as the state of its generated tasks. It may read
        the scenario's stores through their reads, so control asks for it only when a client asks."""
