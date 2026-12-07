"""The context that the training pipeline and its two stages read for one scenario.

The trainer builds it. It sits below the stage packages so that each of them
can read it. A stage's own config is not here: each stage parses its config
into its settings dataclass in ``from_config``.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from reef.core.job_data import SAMPLE_KINDS, SampleKind
from reef.core.records_types import AgentRecord
from reef.core.reports import Report
from reef.core.trajectory.index import RecordLink
from reef.observability import ExperimentLogger, NullExperimentLogger
from reef.storage.data.tasks import TaskStorage
from reef.storage.scenario.samples import TrainerSamples


class RecordReader(ABC):
    """Reads again, by ID, the records that one trainer gives its pipeline from its stores.

    Values: ``given`` is the record that the trainer gives its pipeline from its stores now (``giving``), or None.
    For each record ``r`` that the trainer gave so, ``read_many`` maps ``r.agent_record_id`` to a record equal to
    ``r`` while the scenario holds ``r``, and leaves the ID out after retention deleted ``r`` or the scenario stopped
    using it. A record that the pipeline gets in another way, such as a record that a test pushes, is never ``given``.
    Purpose: ``Trainer.build`` gives one to the pipeline (``PipelineContext.records``). A stage can keep only the ID
    of a record that the reader ``gives``, and read its body again when it needs it.
    """

    def __init__(self) -> None:
        self.given: AgentRecord | None = None
        #: The link that the store made for ``given`` when it wrote it, or None.
        self.given_link: RecordLink | None = None

    @contextmanager
    def giving(self, record: AgentRecord, link: RecordLink | None = None) -> Iterator[None]:
        """Mark ``record``, which the trainer read from its stores, as ``given`` until the block ends, with the link
        that its store made for it (``DataStore.record_links``), when it has one."""
        self.given, self.given_link = record, link
        try:
            yield
        finally:
            self.given, self.given_link = None, None

    def link_of(self, record: AgentRecord) -> RecordLink | None:
        """The store's link of ``record`` when the trainer gives it now with one, else None: a stage then links the
        record by its content (``TrajectoryIndex.add``)."""
        return self.given_link if self.gives(record) else None

    def links(self, records: Sequence[AgentRecord]) -> dict[str, RecordLink]:
        """The store's link of each record of ``records`` that its store linked, by record ID, read together. The
        default reads none."""
        return {}

    def gives(self, record: AgentRecord) -> bool:
        """Whether ``record`` is the record that the trainer gives from its stores now, so ``read_many`` reads it
        again."""
        return record is self.given

    @abstractmethod
    def read_many(self, record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        """The records of ``record_ids`` as the trainer read them, by ID, read together. An ID whose record the
        scenario no longer holds is left out."""


@dataclass(frozen=True)
class PipelineContext:
    """What the training pipeline and its stages read for one scenario: its report contract, logger, and mode.

    Values: ``training_mode`` is ``auto`` or ``manual``. ``job_parameters``
    maps a subset of the sample kinds to mappings that encode as JSON; the
    value keeps its own copies. The constructor refuses other values.
    Purpose: ``Trainer.build`` makes it. The pipeline and each stage's
    ``from_config`` read it.
    """

    scenario: str
    report_type: type[Report] | None = None
    #: The scenario's experiment logger. A stage logs finite numeric metrics under its method's namespace
    #: (``ExperimentLogger.log``); the logger does nothing when tracking is off.
    experiment_logger: ExperimentLogger = field(default_factory=NullExperimentLogger)
    training_mode: str = "auto"
    #: The contract the scenario's ingress admits, when it is wider than ``report_type``: a report it
    #: accepts and ``report_type`` refuses is another component's, and this pipeline releases it.
    admitted_report_type: type[Report] | None = None
    #: Opens the generated task stores of the scenario. ``None`` if the trainer has no scenario session.
    task_storage: TaskStorage | None = None
    #: The training samples of the scenario as this trainer reads them, such as its uploads, its imported tasks and
    #: the samples that its samples class makes. ``None`` if the trainer has no scenario session: the pipeline then
    #: keeps its samples in memory.
    samples: TrainerSamples | None = None
    #: The parameters of each training job, by the kind of the job's samples (``trajectory`` or ``task``), each a
    #: mapping that encodes as JSON, which Reef does not read; the recipe gives them. Empty for a trainer without a job
    #: loop. ``Jobs.job_parameters`` reads them.
    job_parameters: Mapping[SampleKind, Mapping[str, Any]] = field(default_factory=dict)
    #: Reads again the records that the trainer gives the pipeline from its stores (``RecordReader``). ``None`` if the
    #: trainer has no sample store: a stage then keeps each body that it needs.
    records: RecordReader | None = None

    def __post_init__(self) -> None:
        if self.training_mode not in ("auto", "manual"):
            raise ValueError("training_mode must be 'auto' or 'manual'")
        if not isinstance(self.job_parameters, Mapping) or set(self.job_parameters) - set(SAMPLE_KINDS):
            raise ValueError(f"job_parameters maps sample kinds {list(SAMPLE_KINDS)} to parameters")
        for parameters in self.job_parameters.values():
            if not isinstance(parameters, Mapping):
                raise TypeError("the job parameters of a sample kind must be a mapping")
            json.dumps(dict(parameters), allow_nan=False)
        object.__setattr__(
            self, "job_parameters", {kind: dict(parameters) for kind, parameters in self.job_parameters.items()}
        )
