"""Small samples classes for tests of the stage and pipeline machinery: a stage that forms one set of each inference
record, and judged turns on ``TrajectorySamples``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from reef.core.job_data import TrajectorySample
from reef.core.records_types import AgentRecord, RequestType
from reef.execution.jobs import SupportsReceipt
from reef.samples import Samples, SampleStage, SingleRecordSet, TrajectorySamples
from reef.samples.context import PipelineContext
from reef.samples.trajectories import TrajectorySet


class EachRecordSamples(Samples, ABC):
    """Make the samples of each inference record by itself (``EachRecordStage``). A subclass implements
    ``make_samples`` for a ``SingleRecordSet`` of one inference record."""

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return EachRecordStage(self)


class EachRecordStage(SampleStage):
    """Form each inference record as one set, in arrival order, and end every other record untouched."""

    def push(self, record: AgentRecord) -> None:
        if record.request_type is not RequestType.INFERENCE:
            self.terminal.add(record.agent_record_id)
            return
        self.form(SingleRecordSet(set_id=record.agent_record_id, record=record))


class JudgedTurns(TrajectorySamples, ABC):
    """A judged-turn double on ``TrajectorySamples``: each record is a run of one call that ends when a later record
    completes it (``completes``), and the worker judges it then; a record that ``tracks`` rejects ends at once,
    untrained. The sample of a judged run is ``make_sample`` of its record and judgment.

    Values: ``worker`` judges the jobs (``job``), as a ``BackgroundJobWorker`` does.
    """

    def __init__(self, worker: Any) -> None:
        self.worker = worker
        self.trajectory_idle_seconds = 0.0

    def tracks(self, record: AgentRecord) -> bool:
        """Whether ``record`` waits for a later record to complete it."""
        return True

    def completes(self, record: AgentRecord) -> str | None:
        """The receipt of the earlier record that ``record`` completes, or None."""
        return None

    def job(self, receipt: str) -> SupportsReceipt:
        """The worker's job for the record ``receipt``."""
        return SupportsReceipt(receipt)

    @abstractmethod
    def make_sample(self, record: AgentRecord, judgment: SupportsReceipt) -> TrajectorySample | None:
        """The sample of a judged record, or None."""

    def follows(self, record: AgentRecord) -> str | None:
        return self.completes(record)

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None:
        return 0.0 if next_call is not None or not self.tracks(last_call) else None

    def judge_job(self, run: TrajectorySet, next_call: AgentRecord | None) -> SupportsReceipt | None:
        if next_call is None or not self.tracks(run.calls[-1]):
            return None
        return self.job(run.set_id)

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        judgment = record_set.judgment
        return None if judgment is None else self.make_sample(record_set.calls[-1], judgment)
