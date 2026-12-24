"""Small samples classes for tests of the stage and pipeline machinery: a stage that forms one set of each inference
record, and judged turns on ``TrajectorySamples``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from reef.core.trajectory.index import RecordLink
from reef.execution.jobs import SupportsReceipt
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from reef.samples.base import Samples, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.sets import SingleRecordSet
from reef.samples.trajectories import TrajectorySamples, TrajectorySet


class EachRecordSamples(Samples, ABC):
    """Make the samples of each inference record by itself (``EachRecordStage``). A subclass implements
    ``make_samples`` for a ``SingleRecordSet`` of one inference record."""

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return EachRecordStage(self)


class EachRecordStage(SampleStage):
    """Form each inference record as one set, in arrival order, and end every other record untouched."""

    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        if record.request_type is not RequestType.INFERENCE:
            self.terminal.add(record.agent_record_id)
            return
        self.form(SingleRecordSet(set_id=record.agent_record_id, record=record))


class Judge:
    """The judge of a ``JudgedTurns`` double: the judgment of each run, by its set ID, given before the run ends.

    Values: ``answers`` holds the judgments; a run without one is declined. ``asked`` lists the runs that the class
    judged, in order.
    """

    def __init__(self, answers: Mapping[str, SupportsReceipt] | None = None) -> None:
        self.answers = dict(answers or {})
        self.asked: list[str] = []

    def answer(self, judgment: SupportsReceipt) -> None:
        """Give the judgment of the run ``judgment.receipt``."""
        self.answers[judgment.receipt] = judgment

    def judgment(self, set_id: str) -> SupportsReceipt | None:
        """The judgment of the run ``set_id``, or None for a declined run."""
        self.asked.append(set_id)
        return self.answers.get(set_id)


class JudgedTurns(TrajectorySamples, ABC):
    """A judged-turn double on ``TrajectorySamples``: each record is a run of one call that ends when a later record
    completes it (``completes``). The run's set carries that record as its next state, and ``make_samples`` asks the
    judge then. A record that ``tracks`` rejects ends at once, untrained. The sample of a judged run is
    ``make_sample`` of its record and judgment.

    Values: ``judge`` judges the runs, or is None: then no run is judged, and none trains.
    """

    def __init__(self, judge: Judge | None) -> None:
        self.judge = judge
        self.trajectory_idle_seconds = 0.0

    def tracks(self, record: AgentRecord) -> bool:
        """Whether ``record`` waits for a later record to complete it."""
        return True

    def completes(self, record: AgentRecord) -> str | None:
        """The receipt of the earlier record that ``record`` completes, or None."""
        return None

    @abstractmethod
    def make_sample(self, record: AgentRecord, judgment: SupportsReceipt) -> TrajectorySample | None:
        """The sample of a judged record, or None."""

    def follows(self, record: AgentRecord) -> str | None:
        return self.completes(record)

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None:
        return 0.0 if next_call is not None or not self.tracks(last_call) else None

    def next_state(self, run: TrajectorySet, next_call: AgentRecord | None) -> AgentRecord | None:
        return next_call if self.tracks(run.calls[-1]) else None

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        if record_set.next_call is None or self.judge is None:
            return None
        judgment = self.judge.judgment(str(record_set.set_id))
        return None if judgment is None else self.make_sample(record_set.calls[-1], judgment)
