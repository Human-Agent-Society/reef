"""A samples class whose stage forms one set of each inference record: the smallest stage, for tests of the stage and
pipeline machinery."""

from __future__ import annotations

from abc import ABC

from reef.core.records_types import AgentRecord, RequestType
from reef.samples import Samples, SampleStage, SingleRecordSet
from reef.samples.context import PipelineContext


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
