"""Samples classes that a recipe process imports in the tests of ``reef.control.recipe.host``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.core.records_types import AgentRecord
from reef.core.trajectory.index import RecordLink
from reef.samples import Samples
from reef.samples.base import NoSamples, NoStage, SampleStage
from reef.samples.context import PipelineContext


class PrintingSamples(NoSamples):
    """``NoSamples`` that prints to stdout when it is built, as careless recipe code can."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        print("a line on stdout that is no frame")
        return super().from_config(config, context=context, environ=environ)


class ReadBackStage(NoStage):
    """A stage that keeps only the ID of each record that the trainer's reader gives, and the body of each other
    record, as ``GeneratedTaskSamples`` does. Its status reads the kept IDs again through the reader."""

    def __init__(self, samples: Samples, context: PipelineContext) -> None:
        super().__init__(samples)
        self.records = context.records
        self.kept_ids: list[str] = []
        self.bodies: list[AgentRecord] = []

    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        if self.records is not None and self.records.gives(record):
            self.kept_ids.append(record.agent_record_id)
        else:
            self.bodies.append(record)

    def status(self) -> Mapping[str, Any]:
        read = {} if self.records is None else self.records.read_many(self.kept_ids)
        return {
            "kept_ids": list(self.kept_ids),
            "bodies": [record.agent_record_id for record in self.bodies],
            "read_back": {record_id: record.payload for record_id, record in read.items()},
        }


class ReadBackSamples(NoSamples):
    """``NoSamples`` whose stage is a ``ReadBackStage``."""

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return ReadBackStage(self, context)


class EnvironSamples(NoSamples):
    """``NoSamples`` whose stage status names the variables of the environment that the class was built with."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        built = super().from_config(config, context=context, environ=environ)
        built.environ_names = sorted(environ)
        return built

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return EnvironStage(self)


class EnvironStage(NoStage):
    """The stage of ``EnvironSamples``."""

    def status(self) -> Mapping[str, Any]:
        return {"environ_names": self.samples.environ_names}
