"""The records that a trainer gives its pipeline from its stores, read again by ID: ``TrainerRecords``."""

from __future__ import annotations

from collections.abc import Sequence

from reef.core.records_types import AgentRecord
from reef.core.trajectory.index import RecordLink
from reef.samples.context import RecordReader
from reef.storage.scenario.record_items import used_records_named
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import SampleStore


class TrainerRecords(RecordReader):
    """The records that a trainer gives its pipeline from its stores, read again by ID.

    Values: as ``RecordReader``. ``records`` is the record store of the scenario ``samples.scenario``. ``samples`` is
    the scenario's sample store, whose data store holds the record items of other scenarios that the scenario uses.
    Purpose: ``Trainer.build`` makes it for a trainer that has a sample store and gives it to the pipeline
    (``PipelineContext.records``); the samples service makes one to read the records of a ``make_samples`` item. ``Trainer.push_retained`` marks each record that it gives (``giving``), and
    ``read_many`` gives records as the trainer read them.
    """

    def __init__(self, records: RecordStore, samples: SampleStore) -> None:
        super().__init__()
        self.records = records
        self.samples = samples

    def read_many(self, record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        """Each record of ``record_ids`` that the scenario holds now, by ID: a record of the scenario
        (``RecordStore.read_many``), else a record item of another scenario that the scenario uses
        (``used_records_named``)."""
        scenario = self.samples.scenario
        found = self.records.read_many(scenario, record_ids)
        others = [record_id for record_id in record_ids if record_id not in found]
        if not others:
            return found
        return {**found, **used_records_named(self.samples.data, self.samples.owner, scenario, others)}

    def links(self, records: Sequence[AgentRecord]) -> dict[str, RecordLink]:
        """The store's link of each record of ``records``, by record ID: a record of the scenario from its record
        store (``RecordStore.links``), else a record item of another scenario that the scenario uses from the data
        store, whose item ID is its record ID, as is its parent's (``DataStore.record_links``)."""
        record_ids = [record.agent_record_id for record in records]
        links = self.records.links(self.samples.scenario, record_ids)
        others = [record_id for record_id in record_ids if record_id not in links]
        if others:
            links.update(self.samples.data.record_links(self.samples.owner, others))
        return links


__all__ = ["TrainerRecords"]
