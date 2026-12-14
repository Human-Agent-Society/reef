"""The records that a trainer gives its pipeline from its stores, read again by ID: ``TrainerRecords`` from the
stores, and ``ServiceRecordReader`` through the data service."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import batched
from urllib.parse import quote

from reef.core.records_types import AgentRecord
from reef.core.trajectory.index import RecordLink
from reef.samples.context import RecordReader
from reef.storage.scenario.data_service import DataServiceCredentials, read_json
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


#: The most record IDs that ``ServiceRecordReader`` names in one request: the data service's limit.
RECORDS_PER_READ = 100


class ServiceRecordReader(RecordReader):
    """The records that a trainer gives its pipeline from its stores, read again by ID through the data service.

    Values: as ``RecordReader``; ``url`` is the data service's base URL, ``credentials`` the source of each read's
    bearer token (``DataServiceCredentials``), and ``scenario`` the trainer's scenario. ``read_many`` asks ``GET /reef/scenarios/{scenario}/record-reads``
    for ``RECORDS_PER_READ`` IDs at a time, which answers as ``TrainerRecords.read_many`` does; a request that fails
    raises ``TaskStoreError``. It reads no link: the trainer reads the links of its records itself.
    Purpose: the trainers of a scenario give one to their stages (``PipelineContext.records``) when the deployment
    names the data service (``data.url``), so a stage's reads load the data service, not control.
    """

    def __init__(self, url: str, credentials: DataServiceCredentials, scenario: str) -> None:
        super().__init__()
        if not url or not scenario:
            raise ValueError("a record reader names the data service and the scenario")
        self.url = url.rstrip("/")
        self.credentials = credentials
        self.scenario = scenario

    def read_many(self, record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        found: dict[str, AgentRecord] = {}
        path = f"/reef/scenarios/{quote(self.scenario, safe='')}/record-reads"
        for batch in batched(dict.fromkeys(record_ids), RECORDS_PER_READ):
            token = self.credentials.credential(self.scenario)
            answer = read_json(self.url, token, path, [("record_id", record_id) for record_id in batch])
            found.update(
                (record.agent_record_id, record)
                for record in (AgentRecord.from_json(value) for value in answer["records"])
            )
        return found


__all__ = ["RECORDS_PER_READ", "ServiceRecordReader", "TrainerRecords"]
