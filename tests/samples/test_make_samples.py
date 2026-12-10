"""``make_samples`` items: the samples service makes the samples of record sets that a stage formed, from the
record IDs alone, equal to the samples that the stage made."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from tests.support.conversations import conversation

from recipes.minimal.report import RunReport
from recipes.minimal.samples import PassedRuns
from reef.config.layout import class_reference
from reef.core import AgentRecord, RequestType
from reef.core.messages import MessageError
from reef.samples import ReportCandidate, ReportSamples, SingleRecordSet
from reef.samples.base import ReadyUnit, Samples
from reef.samples.service import (
    MAKE_SAMPLES_KIND,
    MAKE_SAMPLES_KIND_CONTRACT,
    SAMPLES_QUEUE,
    MadeSamples,
    MadeSet,
    SampleMaker,
    SamplesWorker,
    SampleWork,
    SetToMake,
    StoredSampleSources,
)
from reef.samples.service.worker import SampleProducers
from reef.samples.trajectories import TrajectorySamples, TrajectorySet
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train import PipelineContext


def call(record_id: str) -> AgentRecord:
    """One served call of one turn, as the inference service records it."""
    record = conversation(record_id, 1)
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        payload=record.payload,
        agent_record_id=record_id,
        created_at=record.created_at,
    )


def report(record_id: str, reference: str, score: float) -> AgentRecord:
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"score": score, "references": [reference]},
        agent_record_id=record_id,
        references=(reference,),
    )


def stage_units(samples: Samples, records: Sequence[AgentRecord]) -> tuple[ReadyUnit, ...]:
    """The units that ``samples``'s stage makes ready from ``records``, with every run ended."""
    stage = samples.make_stage(PipelineContext("math"))
    for record in records:
        stage.push(record)
    stage.advance(1e12)
    return stage.take_ready_units()


def set_kind(record_set: object) -> str:
    if isinstance(record_set, ReportCandidate):
        return "report"
    if isinstance(record_set, TrajectorySet):
        return "trajectory"
    if isinstance(record_set, SingleRecordSet):
        return "record"
    raise TypeError(type(record_set).__name__)


def work_of(units: Sequence[ReadyUnit], samples: type[Samples], config: dict, report_type: str | None) -> SampleWork:
    """The ``make_samples`` payload of the sets of ``units``: their IDs and record IDs only."""
    sets = tuple(
        SetToMake(str(record_set.set_id), set_kind(record_set), record_set.record_ids())
        for unit in units
        for record_set in unit.unit.record_sets()
    )
    return SampleWork("weights", "", class_reference(samples), config, report_type, sets)


class NoSelections(SampleProducers):
    def produce(self, scenario, component, selection):
        raise AssertionError("no record selection is queued")


@pytest.fixture
def storage():
    """In-memory scenario storage that holds the records of the scenario ``math`` while the test runs."""
    storage = SQLiteScenarioStorage()
    session = storage.open("math")
    yield storage, session
    session.close()
    storage.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("samples_class", "config", "report_type"),
    [
        (ReportSamples, {}, None),
        (PassedRuns, {"min_score": 0.5}, class_reference(RunReport)),
        (TrajectorySamples, {}, None),
    ],
)
def test_the_service_makes_the_samples_that_the_stage_made_from_the_record_ids(
    storage, samples_class, config, report_type
):
    scenario_storage, session = storage
    records = [call("i1"), report("r1", "i1", 0.9), call("i2"), report("r2", "i2", 0.7)]
    for record in records:
        session.records.append(record)
    context = PipelineContext("math", report_type=RunReport if report_type else None)
    units = stage_units(samples_class.from_config(config, context=context, environ={}), records)
    assert units, "the stage made sets ready"
    queue = memory_coordination().work_queue
    worker = SamplesWorker(
        queue, NoSelections(), worker_id="samples-1", maker=SampleMaker(StoredSampleSources(scenario_storage), {})
    )
    work = work_of(units, samples_class, config, report_type)
    queue.append(MAKE_SAMPLES_KIND_CONTRACT.new_work(SAMPLES_QUEUE, "make:1", "math", MAKE_SAMPLES_KIND, work))

    assert worker.run_once() is True

    (item,) = queue.items(SAMPLES_QUEUE, scenario="math")
    made = MAKE_SAMPLES_KIND_CONTRACT.result_of(item)
    expected = [(str(set_id), samples) for unit in units for set_id, samples in unit.samples]
    assert [(made_set.set_id, made_set.samples) for made_set in made.sets] == expected
    assert {made_set.status for made_set in made.sets} == {"ready"}


@pytest.mark.unit
def test_a_set_that_the_class_skips_and_a_set_whose_record_is_gone_make_no_sample(storage):
    scenario_storage, session = storage
    for record in (call("i1"), report("r1", "i1", 0.2)):
        session.records.append(record)
    work = SampleWork(
        "weights",
        "",
        class_reference(PassedRuns),
        {"min_score": 0.5},
        class_reference(RunReport),
        (SetToMake("r1", "report", ("i1", "r1")), SetToMake("r9", "report", ("i9", "r9"))),
    )

    made = SampleMaker(StoredSampleSources(scenario_storage), {}).make("math", work)

    assert made == MadeSamples((MadeSet("r1", "skipped"), MadeSet("r9", "missing")))


@pytest.mark.unit
def test_a_worker_without_a_maker_takes_no_make_samples_item():
    queue = memory_coordination().work_queue
    work = SampleWork("weights", "", class_reference(ReportSamples), {}, None, (SetToMake("i1", "record", ("i1",)),))
    queue.append(MAKE_SAMPLES_KIND_CONTRACT.new_work(SAMPLES_QUEUE, "make:1", "math", MAKE_SAMPLES_KIND, work))

    assert SamplesWorker(queue, NoSelections(), worker_id="samples-1").run_once() is False
    assert [item.state for item in queue.items(SAMPLES_QUEUE, scenario="math")] == ["queued"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "build",
    [
        lambda: SetToMake("i1", "record", ("i0", "i1")),
        lambda: SetToMake("r1", "report", ("r1", "i1")),
        lambda: SetToMake("i1", "trajectory", ("i1", "i1")),
        lambda: SetToMake("i1", "batch", ("i1",)),
        lambda: SampleWork("weights", "harness", "m:C", {}, None, (SetToMake("i1", "record", ("i1",)),)),
        lambda: SampleWork("weights", "", "m:C", {}, None, ()),
        lambda: SampleWork("weights", "", "m:C", {}, None, (SetToMake("i1", "record", ("i1",)),) * 2),
        lambda: MadeSet("r1", "ready"),
        lambda: MadeSet("r1", "done"),
    ],
)
def test_the_messages_refuse_values_outside_their_definition(build):
    with pytest.raises(MessageError):
        build()


@pytest.mark.unit
def test_sample_work_reads_back_what_it_wrote():
    work = SampleWork(
        "weights",
        "weights",
        "recipes.minimal.samples:PassedRuns",
        {"min_score": 0.5},
        "recipes.minimal.report:RunReport",
        (SetToMake("r1", "report", ("i1", "r1")), SetToMake("i2", "trajectory", ("i1b", "i2"))),
    )
    assert SampleWork.from_json(work.to_json()) == work
