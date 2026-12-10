"""``make_samples`` items: the samples service makes the samples of record sets that a stage formed, from the
record IDs alone, equal to the samples that the stage made; a stage that sends its sets there takes them in later."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import replace

import pytest
from tests.support.conversations import conversation

from recipes.minimal.report import RunReport
from recipes.minimal.samples import PassedRuns
from reef.config.layout import class_reference
from reef.core import AgentRecord, RequestType
from reef.core.messages import MessageError
from reef.core.trajectory.atif import make_trajectory
from reef.samples import ReportSamples
from reef.samples.base import ReadyUnit, Samples
from reef.samples.service import (
    MAKE_SAMPLES_KIND,
    MAKE_SAMPLES_KIND_CONTRACT,
    RECORD_SELECTION_KIND,
    SAMPLES_QUEUE,
    MadeSamples,
    MadeSet,
    QueuedSampleRequests,
    SampleMaker,
    SamplesWorker,
    SampleWork,
    SetToMake,
    StoredSampleSources,
    selection_triggers,
)
from reef.samples.service.making import set_to_make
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


def work_of(units: Sequence[ReadyUnit], samples: type[Samples], config: dict, report_type: str | None) -> SampleWork:
    """The ``make_samples`` payload of the sets of ``units``: their IDs and record IDs only."""
    sets = tuple(set_to_make(record_set) for unit in units for record_set in unit.unit.record_sets())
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
        queue, None, worker_id="samples-1", maker=SampleMaker(StoredSampleSources(scenario_storage), {})
    )
    work = work_of(units, samples_class, config, report_type)
    queue.append(MAKE_SAMPLES_KIND_CONTRACT.new_work(SAMPLES_QUEUE, "make:1", "math", MAKE_SAMPLES_KIND, work))

    assert worker.run_once() is True

    (item,) = queue.items(SAMPLES_QUEUE, scenario="math", kind=MAKE_SAMPLES_KIND)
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
        lambda: SetToMake("i1", "record", ("i1",), "i2"),
        lambda: SetToMake("i1", "trajectory", ("i0", "i1"), "i0"),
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
        (SetToMake("r1", "report", ("i1", "r1")), SetToMake("i2", "trajectory", ("i1b", "i2"), "i3")),
    )
    assert SampleWork.from_json(work.to_json()) == work


def queued_stage(samples: Samples, scenario_storage, config: dict, report_type) -> tuple:
    """The stage of ``samples``, which sends its sets to a queue, and a samples worker that makes them."""
    queue = memory_coordination().work_queue
    requests = QueuedSampleRequests(
        queue,
        "math",
        component="weights",
        trainer="",
        samples=samples,
        samples_config=config,
        report_type=report_type,
    )
    stage = samples.make_stage(PipelineContext("math"))
    stage.use_requests(requests)
    worker = SamplesWorker(
        queue, None, worker_id="samples-1", maker=SampleMaker(StoredSampleSources(scenario_storage), {})
    )
    return stage, requests, worker, queue


@pytest.mark.unit
@pytest.mark.parametrize(
    ("samples_class", "config", "report_type"),
    [(ReportSamples, {}, None), (PassedRuns, {"min_score": 0.5}, RunReport), (TrajectorySamples, {}, None)],
)
def test_a_stage_that_sends_its_sets_takes_in_the_samples_that_the_service_made(
    storage, samples_class, config, report_type
):
    scenario_storage, session = storage
    records = [call("i1"), report("r1", "i1", 0.9), call("i2"), report("r2", "i2", 0.7)]
    for record in records:
        session.records.append(record)
    context = PipelineContext("math", report_type=report_type)
    expected = [
        (set_id, samples)
        for unit in stage_units(samples_class.from_config(config, context=context, environ={}), records)
        for set_id, samples in unit.samples
    ]
    stage, requests, worker, queue = queued_stage(
        samples_class.from_config(config, context=context, environ={}), scenario_storage, config, report_type
    )
    for record in records:
        stage.push(record)
    stage.advance(1e12)
    # A set that is formed again while it waits is not sent again.
    stage.push(records[1])
    requests.flush()

    assert stage.take_ready_units() == ()
    assert stage.background_jobs_running()
    (item,) = queue.items(SAMPLES_QUEUE, scenario="math")
    assert len(MAKE_SAMPLES_KIND_CONTRACT.payload_of(item).sets) == len(expected)
    assert worker.run_once() is True
    (selection,) = queue.items(SAMPLES_QUEUE, scenario="math", kind=RECORD_SELECTION_KIND)
    assert [trigger["name"] for trigger in selection_triggers(selection)] == ["made"]

    stage.advance(1e12)

    assert [(set_id, samples) for unit in stage.take_ready_units() for set_id, samples in unit.samples] == expected
    assert not stage.background_jobs_running()


@pytest.mark.unit
def test_the_sets_of_an_item_that_failed_for_good_end_without_samples(storage):
    scenario_storage, session = storage
    records = [call("i1"), report("r1", "i1", 0.9)]
    for record in records:
        session.records.append(record)
    samples = ReportSamples.from_config({}, context=PipelineContext("math"), environ={})
    # The service builds the class from a config that it refuses: the item fails for good.
    stage, requests, worker, queue = queued_stage(samples, scenario_storage, {"unknown": 1}, None)
    for record in records:
        stage.push(record)
    requests.flush()

    assert worker.run_once() is True
    (item,) = queue.items(SAMPLES_QUEUE, scenario="math", kind=MAKE_SAMPLES_KIND)
    assert item.state == "failed"
    (selection,) = queue.items(SAMPLES_QUEUE, scenario="math", kind=RECORD_SELECTION_KIND)
    assert [trigger["name"] for trigger in selection_triggers(selection)] == ["made"]

    stage.advance(1e12)

    assert stage.take_ready_units() == ()
    assert not stage.background_jobs_running()
    assert {"i1", "r1"} <= stage.releasable_record_ids()


class NextStateSamples(TrajectorySamples):
    """A run ends at the call that follows it, and its sample names that call, its next state. Each sample waits at
    ``made_together`` until another sample is made at the same time, as a model call of each would."""

    model_call_concurrency = 4
    #: Two samples meet here; one made alone waits until the timeout and fails its item.
    made_together = threading.Barrier(2)

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None:
        return 0.0 if next_call is not None else self.trajectory_idle_seconds

    def next_state(self, run: TrajectorySet, next_call: AgentRecord | None) -> AgentRecord | None:
        return next_call

    def trajectory_sample(self, record_set: TrajectorySet):
        if record_set.next_call is None:
            return None
        self.made_together.wait(timeout=10)
        return make_trajectory(record_set.calls).with_metadata(next_state=record_set.next_call.agent_record_id)


@pytest.mark.unit
def test_the_service_makes_the_sets_of_a_class_that_calls_a_model_at_once_with_their_next_calls(storage):
    scenario_storage, session = storage

    def turn(record_id: str, parent: str | None = None) -> AgentRecord:
        # The filler keeps the two conversations apart; a parent links a call to the call before it.
        record = conversation(record_id, 1, filler=f" {record_id[0]}")
        metadata = {} if parent is None else {"metadata": {"parent": parent}}
        return replace(record, payload={**record.payload, **metadata})

    records = [turn("a1"), turn("a2", "a1"), turn("b1"), turn("b2", "b1")]
    for record in records:
        session.records.append(record)
    NextStateSamples.made_together.reset()
    samples = NextStateSamples.from_config({}, context=PipelineContext("math"), environ={})
    stage, requests, worker, queue = queued_stage(samples, scenario_storage, {}, None)
    for record in records:
        stage.push(record)
    requests.flush()

    (item,) = queue.items(SAMPLES_QUEUE, scenario="math")
    sent = {made.set_id: made.next_record_id for made in MAKE_SAMPLES_KIND_CONTRACT.payload_of(item).sets}
    assert sent == {"a1": "a2", "b1": "b2"}
    # The two samples are made at the same time, or neither passes the barrier.
    assert worker.run_once() is True
    stage.advance(1e12)

    made = {set_id: samples for unit in stage.take_ready_units() for set_id, samples in unit.samples}
    assert {set_id: sample.metadata["next_state"] for set_id, (sample,) in made.items()} == {"a1": "a2", "b1": "b2"}
