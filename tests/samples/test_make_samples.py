"""``make_samples`` items: the samples service makes the samples of record sets that a stage formed, from the
record IDs alone, equal to the samples that the stage made; a stage that sends its sets there takes them in later."""

from __future__ import annotations

import sys
import threading
from collections.abc import Sequence
from dataclasses import replace

import pytest
from tests.support.conversations import conversation
from tests.support.coordination import memory_coordination
from tests.support.interface_control import MemoryControl
from tests.support.scored_runs import PassingRuns, ScoreReport

from reef.control.recipe.channel import RecipeHostError
from reef.control.recipe.classic import ClassicRecipe
from reef.control.recipe.host import HostedSampleWorkers, SubprocessHost
from reef.control.recipe.interface.decisions import MakeSamples, RequestSamples, SkipRecords
from reef.control.recipe.interface.events import RecordArrived, SampleServiceStarted, SamplesMade, TimePassed
from reef.core.plugins import class_reference
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.trajectory.atif import make_trajectory
from reef.core.work.samples import (
    MAKE_SAMPLES_KIND,
    MAKE_SAMPLES_KIND_CONTRACT,
    RECORD_SELECTION_KIND,
    SAMPLES_QUEUE,
    MadeSamples,
    MadeSet,
    SampleWork,
    SetToMake,
    selection_triggers,
)
from reef.protocol.base import MessageError
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.base import ReadyUnit, Samples
from reef.samples.context import PipelineContext
from reef.samples.distill import DemonstrationSamples
from reef.samples.reports import ReportSamples
from reef.samples.service.making import QueuedSampleSets, SampleMaker, StoredSampleSources, set_to_make
from reef.samples.service.worker import SampleProducers, SamplesWorker
from reef.samples.sft import SFTSamples
from reef.samples.trajectories import TrajectorySamples, TrajectorySet
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.jobs.base import NoJobData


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
        (PassingRuns, {"min_score": 0.5}, class_reference(ScoreReport)),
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
    context = PipelineContext("math", report_type=ScoreReport if report_type else None)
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
@pytest.mark.parametrize(
    ("samples_class", "config", "report_type"),
    [
        (ReportSamples, {}, None),
        (PassingRuns, {"min_score": 0.5}, class_reference(ScoreReport)),
        (TrajectorySamples, {}, None),
    ],
)
def test_a_sample_worker_makes_the_samples_that_the_service_makes_in_its_own_process(
    storage, samples_class, config, report_type
):
    scenario_storage, session = storage
    records = [call("i1"), report("r1", "i1", 0.9), call("i2"), report("r2", "i2", 0.7), call("i3")]
    for record in records:
        session.records.append(record)
    context = PipelineContext("math", report_type=ScoreReport if report_type else None)
    units = stage_units(samples_class.from_config(config, context=context, environ={}), records[:4])
    work = work_of(units, samples_class, config, report_type)
    # A set whose record is gone is missing in both.
    work = replace(work, sets=(*work.sets, SetToMake("r9", "report", ("i9", "r9"))))
    workers = HostedSampleWorkers(SubprocessHost())
    try:
        made = SampleMaker(StoredSampleSources(scenario_storage), {}, workers).make("math", work)
    finally:
        workers.close()

    assert made == SampleMaker(StoredSampleSources(scenario_storage), {}).make("math", work)
    assert made.sets[-1] == MadeSet("r9", "missing")


@pytest.mark.unit
def test_the_service_with_sample_workers_never_imports_the_samples_class(storage):
    scenario_storage, session = storage
    for record in (call("i1"), report("r1", "i1", 0.9)):
        session.records.append(record)
    module = "tests.support.worker_samples"
    work = SampleWork(
        "weights", "", f"{module}:WorkerOnlySamples", {}, None, (SetToMake("r1", "report", ("i1", "r1")),)
    )
    workers = HostedSampleWorkers(SubprocessHost())
    try:
        (made,) = SampleMaker(StoredSampleSources(scenario_storage), {}, workers).make("math", work).sets
    finally:
        workers.close()

    assert made.status == "ready"
    assert module not in sys.modules


@pytest.mark.unit
def test_a_sample_worker_that_died_fails_its_item_and_the_retry_starts_another(storage):
    scenario_storage, session = storage
    for record in (call("i1"), report("r1", "i1", 0.9)):
        session.records.append(record)
    work = SampleWork(
        "weights", "", class_reference(ReportSamples), {}, None, (SetToMake("r1", "report", ("i1", "r1")),)
    )
    workers = HostedSampleWorkers(SubprocessHost())
    maker = SampleMaker(StoredSampleSources(scenario_storage), {}, workers)
    try:
        maker.make("math", work)
        ((first, _),) = workers.idle.values()
        first.channel.connection.process.kill()
        with pytest.raises(RecipeHostError):
            maker.make("math", work)
        assert workers.idle == {}
        assert maker.make("math", work).sets[0].status == "ready"
        ((second, _),) = workers.idle.values()
        assert second is not first
        # A worker that made nothing for idle_seconds is closed at the next item.
        workers.idle_seconds = 0
        workers.close_idle()
        assert workers.idle == {} and not second.channel.alive()
    finally:
        workers.close()


@pytest.mark.unit
def test_a_set_that_the_class_skips_and_a_set_whose_record_is_gone_make_no_sample(storage):
    scenario_storage, session = storage
    for record in (call("i1"), report("r1", "i1", 0.2)):
        session.records.append(record)
    work = SampleWork(
        "weights",
        "",
        class_reference(PassingRuns),
        {"min_score": 0.5},
        class_reference(ScoreReport),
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
        "tests.support.scored_runs:PassingRuns",
        {"min_score": 0.5},
        "tests.support.scored_runs:ScoreReport",
        (SetToMake("r1", "report", ("i1", "r1")), SetToMake("i2", "trajectory", ("i1b", "i2"), "i3")),
    )
    assert SampleWork.from_json(work.to_json()) == work


class QueuedRecipe:
    """The classic recipe of ``samples``, whose stage asks the samples service for the samples of its sets, run as
    control runs it: its ``RequestSamples`` go to a ``QueuedSampleSets``, a samples worker makes them, and the results
    come back to the recipe as ``SamplesMade``. ``decisions`` holds the recipe's other decisions, in order."""

    def __init__(self, samples: Samples, scenario_storage, config: dict, report_type) -> None:
        self.queue = memory_coordination().work_queue
        self.sample_sets = QueuedSampleSets(
            self.queue,
            "math",
            component="weights",
            trainer="",
            samples_class=class_reference(type(samples)),
            samples_config=config,
            report_type=report_type,
        )
        context = PipelineContext("math")
        self.recipe = ClassicRecipe(samples, NoJobData(context), context)
        self.control = MemoryControl(self.recipe)
        self.control.give(SampleServiceStarted())
        self.worker = SamplesWorker(
            self.queue, None, worker_id="samples-1", maker=SampleMaker(StoredSampleSources(scenario_storage), {})
        )
        self.decisions: list = []

    @property
    def stage(self):
        return self.recipe.stage

    def give(self, event) -> None:
        for decision in self.recipe.handle(event, self.control):
            if isinstance(decision, RequestSamples):
                self.sample_sets.keep(decision.sets)
            else:
                self.decisions.append(decision)

    def take_in(self) -> None:
        """Give the recipe the samples that the service made, as control's ``produce`` does."""
        made = self.sample_sets.take_results()
        if made:
            self.give(SamplesMade(tuple(sent for sent, _ in made), tuple(result for _, result in made)))

    def made(self) -> list[tuple[str, tuple]]:
        return [
            (sample_set.set_id, sample_set.samples)
            for decision in self.decisions
            if isinstance(decision, MakeSamples)
            for sample_set in decision.sets
        ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("samples_class", "config", "report_type"),
    [(ReportSamples, {}, None), (PassingRuns, {"min_score": 0.5}, ScoreReport), (TrajectorySamples, {}, None)],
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
    queued = QueuedRecipe(
        samples_class.from_config(config, context=context, environ={}), scenario_storage, config, report_type
    )
    for record in records:
        queued.give(RecordArrived(record))
    queued.give(TimePassed(1e12))
    # A set that is formed again while it waits is not sent again.
    queued.give(RecordArrived(records[1]))
    queued.sample_sets.flush()

    assert queued.made() == []
    assert queued.stage.background_jobs_running()
    (item,) = queued.queue.items(SAMPLES_QUEUE, scenario="math")
    assert len(MAKE_SAMPLES_KIND_CONTRACT.payload_of(item).sets) == len(expected)
    assert queued.worker.run_once() is True
    (selection,) = queued.queue.items(SAMPLES_QUEUE, scenario="math", kind=RECORD_SELECTION_KIND)
    assert [trigger["name"] for trigger in selection_triggers(selection)] == ["made"]

    queued.take_in()

    assert queued.made() == [(str(set_id), samples) for set_id, samples in expected]
    assert not queued.stage.background_jobs_running()


@pytest.mark.unit
@pytest.mark.parametrize("samples_class", [DemonstrationSamples, SFTSamples])
def test_a_report_that_cannot_train_leaves_the_other_sets_of_its_item(storage, samples_class, caplog):
    scenario_storage, session = storage
    records = []
    for name, metadata in (("bad", {}), ("good1", {"teacher_context": "4"}), ("good2", {"teacher_context": "5"})):
        scored = AgentRecord.create(
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"references": [f"i-{name}"], "metadata": metadata},
            agent_record_id=f"r-{name}",
            references=(f"i-{name}",),
        )
        records.extend((call(f"i-{name}"), scored))
    for record in records:
        session.records.append(record)
    context = PipelineContext("math", report_type=TeacherContextReport)
    queued = QueuedRecipe(
        samples_class.from_config({}, context=context, environ={}), scenario_storage, {}, TeacherContextReport
    )
    for record in records:
        queued.give(RecordArrived(record))
    queued.sample_sets.flush()

    assert queued.worker.run_once() is True

    (item,) = queued.queue.items(SAMPLES_QUEUE, scenario="math", kind=MAKE_SAMPLES_KIND)
    assert item.state != "failed"
    made = MAKE_SAMPLES_KIND_CONTRACT.result_of(item)
    assert [(made_set.set_id, made_set.status) for made_set in made.sets] == [
        ("r-bad", "skipped"),
        ("r-good1", "ready"),
        ("r-good2", "ready"),
    ]
    assert "report r-bad does not train" in caplog.text and "no demonstration" in caplog.text
    queued.take_in()
    assert [set_id for set_id, _ in queued.made()] == ["r-good1", "r-good2"]


@pytest.mark.unit
def test_the_sets_of_an_item_that_failed_for_good_end_without_samples(storage):
    scenario_storage, session = storage
    records = [call("i1"), report("r1", "i1", 0.9)]
    for record in records:
        session.records.append(record)
    samples = ReportSamples.from_config({}, context=PipelineContext("math"), environ={})
    # The service builds the class from a config that it refuses: the item fails for good.
    queued = QueuedRecipe(samples, scenario_storage, {"unknown": 1}, None)
    for record in records:
        queued.give(RecordArrived(record))
    queued.sample_sets.flush()

    assert queued.worker.run_once() is True
    (item,) = queued.queue.items(SAMPLES_QUEUE, scenario="math", kind=MAKE_SAMPLES_KIND)
    assert item.state == "failed"
    (selection,) = queued.queue.items(SAMPLES_QUEUE, scenario="math", kind=RECORD_SELECTION_KIND)
    assert [trigger["name"] for trigger in selection_triggers(selection)] == ["made"]

    queued.take_in()

    assert queued.made() == []
    assert not queued.stage.background_jobs_running()
    skipped = {
        record_id
        for decision in queued.decisions
        if isinstance(decision, SkipRecords)
        for record_id in decision.record_ids
    }
    assert {"i1", "r1"} <= skipped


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
    queued = QueuedRecipe(samples, scenario_storage, {}, None)
    for record in records:
        queued.give(RecordArrived(record))
    queued.sample_sets.flush()

    (item,) = queued.queue.items(SAMPLES_QUEUE, scenario="math")
    sent = {made.set_id: made.next_record_id for made in MAKE_SAMPLES_KIND_CONTRACT.payload_of(item).sets}
    assert sent == {"a1": "a2", "b1": "b2"}
    # The two samples are made at the same time, or neither passes the barrier.
    assert queued.worker.run_once() is True
    queued.take_in()

    made = dict(queued.made())
    assert {set_id: sample.metadata["next_state"] for set_id, (sample,) in made.items()} == {"a1": "a2", "b1": "b2"}
