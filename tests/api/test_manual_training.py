"""Training requests: each runs with the samples that it names, alone in manual and before the waiting samples in auto."""

from __future__ import annotations

import logging
from contextlib import closing
from dataclasses import replace
from functools import partial

import pytest
from tests.api.test_training_requests import SubmitRaisesForRequestOne, commit_running_job, request, train_body
from tests.support.component_trainers import advance_job
from tests.support.coordination import memory_coordination
from tests.support.harness_stages import InferenceSamples, records_pipeline, reports_pipeline
from tests.support.polling import became_true
from tests.support.records import memory_records
from tests.support.request_training import give_requests
from tests.support.runtime_stubs import STUB_ROOT, RecordingComponent
from tests.support.samples_service import make_samples as produce_samples
from tests.support.threshold_pipeline import threshold_pipeline

from reef.control.trainers.job_loop import JobLoop
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import Trainer
from reef.control.training_requests import ScenarioTrainingRequests
from reef.core.trajectory.atif import source_record_id
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext

from reef.storage.scenario.samples import CONSUMED_SAMPLE_PREFIX
from reef.train.jobs.base import Jobs


def inference(receipt, scenario="s"):
    return AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"messages": [{"role": "user", "content": receipt}]},
        agent_record_id=receipt,
    )


#: The training request queue of the running test (the ``requests`` fixture); ``make_samples`` gives it to a trainer,
#: as a scenario does before each step.
TEST_REQUESTS: list[ScenarioTrainingRequests] = []


def make_samples(trainer):
    """Give ``trainer`` the test's queued requests, then make the samples of its new records."""
    for training_requests in TEST_REQUESTS:
        give_requests(training_requests, trainer)
    return produce_samples(trainer)


def select_set(dispatcher, name, ids):
    """Put the fixture's trajectories in a set before submitting the public command."""
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    store = dispatcher.storage.sample_store("s", scenario.store)
    store.data.update(store.owner, list(ids), {"trajectory_sets": [name]})
    return {"sets": [{"name": name}]}


def file_request(dispatcher, receipt, samples=()):
    """Queue the request ``receipt`` of scenario "s", which names ``samples``, through the dispatcher; return
    its ID."""
    selection = select_set(dispatcher, receipt, samples) if samples else {}
    return dispatcher.records.accept_request("s", {**train_body(receipt), **selection}, request_id=receipt).id


def report(receipt):
    return AgentRecord.create(
        scenario="s",
        request_type=RequestType.REPORT,
        payload={"score": 0, "references": [receipt]},
        agent_record_id=f"report-{receipt}",
    )


def failure(records, receipt):
    """One failing exchange: the inference and its score 0 report."""
    records.append(inference(receipt))
    records.append(report(receipt))


def accept_failures(dispatcher, *receipts, artifact_id=None):
    """Accept a failing exchange with token data for each of ``receipts``: one sample of a weight job."""
    for receipt in receipts:
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={"response": {"training": {}}},
                agent_record_id=receipt,
                artifact_id=artifact_id,
            )
        )
        dispatcher.records.accept_record(report(receipt))


def sample_ids_of(pipeline, *receipts):
    """The IDs of the samples in the store of ``pipeline`` that the records ``receipts`` made, in store order."""
    return tuple(stored.sample_id for stored in pipeline.store.page() if source_record_id(stored.sample) in receipts)


def stored_samples_of(dispatcher, *receipts):
    """Wait until scenario "s" stores one sample of each record of ``receipts``; return their IDs in store order."""

    def stored_ids():
        with dispatcher.lifecycle.access.locked("s") as current:
            store = dispatcher.lifecycle.registry.storage.sample_store("s", current.store)
            stored = () if store is None else store.page(after_sequence=0, limit=1000)
        return tuple(item.sample_id for item in stored if source_record_id(item.sample) in receipts)

    assert became_true(lambda: len(stored_ids()) == len(receipts)), stored_ids()
    return stored_ids()


@pytest.fixture
def records():
    store = memory_records("s")
    yield store
    store.close()


@pytest.fixture
def training_requests():
    """The training request queue of scenario "s", in memory; ``make_samples`` gives it to the trainer that it steps."""
    queue = ScenarioTrainingRequests(memory_coordination().work_queue, "s")
    TEST_REQUESTS.append(queue)
    yield queue
    TEST_REQUESTS.remove(queue)


def file(training_requests, receipt, samples=()):
    """Queue a resolved request for a pipeline test."""
    return training_requests.file(request(receipt, samples))


@pytest.fixture
def build(records, training_requests):
    """Build trainers of scenario "s" over ``records`` (or ``store``) and ``requests``; each closes at teardown.

    ``processor`` takes the context and the stage's ``job_samples``.
    """
    trainers = []

    def build_trainer(component, processor=records_pipeline, mode="manual", job_samples=1, store=None):
        trainer = Trainer.build(
            "s",
            records if store is None else store,
            pipeline_factory=partial(processor, job_samples=job_samples),
            job_loop=JobLoop(component, scenario="s"),
            training_mode=mode,
            root=STUB_ROOT,
        )
        trainers.append(trainer)
        return trainer

    yield build_trainer
    for trainer in trainers:
        trainer.close()


@pytest.mark.parametrize("processor", [reports_pipeline, records_pipeline])
@pytest.mark.parametrize("job_samples", [1, 100])
def test_manual_waits_for_a_request_and_trains_the_samples_that_it_names_whatever_job_samples(
    records, build, processor, job_samples, training_requests
):
    backend = RecordingComponent()
    trainer = build(backend, processor, job_samples=job_samples)
    for receipt in ("other-session", "turn-1", "turn-2"):
        records.append(inference(receipt))
    records.append(
        AgentRecord.create(
            scenario="s", request_type=RequestType.REPORT, payload={"score": 0, "references": ["other-session"]}
        )
    )
    # Stored samples start no job in manual, however many there are, and the pipeline keeps none of them in memory.
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    assert not trainer.job_data_ready()
    assert not trainer.pipeline.untrained.held
    held = [source_record_id(stored.sample) for stored in trainer.pipeline.store.page()]
    assert held == (["other-session", "turn-1", "turn-2"] if processor is records_pipeline else ["other-session"])
    # The client chooses the newest stored samples; the request trains each of them, whatever job_samples.
    chosen = held[-2:]
    file(training_requests, "request-1", sample_ids_of(trainer.pipeline, *chosen))
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    assert result is not None
    batch = backend.batches[0]
    assert batch.request_id == "request-1"
    assert [source_record_id(sample) for sample in batch.samples] == chosen
    prepared = trainer.jobs.prepare_commit(result)
    assert {"request-1", *chosen} <= prepared.consumed_ids
    # The job data consumes the samples it takes; the samples that the client did not choose wait.
    assert len({item for item in prepared.consumed_ids if item.startswith(CONSUMED_SAMPLE_PREFIX)}) == len(chosen)
    assert prepared.metrics["training_request"]["text"] == "request-1"
    trainer.jobs.settle_commit(prepared)
    commit_running_job(trainer)
    assert not trainer.pipeline.untrained.held
    assert records.read("s", "turn-1") is not None
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    # A retry of the request returns its queue item and does not train again.
    assert file(training_requests, "request-1", sample_ids_of(trainer.pipeline, *chosen)).final
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None


def test_manual_runs_the_request_of_a_stage_that_reads_requests(records, build, training_requests):
    class RequestJobData(Jobs):
        supported_training_modes = frozenset({"manual"})
        reads_requests = True
        required_request_types = frozenset(RequestType)

        def make_job_data(self, samples, data_id):
            return JobData(data_id, tuple(samples))

    def request_pipeline(context, stores=None, job_samples=None):
        return TrainingPipeline(context, stores=stores, jobs=RequestJobData(context, None, job_samples))

    with pytest.raises(NotImplementedError, match="training_mode='auto'"):
        request_pipeline(PipelineContext("s"))
    backend = RecordingComponent()
    trainer = build(backend, request_pipeline)
    file(training_requests, "change")
    make_samples(trainer)
    assert advance_job(trainer.jobs) is not None
    # The job of the request has the request's data ID; with nothing held it has no samples.
    assert backend.batches[0].data_id == "s:request:change"
    assert backend.batches[0].request_id == "change"
    assert backend.batches[0].samples == ()


def test_missing_mode_implementation_fails_at_processor_initialization():
    class AutoOnlyJobData(Jobs):
        supported_training_modes = frozenset({"auto"})

        def make_job_data(self, samples, data_id):
            return JobData(data_id, samples)

    context = PipelineContext("s", training_mode="manual")
    with pytest.raises(NotImplementedError, match="does not implement training_mode='manual': it supports auto"):
        TrainingPipeline(context, jobs=AutoOnlyJobData(context, None, None))
    # The default job data trains nothing, so it is automatic only and a manual recipe has to name its own.
    with pytest.raises(NotImplementedError, match="does not implement training_mode='manual'"):
        TrainingPipeline(context)


def test_a_weight_stage_in_manual_trains_the_samples_that_a_request_names():
    """A stage that does not read requests takes one as a request to train the samples that it names, one or
    more, whatever job_samples."""

    class WeightJobData(Jobs):
        def make_job_data(self, samples, data_id):
            return JobData(data_id, samples)

    context = PipelineContext("s", training_mode="manual")
    pipeline = TrainingPipeline(
        context,
        samples=InferenceSamples(context),
        jobs=WeightJobData(context, None, None),
    )
    pipeline.push(inference("a"))
    pipeline.push(inference("b"))
    # The job samples are held, but no request is queued: manual starts no job.
    assert not pipeline.ready(2)
    pipeline.queue_requests([request("one", sample_ids_of(pipeline, "a", "b"))])
    batch = pipeline.build_job_data(2)
    assert batch.data_id == "s:request:one"
    assert batch.request.id == "one"
    assert [source_record_id(sample) for sample in batch.samples] == ["a", "b"]
    assert pipeline.job_data.acknowledge(batch.data_id) == frozenset({"sample:s.a:0", "sample:s.b:0", "one"})
    # One named sample is enough, fewer than job_samples; the other held sample waits.
    pipeline.push(inference("c"))
    pipeline.push(inference("d"))
    pipeline.queue_requests([request("two", sample_ids_of(pipeline, "d"))])
    batch = pipeline.build_job_data(2)
    assert batch.request.id == "two"
    assert [source_record_id(sample) for sample in batch.samples] == ["d"]
    pipeline.job_data.acknowledge(batch.data_id)
    assert not pipeline.untrained.held
    # A trained sample can train again.
    pipeline.queue_requests([request("three", sample_ids_of(pipeline, "a"))])
    assert [source_record_id(sample) for sample in pipeline.build_job_data(2).samples] == ["a"]
    pipeline.close()


def test_status_shows_how_far_a_partly_filled_batch_still_has_to_go():
    """A batch that will never fill has to look different from one that is still filling.

    An on-policy producer waits on the snapshot its batch makes. If the record stream picks up rows the
    producer did not send, the batch boundary shifts and the scenario settles below the batch size with the
    producer waiting for a snapshot that cannot come. Nothing else in the status distinguishes that from
    training that is merely slow.
    """

    class CountedJobData(Jobs):
        def make_job_data(self, samples, data_id):
            return JobData(data_id, samples)

    context = PipelineContext("s", training_mode="auto")
    pipeline = TrainingPipeline(
        context,
        samples=InferenceSamples(context),
        jobs=CountedJobData(context, 6, None),
    )
    assert pipeline.status() == {"ready_samples": 0, "buffer_size": 6}
    for index in range(3):
        pipeline.push(inference(f"inf-{index}"))
    # The status counts the stored samples that the pipeline read; advancing it reads them.
    pipeline.advance()
    assert pipeline.status() == {"ready_samples": 3, "buffer_size": 6}
    assert not pipeline.ready(4)
    pipeline.push(inference("inf-3"))
    assert pipeline.ready(4)
    assert pipeline.status()["ready_samples"] == 4
    pipeline.close()


def test_the_manual_status_counts_no_ready_sample_while_samples_wait():
    """Manual starts no automatic job, so its status counts no ready sample, however many untrained samples the store
    holds."""

    class CountedJobData(Jobs):
        def make_job_data(self, samples, data_id):
            return JobData(data_id, samples)

    context = PipelineContext("s", training_mode="manual")
    pipeline = TrainingPipeline(context, samples=InferenceSamples(context), jobs=CountedJobData(context, 2, None))
    pipeline.push(inference("a"))
    pipeline.push(inference("b"))
    pipeline.advance()
    assert pipeline.status() == {"ready_samples": 0, "buffer_size": 2}
    pipeline.close()


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_processor_uses_shared_data_and_one_batch_assembly_hook(records, build, mode, training_requests):
    class TrajectoryJobData(Jobs):
        required_request_types = frozenset({RequestType.INFERENCE})

        def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
            return JobData(data_id, tuple(samples))

    def trajectory_pipeline(context, stores=None, job_samples=None):
        return TrainingPipeline(
            context,
            stores=stores,
            samples=InferenceSamples(context),
            jobs=TrajectoryJobData(context, None, job_samples),
        )

    backend = RecordingComponent()
    trainer = build(backend, trajectory_pipeline, mode=mode, job_samples=2)
    records.append(inference("first"))
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    records.append(inference("second"))
    if mode == "manual":
        # The job samples are held, and manual still waits for a request.
        make_samples(trainer)
        assert advance_job(trainer.jobs) is None
        file(training_requests, "use-the-trajectory", sample_ids_of(trainer.pipeline, "first", "second"))
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    # The same hook shapes the job data of both modes.
    assert [source_record_id(sample) for sample in backend.batches[0].samples] == ["first", "second"]
    assert (backend.batches[0].request_id is None) == (mode == "auto")
    # The pipeline assigns the ID of each batch, and the hook uses it.
    expected_id = "s:data:1" if mode == "auto" else "s:request:use-the-trajectory"
    assert backend.batches[0].data_id == expected_id
    prepared = trainer.jobs.prepare_commit(result)
    expected = {"first", "second", "sample:s.first:0", "sample:s.second:0"} | (
        {"use-the-trajectory"} if mode == "manual" else set()
    )
    assert prepared.consumed_ids == frozenset(expected)
    trainer.jobs.settle_commit(prepared)
    commit_running_job(trainer)
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None


def test_factory_cannot_silently_change_the_processor_mode(build):
    with pytest.raises(ValueError, match="preserve the requested training_mode"):
        build(
            RecordingComponent(),
            lambda ctx, stores, job_samples: TrainingPipeline(replace(ctx, training_mode="auto"), stores),
        )


def test_a_request_trains_in_auto_before_the_waiting_samples_and_leaves_them(records, build, training_requests):
    backend = RecordingComponent()
    trainer = build(backend, mode="auto", job_samples=2)
    records.append(inference("a"))
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    # One sample waits, fewer than a job's samples. A request trains at once, in auto too.
    file(training_requests, "change")
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    assert backend.batches[-1].request_id == "change"
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(result))
    commit_running_job(trainer)
    make_samples(trainer)
    assert training_requests.get("change").final
    assert advance_job(trainer.jobs) is None
    # The waiting sample still trains in the automatic job, once a second one arrives.
    records.append(inference("b"))
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    assert [source_record_id(item) for item in backend.batches[-1].samples] == ["a", "b"]
    assert backend.batches[-1].request_id is None


def test_a_job_trainer_skips_a_failed_request_instead_of_submitting_it_again(tmp_path, records, training_requests):
    component = SubmitRaisesForRequestOne(tmp_path / "checkpoints")
    trainer = Trainer.build(
        "s",
        records,
        pipeline_factory=partial(threshold_pipeline, job_samples=1),
        job_loop=JobLoop(component, scenario="s"),
        training_mode="manual",
        root=STUB_ROOT,
    )
    failure(records, "a")
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    file(training_requests, "one", sample_ids_of(trainer.pipeline, "a"))
    with pytest.raises(RuntimeError, match="submit failed"):
        make_samples(trainer)
        advance_job(trainer.jobs)
    # What the dispatcher does when a request's step raises.
    assert trainer.fail_pending_request("RuntimeError: submit failed")
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    assert result.metrics["skipped"] == "request failed"
    assert result.metrics["error"] == "RuntimeError: submit failed"
    prepared = trainer.jobs.prepare_commit(result)
    # The skip consumes the request and the records whose sample is stored; it trains no sample.
    assert prepared.consumed_ids == frozenset({"one", "a", "report-a"})
    trainer.jobs.settle_commit(prepared)
    # The skipped request trained no sample, so the next request can name it.
    file(training_requests, "two", sample_ids_of(trainer.pipeline, "a"))
    make_samples(trainer)
    assert advance_job(trainer.jobs) is not None
    assert component.submit_texts == ["one", "two"]
    assert [source_record_id(sample) for sample in component.submitted[-1].data.read().samples] == ["a"]
    trainer.close()


def test_hybrid_and_other_unknown_modes_are_refused():
    pipeline = reports_pipeline(PipelineContext("s"))
    for mode in ("hybrid", "either"):
        with pytest.raises(ValueError, match="training_mode must be 'auto' or 'manual'"):
            PipelineContext("s", training_mode=mode)
        with pytest.raises(ValueError, match="training_mode must be 'auto' or 'manual'"):
            pipeline.set_training_mode(mode)
    pipeline.close()


@pytest.mark.parametrize("processor", [reports_pipeline, records_pipeline])
def test_manual_runs_a_harness_request_alone_when_no_units_are_held(records, build, processor, training_requests):
    backend = RecordingComponent()
    trainer = build(backend, processor, job_samples=2)
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    file(training_requests, "alone")
    make_samples(trainer)
    result = advance_job(trainer.jobs)
    assert result is not None
    batch = backend.batches[0]
    assert batch.data_id == "s:request:alone"
    assert batch.request_id == "alone"
    assert batch.samples == ()
    prepared = trainer.jobs.prepare_commit(result)
    assert prepared.consumed_ids == frozenset({"alone"})
    assert prepared.metrics["training_request"]["id"] == "alone"
    trainer.jobs.settle_commit(prepared)
    commit_running_job(trainer)
    make_samples(trainer)
    assert training_requests.get("alone").final
    make_samples(trainer)
    assert advance_job(trainer.jobs) is None
    assert trainer.pipeline.context.training_mode == "manual"


def test_manual_gives_each_request_the_failures_that_it_names(records, build, training_requests):
    backend = RecordingComponent()
    trainer = build(backend, reports_pipeline, job_samples=2)

    def step():
        make_samples(trainer)
        result = advance_job(trainer.jobs)
        if result is None:
            return None
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(result))
        commit_running_job(trainer)
        batch = backend.batches[-1]
        return batch.request_id, [source_record_id(sample) for sample in batch.samples]

    for receipt in ("a", "b", "c"):
        failure(records, receipt)
    # The failures start no job: they wait for a request.
    assert step() is None
    file(training_requests, "one", sample_ids_of(trainer.pipeline, "a", "c"))
    assert step() == ("one", ["a", "c"])
    failure(records, "d")
    assert step() is None
    # The client names a trained failure again; the request trains more than job_samples, in store order.
    file(training_requests, "two", sample_ids_of(trainer.pipeline, "d", "b", "a"))
    assert step() == ("two", ["a", "b", "d"])
    failure(records, "e")
    assert step() is None


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_every_mode_keeps_the_samples_beyond_the_next_job_for_later_jobs(caplog, mode):
    # A trace job takes one sample by default, and an automatic job takes the data of one job.
    with closing(reports_pipeline(PipelineContext("s", training_mode=mode))) as processor:
        assert processor.facts.buffer_size == 1

        def fail(index):
            processor.push(inference(f"inf-{index}"))
            processor.push(
                AgentRecord.create(
                    scenario="s",
                    request_type=RequestType.REPORT,
                    payload={"score": 0, "references": [f"inf-{index}"]},
                    agent_record_id=f"rep-{index}",
                )
            )

        with caplog.at_level(logging.WARNING, logger="reef.control.trainers.pipeline"):
            for index in range(20):
                fail(index)
        # Every ready unit is saved as items, which consumes its records; nothing is released untrained.
        assert processor.classic_recipe.stage.ready_units == {}
        retention = processor.classic_recipe.stage.releasable_record_ids()
        assert {f"inf-{i}" for i in range(20)} | {f"rep-{i}" for i in range(20)} <= retention
        assert not [record for record in caplog.records if record.name == "reef.control.trainers.pipeline"]
        if mode == "manual":
            # The client chooses the oldest sample for each request.
            processor.queue_requests([request("do-it", sample_ids_of(processor, "inf-0"))])
        reserved = processor.build_job_data(1)
        # A stage that builds job data in batches writes the rows and keeps none, so read what the job trains.
        directory = processor.job_data.pending.directory
        rows = reserved.samples if directory is None else directory.read().samples
        fail(20)
        fail(21)
        # The handed-out job data keeps the oldest sample; the other samples wait for later jobs.
        assert [source_record_id(sample) for sample in rows] == ["inf-0"]
        request_ids = {"do-it"} if mode == "manual" else set()
        assert processor.job_data.acknowledge(reserved.data_id) == frozenset({"sample:s.rep-0:0", *request_ids})
        if mode == "manual":
            processor.queue_requests([request("again", sample_ids_of(processor, "inf-1"))])
        following = processor.build_job_data(1)
        next_directory = processor.job_data.pending.directory
        next_rows = following.samples if next_directory is None else next_directory.read().samples
        assert [source_record_id(sample) for sample in next_rows] == ["inf-1"]
        assert len(processor.untrained.held) == (0 if mode == "manual" else 21)
