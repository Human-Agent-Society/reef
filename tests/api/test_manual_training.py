"""Training requests: manual runs each with the samples that it names; auto refuses them."""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from threading import Event

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support import trainers
from tests.support.harness_jobs import (
    COMPONENT,
    UNCHANGED,
    TreeArtifacts,
    changed_rules,
    harness_recipe,
    rebuilt_recipe,
)
from tests.support.harness_service import (
    catalog,
    drive_job,
    drive_trainer_job,
    harness_dispatcher,
    job_backend,
    mode_mount,
    seed_root,
)
from tests.support.harness_stages import harness_stages, records_pipeline, reports_pipeline
from tests.support.polling import became_true
from tests.support.records import item_records, memory_records
from tests.support.runtime_stubs import (
    STUB_ROOT,
    RecordingComponent,
    StubInferenceRuntime,
    StubTrainingComponent,
    job_sized_stages,
    live_objects,
)
from tests.support.samples_service import make_samples as produce_samples
from tests.support.samples_service import without_samples_worker
from tests.support.serving import wait_for_serving
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples, threshold_pipeline
from tests.support.trainers import give_requests

from reef.artifact.artifact import ArtifactNotFoundError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.recipe import Recipe
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.interface import CallFinished, RequestTraining
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.control.trainers.trainer import Trainer
from reef.control.training_requests import ScenarioTrainingRequests
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.atif import source_record_id
from reef.harness.tree import TreePatch
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import Sample
from reef.protocol.training import TrainingSource
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.traces import InferenceSamples
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.samples import CONSUMED_SAMPLE_PREFIX
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.job_values import ArtifactTextFiles, ComponentArtifacts
from reef.train.harness_backend.state import HarnessState
from reef.train.jobs import Jobs
from reef.train.manager import MANAGER_REQUEST_PREFIX, MANAGER_SESSION, Train, TrainFrom, TrainingManager
from reef.train.service.job_queue import scenario_jobs


def commit_running_job(trainer):
    """Commit the end of the job whose submission ``trainer`` committed, when one runs: a ``RecordingComponent`` job
    ends in ``submit``, so its end is the trainer's next result."""
    while trainer.job_running:
        ended = trainer.jobs.advance_job()
        assert ended is not None, "the running job has its end to commit"
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))


def inference(receipt, scenario="s"):
    return AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"messages": [{"role": "user", "content": receipt}]},
        agent_record_id=receipt,
    )


def train_body(receipt, samples=()):
    """An internal queue payload with already resolved members."""
    body = {"text": receipt, "session": "session-1", "artifact_id": "artifact-1"}
    return {**body, "samples": list(samples)} if samples else body


def request(receipt, samples=()):
    """The request ``receipt`` as the scenario gives it to a pipeline."""
    return TrainingRequest.from_json(train_body(receipt, samples), request_id=receipt)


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
    scenario = dispatcher.get_or_create_scenario("s")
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


def sample_ids_of(pipeline, *receipts):
    """The IDs of the samples in the store of ``pipeline`` that the records ``receipts`` made, in store order."""
    return tuple(stored.sample_id for stored in pipeline.store.page() if source_record_id(stored.sample) in receipts)


def stored_samples_of(dispatcher, *receipts):
    """Wait until scenario "s" stores one sample of each record of ``receipts``; return their IDs in store order."""

    def stored_ids():
        stored = dispatcher.records.stored_samples("s", after_sequence=0, limit=1000)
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


@pytest.fixture
def open_dispatcher(tmp_path):
    """Open ``harness_dispatcher`` over the test's directory; each dispatcher closes at teardown."""
    opened = []

    def open_one(recipe, live=None):
        dispatcher = harness_dispatcher(tmp_path, recipe, LiveObjects() if live is None else live)
        opened.append(dispatcher)
        return dispatcher

    yield open_one
    for dispatcher in reversed(opened):
        dispatcher.close()


def artifact_texts(dispatcher, scenario="s"):
    rows = catalog(dispatcher.get_or_create_scenario(scenario))
    return [row.get("metrics", {}).get("training_request", {}).get("text") for row in rows]


def recipe_in(mode, tmp_path, method, **fields) -> tuple[HarnessEvolutionRecipe, LiveObjects]:
    """A pi harness recipe over ``method`` in training mode ``mode``, and its live objects; ``fields`` go to
    ``harness_recipe``."""
    recipe, live = harness_recipe(tmp_path, method, **fields)
    return replace(recipe, training_mode=mode), live


def recipe_trainer(recipe: HarnessEvolutionRecipe, live: LiveObjects, records) -> Trainer:
    """The recipe's trainer over an in-memory commit history whose base is the recipe's seed."""
    return trainers.recipe_trainer(
        recipe,
        live,
        "s",
        records,
        artifacts=ComponentArtifacts(TreeArtifacts(recipe.seed), COMPONENT),
        root=seed_root(recipe),
    )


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
    assert trainer.jobs.advance_job() is None
    assert not trainer.job_data_ready()
    assert not trainer.pipeline.held
    held = [source_record_id(stored.sample) for stored in trainer.pipeline.store.page()]
    assert held == (["other-session", "turn-1", "turn-2"] if processor is records_pipeline else ["other-session"])
    # The client chooses the newest stored samples; the request trains each of them, whatever job_samples.
    chosen = held[-2:]
    file(training_requests, "request-1", sample_ids_of(trainer.pipeline, *chosen))
    make_samples(trainer)
    result = trainer.jobs.advance_job()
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
    assert not trainer.pipeline.held
    assert records.read("s", "turn-1") is not None
    make_samples(trainer)
    assert trainer.jobs.advance_job() is None
    # A retry of the request returns its queue item and does not train again.
    assert file(training_requests, "request-1", sample_ids_of(trainer.pipeline, *chosen)).final
    make_samples(trainer)
    assert trainer.jobs.advance_job() is None


def test_auto_keeps_recipe_batching(records, build):
    backend = RecordingComponent()
    trainer = build(backend, mode="auto", job_samples=2)
    records.append(inference("a"))
    make_samples(trainer)
    assert trainer.jobs.advance_job() is None
    records.append(inference("b"))
    make_samples(trainer)
    assert trainer.jobs.advance_job() is not None
    assert [source_record_id(sample) for sample in backend.batches[0].samples] == ["a", "b"]
    assert backend.batches[0].request_id is None


def test_manual_recovery_replays_pending_requests_but_not_committed_ones(tmp_path, build, training_requests):
    data, backend = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(None)), RecordingComponent()
    records = item_records(data, "s")
    first = build(backend, store=records)
    records.append(inference("a"))
    file(training_requests, "committed")
    make_samples(first)
    result = first.jobs.advance_job()
    prepared = first.jobs.prepare_commit(result)
    first.jobs.settle_commit(prepared)
    # Simulate a crash after the commit history landed but before compaction.
    file(training_requests, "pending")
    first.close()
    data.close()
    data = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(None))
    records = item_records(data, "s")
    recovered = build(backend, store=records)
    recovered.data.restore_consumed_records(prepared.consumed_ids)
    make_samples(recovered)
    assert recovered.jobs.advance_job() is not None
    assert [batch.request_id for batch in backend.batches] == ["committed", "pending"]
    recovered.close()
    data.close()


def test_train_route_needs_no_inference_and_retries_do_not_train_twice(tmp_path, open_dispatcher):
    called = Event()
    seen = []

    def method(workspace, services):
        seen.append((workspace.request(), workspace.traces()))
        called.set()

    dispatcher = open_dispatcher(
        *rebuilt_recipe(*recipe_in("manual", tmp_path, method), pipeline_stages=harness_stages())
    )
    dispatcher.get_or_create_scenario("s")

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            for body in (
                {},
                {"text": ""},
                {"text": "x", "session": "s"},
                {"text": "x", "session": 1, "artifact_id": "r"},
                {"text": "x" * 4001, "session": "s", "artifact_id": "r"},
            ):
                response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
                assert response.status == 400, await response.text()
            assert not called.is_set()
            body = {
                "agent_record_id": "request-1",
                "text": "Prefer tests first",
                "session": "session-1",
                "artifact_id": "artifact-1",
            }
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            assert (await response.json())["request_type"] == "train"
            assert await asyncio.to_thread(called.wait, 5)
            assert seen[0][0].text == "Prefer tests first"
            assert seen[0][1] == ()
            assert seen[0][0].id == "request-1"
            retry = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert retry.status == 200
            conflict = await client.post(
                "/reef/train", headers={"x-reef-scenario": "s"}, json={**body, "text": "Different"}
            )
            assert conflict.status == 409

    asyncio.run(run())
    dispatcher.close()
    assert len(seen) == 1


def test_auto_takes_a_request(tmp_path, open_dispatcher):
    dispatcher = open_dispatcher(*harness_recipe(tmp_path, lambda workspace, services: None))
    scenario = dispatcher.get_or_create_scenario("s")
    assert scenario.training_mode == "auto"
    assert file_request(dispatcher, "one") == "one"
    # The request's step commits in auto mode: a request trains before the waiting samples.
    assert became_true(lambda: committed_row(dispatcher, "one") is not None)


def test_manual_runs_the_request_of_a_stage_that_reads_requests(records, build, training_requests):
    class RequestJobData(Jobs):
        supported_training_modes = frozenset({"manual"})
        reads_requests = True
        required_request_types = frozenset(RequestType)

        def make_job_data(self, samples, data_id):
            return JobData(data_id, tuple(samples))

    def request_pipeline(context, job_samples=None):
        return TrainingPipeline(context, jobs=RequestJobData(context, None, job_samples))

    with pytest.raises(NotImplementedError, match="training_mode='auto'"):
        request_pipeline(PipelineContext("s"))
    backend = RecordingComponent()
    trainer = build(backend, request_pipeline)
    file(training_requests, "change")
    make_samples(trainer)
    assert trainer.jobs.advance_job() is not None
    # The job of the request has the request's data ID; with nothing held it has no samples.
    assert backend.batches[0].data_id == "s:request:change"
    assert backend.batches[0].request_id == "change"
    assert backend.batches[0].samples == ()


def test_pipeline_context_keeps_mode_when_recipe_takes_requests():
    context = PipelineContext("s", training_mode="manual")
    processor = reports_pipeline(context)
    assert processor.training_mode == "manual"
    processor.close()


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
    assert pipeline.acknowledge(batch.data_id) == frozenset({"sample:s.a:0", "sample:s.b:0", "one"})
    # One named sample is enough, fewer than job_samples; the other held sample waits.
    pipeline.push(inference("c"))
    pipeline.push(inference("d"))
    pipeline.queue_requests([request("two", sample_ids_of(pipeline, "d"))])
    batch = pipeline.build_job_data(2)
    assert batch.request.id == "two"
    assert [source_record_id(sample) for sample in batch.samples] == ["d"]
    pipeline.acknowledge(batch.data_id)
    assert not pipeline.held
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


def test_manual_status_and_listing_name_no_automatic_job_while_samples_wait():
    """Manual starts no automatic job, so its status counts no ready sample and the next job lists none, however
    many untrained samples the store holds."""

    class CountedJobData(Jobs):
        def make_job_data(self, samples, data_id):
            return JobData(data_id, samples)

    context = PipelineContext("s", training_mode="manual")
    pipeline = TrainingPipeline(context, samples=InferenceSamples(context), jobs=CountedJobData(context, 2, None))
    pipeline.push(inference("a"))
    pipeline.push(inference("b"))
    pipeline.advance()
    assert pipeline.status() == {"ready_samples": 0, "buffer_size": 2}
    assert pipeline.sample_reads.next_job_listing() == ()
    # A switch to auto reads the store again, and the same samples wait for the next automatic job.
    pipeline.set_training_mode("auto")
    assert pipeline.status() == {"ready_samples": 2, "buffer_size": 2}
    assert len(pipeline.sample_reads.next_job_listing()) == 2
    pipeline.close()


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_processor_uses_shared_data_and_one_batch_assembly_hook(records, build, mode, training_requests):
    class TrajectoryJobData(Jobs):
        required_request_types = frozenset({RequestType.INFERENCE})

        def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
            return JobData(data_id, tuple(samples))

    def trajectory_pipeline(context, job_samples=None):
        return TrainingPipeline(
            context,
            samples=InferenceSamples(context),
            jobs=TrajectoryJobData(context, None, job_samples),
        )

    backend = RecordingComponent()
    trainer = build(backend, trajectory_pipeline, mode=mode, job_samples=2)
    records.append(inference("first"))
    make_samples(trainer)
    assert trainer.jobs.advance_job() is None
    records.append(inference("second"))
    if mode == "manual":
        # The job samples are held, and manual still waits for a request.
        make_samples(trainer)
        assert trainer.jobs.advance_job() is None
        file(training_requests, "use-the-trajectory", sample_ids_of(trainer.pipeline, "first", "second"))
    make_samples(trainer)
    result = trainer.jobs.advance_job()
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
    assert trainer.jobs.advance_job() is None


def test_factory_cannot_silently_change_the_processor_mode(build):
    with pytest.raises(ValueError, match="preserve the requested training_mode"):
        build(RecordingComponent(), lambda ctx, job_samples: TrainingPipeline(replace(ctx, training_mode="auto")))


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_switch_during_reserved_batch_keeps_original_acknowledgement(records, build, mode, training_requests):
    trainer = build(RecordingComponent(), mode=mode)
    if mode == "auto":
        records.append(inference("first"))
    else:
        file(training_requests, "first")
    make_samples(trainer)
    result = trainer.jobs.advance_job()
    original = trainer.pending_job_data
    target = "manual" if mode == "auto" else "auto"
    processor = trainer.pipeline
    trainer.set_training_mode(target)
    assert trainer.pipeline is processor
    assert trainer.pipeline.training_mode == target
    assert trainer.pending_job_data is original
    prepared = trainer.jobs.prepare_commit(result)
    assert prepared.consumed_ids == ({"first", "sample:s.first:0"} if mode == "auto" else {"first"})
    trainer.jobs.settle_commit(prepared)
    commit_running_job(trainer)
    if target == "manual":
        file(training_requests, "next")
    else:
        records.append(inference("next"))
    make_samples(trainer)
    assert trainer.jobs.advance_job() is not None
    following = trainer.pending_job_data
    assert (following.request is not None) == (target == "manual")


def test_a_request_trains_in_auto_before_the_waiting_samples_and_leaves_them(records, build, training_requests):
    backend = RecordingComponent()
    trainer = build(backend, mode="auto", job_samples=2)
    records.append(inference("a"))
    make_samples(trainer)
    assert trainer.jobs.advance_job() is None
    # One sample waits, fewer than a job's samples. A request trains at once, in auto too.
    file(training_requests, "change")
    make_samples(trainer)
    result = trainer.jobs.advance_job()
    assert backend.batches[-1].request_id == "change"
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(result))
    commit_running_job(trainer)
    make_samples(trainer)
    assert training_requests.get("change").final
    assert trainer.jobs.advance_job() is None
    # The waiting sample still trains in the automatic job, once a second one arrives.
    records.append(inference("b"))
    make_samples(trainer)
    result = trainer.jobs.advance_job()
    assert [source_record_id(item) for item in backend.batches[-1].samples] == ["a", "b"]
    assert backend.batches[-1].request_id is None


@pytest.mark.parametrize("takes_requests", [False, True], ids=["record-only", "harness"])
def test_an_update_refuses_a_training_mode(tmp_path, open_dispatcher, takes_requests):
    """The recipe is the one source of the mode (RFC #2117): an update that names one is refused, for every
    scenario, and changes nothing."""
    recipe, live = (
        recipe_in("manual", tmp_path, lambda workspace, services: None)
        if takes_requests
        else (Recipe(), LiveObjects())
    )
    dispatcher = open_dispatcher(recipe, live)
    scenario = dispatcher.get_or_create_scenario("s")
    processor = scenario.trainer.pipeline
    mode = "manual" if takes_requests else "auto"

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            url = "/reef/scenarios/s/update"
            for invalid in (
                {},
                {"training_mode": "auto"},
                {"training_mode": "manual"},
                {"training_mode": "hybrid"},
                {"training_mode": []},
                {"training_mode": "auto", "serving_config": {}},
                {"batch_size": 2},
            ):
                response = await client.post(url, json=invalid)
                assert response.status == 400
            response = await client.post(url, json={"training_mode": "auto"})
            assert "mount a recipe with config.training_mode" in await response.text()
            response = await client.post("/reef/scenarios/missing/update", json={"training_mode": "manual"})
            assert response.status == 400
            assert not dispatcher.has_scenario("missing")
            assert dispatcher.get_or_create_scenario("s").trainer.pipeline is processor
            assert processor.training_mode == mode
            settings = await (await client.get("/reef/scenarios/s/settings")).json()
            assert settings["training_mode"] == mode
            if takes_requests:
                # The status lists the scenarios that train; a record-only one does not.
                status = await (await client.get("/reef/status")).json()
                assert status["scenarios"]["s"]["training_mode"] == mode

    asyncio.run(run())


def test_a_mount_that_changes_the_mode_does_not_wait_for_the_running_method(tmp_path, open_dispatcher):
    entered, release = Event(), Event()

    def method(workspace, services):
        entered.set()
        assert release.wait(5)

    dispatcher = open_dispatcher(*recipe_in("manual", tmp_path, method))
    dispatcher.get_or_create_scenario("s")

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            try:
                response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=train_body("one"))
                assert response.status == 200
                assert await asyncio.to_thread(entered.wait, 3)
                response = await asyncio.wait_for(
                    client.post("/reef/scenarios/s/update", json={"recipe": mode_mount("auto")}), timeout=2
                )
                assert response.status == 200, await response.text()
                assert not release.is_set()
                scenario = dispatcher.get_or_create_scenario("s")
                assert scenario.trainer.pipeline.training_mode == "auto"
                # The new instance holds the request's job, which still runs: the mount neither waits for it nor
                # stops it.
                assert scenario.trainer.job_running
            finally:
                release.set()
        # The job ends, and its request commits on the new instance.
        assert became_true(lambda: committed_skip(dispatcher, "one") == UNCHANGED)

    asyncio.run(run())


def test_the_recipes_mode_survives_a_reload_and_a_restart(tmp_path, open_dispatcher):
    def method(workspace, services):
        return None

    dispatcher = open_dispatcher(*harness_recipe(tmp_path, method))
    scenario = dispatcher.get_or_create_scenario("s")
    assert scenario.trainer.pipeline.training_mode == "auto"
    dispatcher.set_recipe("s", mode_mount("manual"))
    mounted = dispatcher.get_or_create_scenario("s")
    assert mounted is not scenario and mounted.trainer.pipeline.training_mode == "manual"
    reloaded = dispatcher.registry.reload("s")
    assert reloaded is not mounted and reloaded.trainer.pipeline.training_mode == "manual"
    dispatcher.set_recipe("s", mode_mount("auto"))
    assert dispatcher.get_or_create_scenario("s").trainer.pipeline.training_mode == "auto"
    dispatcher.set_recipe("s", mode_mount("manual"))
    file_request(dispatcher, "one")
    assert became_true(lambda: committed_skip(dispatcher, "one") == UNCHANGED)
    # The step's job committed twice: its submission and its end.
    assert became_true(lambda: dispatcher.get_or_create_scenario("s").commit_number == 2)
    dispatcher.close()
    # A new process loads the committed state and the mounted recipe, in its mode.
    restarted = open_dispatcher(*harness_recipe(tmp_path, method))
    loaded = restarted.get_or_create_scenario("s")
    assert loaded.commit_number == 2 and loaded.trainer.pipeline.training_mode == "manual"
    assert restarted.settings.scenario_settings("s")["training_mode"] == "manual"
    assert restarted.settings.stored_settings("s").training_mode is None
    restarted.close()


def committed_row(dispatcher, text):
    """The metrics of the step that answered the request ``text``, newest first; a job's submission names the
    request too, and is passed over."""
    for row in dispatcher.get_or_create_scenario("s").snapshot_queries.snapshot_rows(
        dispatcher.get_or_create_scenario("s").commit_number
    ):
        metrics = row.get("metrics") or {}
        if metrics.get("training_job", {}).get("event") == "submitted":
            continue
        if metrics.get("training_request", {}).get("text") == text:
            return metrics
    return None


def committed_skip(dispatcher, text):
    row = committed_row(dispatcher, text)
    return None if row is None else row.get("skipped")


def automatic_traces(dispatcher):
    """The trace count of every committed step that ran without a request."""
    return [
        metrics["traces"]
        for row in catalog(dispatcher.get_or_create_scenario("s"))
        if (metrics := row.get("metrics")) and "training_request" not in metrics
    ]


def asked(workspace):
    """The request a step answers, ``None`` for an automatic step, and the records of the step's traces."""
    request = workspace.request()
    return (None if request is None else request.text, tuple(trace.record for trace in workspace.traces()))


def raising_method(calls, *, poison="poison", error="poison method", with_traces=False):
    """A method that raises on the poison request (on every call when ``poison`` is None) and holds its first
    attempt open until released. It records each request text, with the trace records if ``with_traces``."""
    entered, release = Event(), Event()

    def method(workspace, services):
        text, traces = asked(workspace)
        calls.append((text, traces) if with_traces else text)
        if text == poison or poison is None:
            if len(calls) == 1:
                entered.set()
                release.wait(10)
            raise RuntimeError(error)

    return method, entered, release


def test_a_step_whose_evaluation_raised_keeps_its_candidate_and_says_where_it_failed(tmp_path, open_dispatcher):
    """The candidate reached its evaluation and the scorer raised: the skip row says the step failed during its
    evaluation, and keeps the candidate's change and the method's notes, so the pages show what was tried."""
    from reef.control.api.pages.artifact import failed_words

    def method(workspace, services):
        workspace.write_tree(workspace.tree().apply(TreePatch(changed_rules("marker rules\n"))))
        workspace.write_output("one rules entry", {"entries": 1})

    def score(task, result):
        raise ValueError("the scorer could not read the rollout")

    dispatcher = open_dispatcher(*recipe_in("manual", tmp_path, method, score=score))
    dispatcher.get_or_create_scenario("s")
    file_request(dispatcher, "broken scorer")
    assert became_true(lambda: committed_skip(dispatcher, "broken scorer") == "request failed")
    row = committed_row(dispatcher, "broken scorer")
    assert row["failed_stage"] == "evaluating"
    assert row["error"] == "ValueError: the scorer could not read the rollout"
    assert row["method_notes"] == {"entries": 1}
    assert row["patch"] == changed_rules("marker rules\n")
    assert failed_words(row).startswith("The step failed during its evaluation")


def test_a_queue_of_failing_requests_drains_and_keeps_the_selected_mode(tmp_path, open_dispatcher):
    """No further record arrives after the two requests, so the failed jobs wake the worker until both are
    consumed. A failed request is not run again, and the scenario keeps the selected mode."""
    calls = []
    method, entered, release = raising_method(calls, poison=None, error="method outage")
    dispatcher = open_dispatcher(*recipe_in("manual", tmp_path, method))
    try:
        scenario = dispatcher.get_or_create_scenario("s")
        assert scenario.store.durable
        file_request(dispatcher, "p1")
        assert entered.wait(5)
        file_request(dispatcher, "p2")
        release.set()
        assert became_true(lambda: committed_skip(dispatcher, "p1") == "request failed")
        assert became_true(lambda: committed_skip(dispatcher, "p2") == "request failed")
        assert calls == ["p1", "p2"]
        assert committed_row(dispatcher, "p2")["error"] == "RuntimeError: method outage"
        current = dispatcher.get_or_create_scenario("s")
        assert current.trainer.pipeline.training_mode == "manual"
        assert current.pending_requests() == 0
        assert file_request(dispatcher, "p3") == "p3"
        assert became_true(lambda: committed_skip(dispatcher, "p3") == "request failed")
    finally:
        release.set()


def test_a_failed_request_is_skipped_with_its_error_and_the_queue_moves_on(tmp_path, open_dispatcher):
    calls = []
    method, entered, release = raising_method(calls)
    dispatcher = open_dispatcher(*recipe_in("manual", tmp_path, method))
    try:
        dispatcher.get_or_create_scenario("s")
        file_request(dispatcher, "poison")
        assert entered.wait(5)
        file_request(dispatcher, "fine")
        file_request(dispatcher, "fine again")
        release.set()
        assert became_true(lambda: committed_skip(dispatcher, "fine again") == UNCHANGED)
        # The skip row consumed the failed request without another method call; the fresh ones ran after it.
        assert calls == ["poison", "fine", "fine again"]
        assert committed_skip(dispatcher, "poison") == "request failed"
        assert committed_row(dispatcher, "poison")["error"] == "RuntimeError: poison method"
        assert committed_skip(dispatcher, "fine") == UNCHANGED
        assert "error" not in committed_row(dispatcher, "fine")
        current = dispatcher.get_or_create_scenario("s")
        assert current.pending_requests() == 0
        assert current.trainer.pipeline.failed_requests == {}
        assert became_true(lambda: current.training_requests.get("poison").final)
        assert current.trainer.pipeline.training_mode == "manual"
    finally:
        release.set()


def test_a_failed_request_is_skipped_alone_and_its_units_wait_for_the_next_request(tmp_path, open_dispatcher):
    calls = []
    method, entered, release = raising_method(calls, with_traces=True)
    dispatcher = open_dispatcher(*recipe_in("manual", tmp_path, method))
    try:
        dispatcher.get_or_create_scenario("s")
        file_request(dispatcher, "poison")
        assert entered.wait(5)
        # The failing exchange arrives while the attempt holds.
        dispatcher.records.accept_record(inference("a"))
        dispatcher.records.accept_record(report("a"))
        release.set()
        assert became_true(lambda: committed_skip(dispatcher, "poison") == "request failed")
        # The skip row took no method call.
        assert calls == [("poison", ())]
        current = dispatcher.get_or_create_scenario("s")
        skip = next(
            record
            for record in current.store.history()
            if record.metrics is not None and "training_request" in record.metrics
        )
        # The skip row consumed the request and no sample. The samples service reads the exchange's records
        # on its own; when it stored their sample before the skip, the skip consumes those records too.
        assert "poison" in skip.consumed_ids
        assert skip.consumed_ids <= {"poison", "a", "report-a"}
        assert not any(item.startswith(CONSUMED_SAMPLE_PREFIX) for item in skip.consumed_ids)
        assert current.records.read("s", "report-a") is not None
        assert current.pending_requests() == 0
        assert current.trainer.pipeline.failed_requests == {}
    finally:
        release.set()
    dispatcher.close()

    seen = []

    def method_again(workspace, services):
        seen.append(asked(workspace))

    restarted = open_dispatcher(*recipe_in("manual", tmp_path, method_again))
    # The failed request's job committed twice: its submission and its end.
    assert restarted.get_or_create_scenario("s").commit_number == 2
    # Recovery never replays the request that the skip row named; the next request names the exchange's
    # sample, which waited.
    file_request(restarted, "after", stored_samples_of(restarted, "a"))
    assert became_true(lambda: committed_skip(restarted, "after") == UNCHANGED)
    assert seen == [("after", ("a",))]
    loaded = restarted.get_or_create_scenario("s")
    assert loaded.commit_number == 4
    assert "poison" not in {request.id for request in loaded.training_requests.queued()}
    assert loaded.pending_requests() == 0


def test_a_logless_scenario_ends_a_failed_requests_job_and_runs_the_next_request(tmp_path):
    calls = []
    entered, release = Event(), Event()

    def method(workspace, services):
        text = workspace.request().text
        calls.append(text)
        if text == "poison":
            raise RuntimeError("poison method")
        entered.set()
        release.wait(10)

    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    recipe, live = recipe_in("manual", tmp_path, method)
    dispatcher = Dispatcher(
        factory,
        live=live,
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    )
    try:
        scenario = dispatcher.get_or_create_scenario("s")
        assert not scenario.store.durable
        file_request(dispatcher, "poison")
        # The failed job's end is the last commit: its submission was the first.
        assert became_true(lambda: scenario.commit_number == 2)
        assert dispatcher.get_or_create_scenario("s") is scenario
        skipped = last_committed(scenario)
        assert skipped["skipped"] == "request failed"
        assert skipped["training_request"]["id"] == "poison"
        assert skipped["error"] == "RuntimeError: poison method"
        file_request(dispatcher, "fine")
        assert entered.wait(5)
        assert calls == ["poison", "fine"]
        release.set()
        assert became_true(lambda: scenario.commit_number == 4)
        assert last_committed(scenario).get("skipped") == UNCHANGED
        assert scenario.pending_requests() == 0
        assert scenario.trainer.pipeline.failed_requests == {}
        assert became_true(lambda: scenario.training_requests.get("poison").final)
    finally:
        release.set()
        dispatcher.close()


def last_committed(scenario):
    committed = scenario.commit_status.get("last_training_commit")
    return {} if committed is None else committed.get("metrics") or {}


class _FirstJobFails(StubTrainingComponent):
    """Fails the job of the first request and saves one checkpoint for every later job."""

    def train(self, job):
        if job.request_id == "one":
            raise RuntimeError("job failed")
        return super().train(job)


class SubmitRaisesForRequestOne(StubTrainingComponent):
    """Raises from ``submit`` for the job of the request ``one``; ``submit_texts`` lists the request ID of each
    submitted job, the failed one too."""

    def __init__(self, checkpoint_root):
        super().__init__(checkpoint_root)
        self.submit_texts = []

    def submit(self, job):
        self.submit_texts.append(job.request_id)
        if job.request_id == "one":
            raise RuntimeError("submit failed")
        super().submit(job)


@dataclass(frozen=True)
class _RequestJobRecipe(WeightTrainingRecipe):
    """A weight recipe whose pipeline takes requests, so each request is one training job."""

    def __post_init__(self) -> None:
        if self.pipeline_stages is None:
            object.__setattr__(self, "pipeline_stages", job_sized_stages(self.pipeline_spec()))
        super().__post_init__()

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(ThresholdSamples, ThresholdJobData)


def job_events(dispatcher):
    """The (request text, job event) of every committed row, oldest first."""
    rows = reversed(
        dispatcher.get_or_create_scenario("s").snapshot_queries.snapshot_rows(
            dispatcher.get_or_create_scenario("s").commit_number
        )
    )
    return [
        (metrics.get("training_request", {}).get("text"), metrics["training_job"]["event"])
        for row in rows
        if "training_job" in (metrics := row.get("metrics") or {})
    ]


def test_a_job_trainer_runs_each_request_as_a_job_and_a_failed_job_does_not_stop_the_queue(tmp_path, open_dispatcher):
    component, runtime = _FirstJobFails(tmp_path / "checkpoints"), StubInferenceRuntime()
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component, runtime))
    for receipt in ("a", "b"):
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={"response": {"training": {}}},
                agent_record_id=receipt,
            )
        )
        dispatcher.records.accept_record(report(receipt))
    file_request(dispatcher, "one", stored_samples_of(dispatcher, "a"))
    assert became_true(lambda: job_events(dispatcher)[:1] == [("one", "submitted")]), job_events(dispatcher)
    file_request(dispatcher, "two", stored_samples_of(dispatcher, "b"))
    expected = [
        ("one", "submitted"),
        (None, "failed"),
        ("two", "submitted"),
        (None, "checkpoint"),
        (None, "finished"),
    ]
    assert became_true(lambda: job_events(dispatcher) == expected), job_events(dispatcher)
    # Each job trains one request with the samples that it names.
    assert [
        (job.request_id, [source_record_id(sample) for sample in job.read_data().samples])
        for job in component.submitted
    ] == [("one", ["a"]), ("two", ["b"])]
    artifacts = dispatcher.get_or_create_scenario("s").snapshot_queries.snapshot_rows(
        dispatcher.get_or_create_scenario("s").commit_number
    )
    failed = next(
        row["metrics"] for row in artifacts if row.get("metrics", {}).get("training_job", {}).get("event") == "failed"
    )
    assert failed["training_job"]["error"] == "RuntimeError: job failed"
    # Only the second job saved a checkpoint, and its snapshot now serves.
    wait_for_serving(dispatcher, "s")
    scenario = dispatcher.get_or_create_scenario("s")
    assert runtime.served == "w2"
    assert scenario.served_artifact_id() == scenario.repository.resolve(scenario.current_snapshot()).artifact_id
    assert (scenario.repository.resolve(scenario.current_snapshot()).local_path / "model.txt").read_text() == "w2"
    assert scenario.trainer.pipeline.training_mode == "manual"
    assert scenario.pending_requests() == 0


def test_the_job_of_a_request_lists_the_requests_parameters_and_its_times(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component))
    dispatcher.records.accept_record(
        AgentRecord.create(
            scenario="s",
            request_type=RequestType.INFERENCE,
            payload={"response": {"training": {}}},
            agent_record_id="a",
        )
    )
    dispatcher.records.accept_record(report("a"))
    body = {
        "agent_record_id": "train-1",
        "text": "Prefer tests first",
        "session": "session-1",
        "artifact_id": "artifact-1",
        "parameters": {"learning_rate": 0.5},
        **select_set(dispatcher, "demo", stored_samples_of(dispatcher, "a")),
    }

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            from tests.support.polling import async_wait_for_value

            async def finished_job() -> dict[str, object] | None:
                listing = await (await client.get("/reef/scenarios/s/jobs")).json()
                if listing["jobs"] and listing["jobs"][0]["state"] == "finished":
                    return listing["jobs"][0]
                return None

            return await async_wait_for_value(
                finished_job,
                timeout_seconds=10.0,
                interval_seconds=0.05,
                message="the training job did not finish",
            )

    job = asyncio.run(run())
    # The recipe gives no job parameters, so the job's are the request's.
    assert job["parameters"] == {"learning_rate": 0.5}
    assert job["sources"] == [{"kind": "set", "name": "demo", "count": 1}]
    assert job["request"] == {"id": "train-1", "text": "Prefer tests first", "parameters": {"learning_rate": 0.5}}
    assert (job["sample_count"], job["sample_kind"]) == (1, "trajectory")
    assert job["created_at"] <= job["started_at"] <= job["ended_at"]
    assert job["experiment"] is None


def test_each_job_lists_the_artifact_that_it_started_from(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component))
    scenario = dispatcher.get_or_create_scenario("s")
    for receipt in ("a", "b", "c"):
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={"response": {"training": {}}},
                agent_record_id=receipt,
            )
        )
        dispatcher.records.accept_record(report(receipt))
    component_name = scenario.trainers[0].component

    def start():
        return scenario.artifact_status()[component_name]["training_start"]

    creation = start()

    def finished(count):
        return became_true(lambda: [event for _, event in job_events(dispatcher)].count("finished") == count)

    file_request(dispatcher, "one", stored_samples_of(dispatcher, "a"))
    assert finished(1)
    checkpoint = start()
    assert checkpoint != creation
    scenario.train_from(creation, component_name)
    file_request(dispatcher, "two", stored_samples_of(dispatcher, "b"))
    assert finished(2)
    third_start = start()
    file_request(dispatcher, "three", stored_samples_of(dispatcher, "c"))
    assert finished(3)

    # The first job starts at the creation artifact, the second where train-from set it, the third at the second's
    # checkpoint.
    assert [job.train_from_artifact_id for job in component.submitted] == [creation, creation, third_start]

    async def listing():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            return (await (await client.get("/reef/scenarios/s/jobs")).json())["jobs"]

    assert [job["train_from_artifact_id"] for job in asyncio.run(listing())] == [creation, creation, third_start]


def test_a_request_that_names_train_from_starts_its_job_there_and_leaves_the_training_start(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component))
    scenario = dispatcher.get_or_create_scenario("s")
    for receipt in ("a", "b", "c"):
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={"response": {"training": {}}},
                agent_record_id=receipt,
            )
        )
        dispatcher.records.accept_record(report(receipt))
    component_name = scenario.trainers[0].component

    def training_start():
        return scenario.artifact_status()[component_name]["training_start"]

    def finished(count):
        return became_true(lambda: [event for _, event in job_events(dispatcher)].count("finished") == count)

    creation = training_start()
    file_request(dispatcher, "one", stored_samples_of(dispatcher, "a"))
    assert finished(1)
    checkpoint = training_start()
    assert checkpoint != creation

    async def file_with_train_from(receipt, sample_receipt, train_from):
        body = {
            **train_body(receipt),
            **select_set(dispatcher, receipt, stored_samples_of(dispatcher, sample_receipt)),
            "train_from": train_from,
        }
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            return response.status, await response.text()

    status, text = asyncio.run(file_with_train_from("missing", "b", "no-such-artifact"))
    assert status == 400 and "train_from names no artifact of the scenario" in text
    status, text = asyncio.run(file_with_train_from("two", "b", creation))
    assert status == 200, text
    assert finished(2)

    # The job starts from what the component imported of the named artifact, not from the first job's checkpoint.
    first, second = component.submitted
    # The training service imported the artifact for the job's check and again for the job: one start.
    [imported] = set(component.imported)
    assert (second.start, second.train_from_artifact_id) == (str(imported), creation)
    assert second.start != JobLoopState.from_dict(scenario.trainer.state).start
    # Its checkpoint names the start: the training start stays, and the new artifact's parent is the named artifact.
    [record] = [record for record in scenario.store.history() if record.train_from is not None]
    assert (record.train_from, record.checkpoint, record.sets_training_start) == (creation, True, False)
    assert training_start() == checkpoint
    newest = dispatcher.list_artifacts("s")[0]
    assert newest["parent_artifact_id"] == creation
    # The next request names no start, so its job continues the training start: the first job's checkpoint.
    file_request(dispatcher, "three", stored_samples_of(dispatcher, "c"))
    assert finished(3)
    third = component.submitted[2]
    assert third.train_from_artifact_id == checkpoint and third.start not in (first.start, second.start)
    assert dispatcher.list_artifacts("s")[0]["parent_artifact_id"] == checkpoint


def test_a_request_whose_start_the_component_refuses_fails_and_the_next_request_trains(
    tmp_path, open_dispatcher, monkeypatch
):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component))
    scenario = dispatcher.get_or_create_scenario("s")
    for receipt in ("a", "b"):
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={"response": {"training": {}}},
                agent_record_id=receipt,
            )
        )
        dispatcher.records.accept_record(report(receipt))
    creation = scenario.artifact_status()[scenario.trainers[0].component]["training_start"]

    def refuse(artifact_dir):
        raise ValueError("these weights do not load")

    monkeypatch.setattr(component, "import_start", refuse)
    refused = {
        **train_body("one"),
        **select_set(dispatcher, "one", stored_samples_of(dispatcher, "a")),
        "train_from": creation,
    }
    dispatcher.records.accept_request("s", refused, request_id="one")
    file_request(dispatcher, "two", stored_samples_of(dispatcher, "b"))

    # The refused request ends with a skip row and no job; the request after it trains. The failed step reloads
    # the scenario, so the rows are read once the second job ran.
    assert became_true(lambda: [job.request_id for job in component.submitted] == ["two"])
    assert became_true(lambda: dispatcher.get_or_create_scenario("s").pending_requests() == 0)
    skipped = committed_row(dispatcher, "one")
    assert skipped["skipped"] == "request failed" and "these weights do not load" in skipped["error"]


class GatedManager(TrainingManager):
    """Trains every untrained sample in one job once ``open`` is set and no request or job waits."""

    def __init__(self) -> None:
        self.open = threading.Event()

    def actions(self, view):
        if not self.open.is_set() or not view.untrained_samples or view.waiting_requests or view.jobs:
            return ()
        return (Train((TrainingSource("set", "manager"),), "train what waits"),)


def managed_dispatcher(tmp_path, component, manager, **options):
    """A dispatcher whose scenarios train in ``auto`` mode, one job for each sample by Reef's own rule, under
    ``manager``; with two reported records of scenario "s", which its active artifact answered, stored as samples."""
    recipe = _RequestJobRecipe(training_mode="auto")
    dispatcher = harness_dispatcher(tmp_path, recipe, live_objects(component), training_manager=manager, **options)
    answered_by = dispatcher.get_or_create_scenario("s").serving_artifact_id()
    for receipt in ("a", "b"):
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={"response": {"training": {}}},
                agent_record_id=receipt,
                artifact_id=answered_by,
            )
        )
        dispatcher.records.accept_record(report(receipt))
    return dispatcher


def test_a_training_manager_decides_the_jobs_of_a_scenario_in_auto_mode(tmp_path):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    manager = GatedManager()
    dispatcher = managed_dispatcher(tmp_path, component, manager)
    try:
        scenario = dispatcher.get_or_create_scenario("s")
        samples = stored_samples_of(dispatcher, "a", "b")
        # Reef starts no job by its own rule, although the samples of a job wait: one sample, the stage's job size.
        # The selection serves once the serving worker took it, on another thread, so the wait covers both.
        assert became_true(
            lambda: (
                [(view.untrained_samples, view.selection_serves) for view in dispatcher.manager.manager_views()]
                == [(samples[:1], True)]
            )
        )
        [view] = dispatcher.manager.manager_views()
        assert (view.scenario, view.job_samples, view.selection_serves, view.jobs) == ("s", 1, True, ())
        assert view.training_start is not None and component.submitted == []

        select_set(dispatcher, "manager", samples[:1])
        manager.open.set()
        assert became_true(lambda: [event for _, event in job_events(dispatcher)].count("finished") >= 1)
        first = component.submitted[0]
        assert first.request_id.startswith(MANAGER_REQUEST_PREFIX) and first.sample_count == 1
        requests = [(record.metrics or {}).get("training_request") for record in scenario.store.history()]
        assert {request["session"] for request in requests if request} == {MANAGER_SESSION}
        # The trained sample no longer waits.
        assert became_true(lambda: samples[0] not in dispatcher.manager.manager_views()[0].untrained_samples)
    finally:
        dispatcher.close()


def test_reef_runs_a_managers_actions_and_drops_a_request_above_its_job_limit(tmp_path):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    # The cycles are held, so a filed request stays queued.
    dispatcher = managed_dispatcher(tmp_path, component, GatedManager(), hold_local_cycles=True)
    try:
        scenario = dispatcher.get_or_create_scenario("s")
        samples = stored_samples_of(dispatcher, "a", "b")
        assert became_true(
            lambda: [view.untrained_samples for view in dispatcher.manager.manager_views()] == [samples[:1]]
        )
        [view] = dispatcher.manager.manager_views()
        select_set(dispatcher, "first", samples[:1])
        select_set(dispatcher, "second", samples[1:])
        dispatcher.manager.run_manager_action(view, Train((TrainingSource("set", "first"),), "first"), job_limit=1)
        dispatcher.manager.run_manager_action(view, Train((TrainingSource("set", "second"),), "second"), job_limit=1)
        assert [request.text for request in scenario.training_requests.queued()] == ["first"]
        dispatcher.manager.run_manager_action(
            view, Train((TrainingSource("set", "second"),), "second", train_from=view.training_start), job_limit=2
        )
        second = scenario.training_requests.queued()[1]
        assert (second.text, second.train_from) == ("second", view.training_start)
        [view] = dispatcher.manager.manager_views()
        assert view.waiting_requests == 2

        step = scenario.commit_number
        dispatcher.manager.run_manager_action(view, TrainFrom(view.training_start), job_limit=1)
        assert scenario.store.history()[-1].operation == "train_from" and scenario.commit_number == step + 1
        with pytest.raises(ArtifactNotFoundError):
            dispatcher.manager.run_manager_action(view, TrainFrom("no-such-artifact"), job_limit=1)
    finally:
        dispatcher.close()


def test_a_running_jobs_step_takes_no_commit_lock(tmp_path, open_dispatcher, monkeypatch):
    """A poll of a running job can wait on the training service, so an activation does not wait for the poll. The
    step ends without the commit lock while the running job leaves no room for the next one."""
    component = SubmitRaisesForRequestOne(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component))
    scenario = dispatcher.get_or_create_scenario("s")
    trainer = scenario.trainers[0].trainer
    polled = threading.Event()

    def poll():
        polled.set()

    monkeypatch.setattr(trainer.jobs, "poll_jobs", poll)
    monkeypatch.setattr(trainer, "job_slot_free", lambda: False)
    with scenario._committer.lock:
        step = threading.Thread(target=scenario.next_commit, daemon=True)
        step.start()
        step.join(10)
        assert polled.is_set() and not step.is_alive(), "the step waited for the commit lock"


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
    assert trainer.jobs.advance_job() is None
    file(training_requests, "one", sample_ids_of(trainer.pipeline, "a"))
    with pytest.raises(RuntimeError, match="submit failed"):
        make_samples(trainer)
        trainer.jobs.advance_job()
    # What the dispatcher does when a request's step raises.
    assert trainer.fail_pending_request("RuntimeError: submit failed")
    make_samples(trainer)
    result = trainer.jobs.advance_job()
    assert result.metrics["skipped"] == "request failed"
    assert result.metrics["error"] == "RuntimeError: submit failed"
    prepared = trainer.jobs.prepare_commit(result)
    # The skip consumes the request and the records whose sample is stored; it trains no sample.
    assert prepared.consumed_ids == frozenset({"one", "a", "report-a"})
    trainer.jobs.settle_commit(prepared)
    # The skipped request trained no sample, so the next request can name it.
    file(training_requests, "two", sample_ids_of(trainer.pipeline, "a"))
    make_samples(trainer)
    assert trainer.jobs.advance_job() is not None
    assert component.submit_texts == ["one", "two"]
    assert [source_record_id(sample) for sample in component.submitted[-1].read_data().samples] == ["a"]
    trainer.close()


def test_a_request_runs_past_the_step_budget_and_the_failure_streak(tmp_path, records, training_requests):
    seen = []

    def method(workspace, services):
        seen.append(asked(workspace)[0])

    recipe, live = recipe_in("manual", tmp_path, method, max_steps=1)
    head = ArtifactTextFiles("base", dict(recipe.seed.files))
    trainer = recipe_trainer(recipe, live, records)
    file(training_requests, "one")
    file(training_requests, "two")
    rows = []
    for _ in range(2):
        make_samples(trainer)
        result = drive_trainer_job(trainer)
        assert result is not None
        rows.append(result.metrics)
    assert seen == ["one", "two"]
    assert [row["training_request"]["text"] for row in rows] == ["one", "two"]
    assert [row["skipped"] for row in rows] == [UNCHANGED, UNCHANGED]
    make_samples(trainer)
    assert trainer.jobs.advance_job() is None

    # An automatic step past the budget skips; the two requests above ran past it.
    backend = job_backend(trainer)
    automatic = backend.prepare_job(JobData("auto", ()), HarnessState().to_json(), 5, head=head)
    assert automatic.metrics["skipped"] == "step budget of 1 exhausted"
    assert seen == ["one", "two"]
    trainer.close()

    (tmp_path / "streak").mkdir()
    trainer = recipe_trainer(*recipe_in("manual", tmp_path / "streak", method, max_failure_streak=1), records)
    backend = job_backend(trainer)
    state = HarnessState(failure_streak=1).to_json()
    automatic = backend.prepare_job(JobData("auto", ()), state, 0, head=head)
    assert automatic.metrics["skipped"] == "failure streak of 1 rejections"
    request = TrainingRequest("Follow the request", "session", "r", "request-id")
    answered = backend.prepare_job(JobData("request-id", (), request=request), state, 0, head=head)
    assert answered.metrics["skipped"] == UNCHANGED and seen[-1] == "Follow the request"
    trainer.close()


@pytest.mark.parametrize("processor", [reports_pipeline, records_pipeline])
def test_manual_traffic_is_available_to_auto_without_a_replay(records, build, processor):
    backend = RecordingComponent()
    trainer = build(backend, processor, mode="manual", job_samples=2)
    for receipt in ("a", "b"):
        records.append(inference(receipt))
        if processor is reports_pipeline:
            records.append(
                AgentRecord.create(
                    scenario="s",
                    request_type=RequestType.REPORT,
                    payload={"score": 0, "references": [receipt]},
                )
            )
    make_samples(trainer)
    assert trainer.jobs.advance_job() is None
    original = trainer.pipeline
    offset = trainer.data_offset
    trainer.set_training_mode("auto")
    make_samples(trainer)
    assert trainer.jobs.advance_job() is not None
    assert trainer.pipeline is original
    assert trainer.data_offset == offset
    assert [source_record_id(sample) for sample in backend.batches[-1].samples] == ["a", "b"]


def test_hybrid_and_other_unknown_modes_are_refused(tmp_path):
    recipe, _ = harness_recipe(tmp_path, lambda workspace, services: None)
    pipeline = reports_pipeline(PipelineContext("s"))
    for mode in ("hybrid", "either"):
        with pytest.raises(ValueError, match="training_mode must be 'auto' or 'manual'"):
            replace(recipe, training_mode=mode)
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
    assert trainer.jobs.advance_job() is None
    file(training_requests, "alone")
    make_samples(trainer)
    result = trainer.jobs.advance_job()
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
    assert trainer.jobs.advance_job() is None
    assert trainer.pipeline.training_mode == "manual"


def test_manual_runs_two_queued_requests_oldest_first_one_per_step():
    processor = reports_pipeline(PipelineContext("s", training_mode="manual"))
    processor.queue_requests([request("first"), request("second")])
    assert len(processor.training_requests) == 2
    assert processor.ready(1)
    batch = processor.build_job_data(1)
    assert batch.data_id == "s:request:first"
    assert batch.request.id == "first"
    assert processor.build_job_data(1) is batch
    assert processor.acknowledge(batch.data_id) == frozenset({"first"})
    assert processor.build_job_data(1).request.id == "second"
    assert processor.acknowledge("s:request:second") == frozenset({"second"})
    assert not processor.ready(1)
    processor.close()


def test_manual_gives_each_request_the_failures_that_it_names(records, build, training_requests):
    backend = RecordingComponent()
    trainer = build(backend, reports_pipeline, job_samples=2)

    def step():
        make_samples(trainer)
        result = trainer.jobs.advance_job()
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
        assert processor.buffer_size == 1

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
        assert processor.stage.ready_units == {}
        retention = processor.stage.releasable_record_ids()
        assert {f"inf-{i}" for i in range(20)} | {f"rep-{i}" for i in range(20)} <= retention
        assert not [record for record in caplog.records if record.name == "reef.control.trainers.pipeline"]
        if mode == "manual":
            # The client chooses the oldest sample for each request.
            processor.queue_requests([request("do-it", sample_ids_of(processor, "inf-0"))])
        reserved = processor.build_job_data(1)
        # A stage that builds job data in batches writes the rows and keeps none, so read what the job trains.
        directory = processor.job_data.directory
        rows = reserved.samples if directory is None else directory.read().samples
        fail(20)
        fail(21)
        # The handed-out job data keeps the oldest sample; the other samples wait for later jobs.
        assert [source_record_id(sample) for sample in rows] == ["inf-0"]
        request_ids = {"do-it"} if mode == "manual" else set()
        assert processor.acknowledge(reserved.data_id) == frozenset({"sample:s.rep-0:0", *request_ids})
        if mode == "manual":
            processor.queue_requests([request("again", sample_ids_of(processor, "inf-1"))])
        following = processor.build_job_data(1)
        next_directory = processor.job_data.directory
        next_rows = following.samples if next_directory is None else next_directory.read().samples
        assert [source_record_id(sample) for sample in next_rows] == ["inf-1"]
        assert len(processor.held) == (0 if mode == "manual" else 21)


def test_manual_collects_the_failures_each_request_step_carries(tmp_path, open_dispatcher):
    calls = []

    def method(workspace, services):
        calls.append(asked(workspace))

    recipe, live = recipe_in("manual", tmp_path, method, job_samples=2, evaluation={"collect_failures": True})
    dispatcher = open_dispatcher(recipe, live)

    def evaluation_rows():
        """Each step's traces, its evaluation's task count (the seed task and the collected ones) and whether it
        answered a request, newest first."""
        rows = catalog(dispatcher.get_or_create_scenario("s"))
        return [
            (metrics["traces"], metrics["evaluation_task_count"], "training_request" in metrics)
            for row in rows
            if (metrics := row.get("metrics"))
        ]

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            # The request names one failure, fewer than the batch size; its step takes it and collects it.
            dispatcher.records.accept_record(inference("fails-1"))
            dispatcher.records.accept_record(report("fails-1"))
            samples = await asyncio.to_thread(stored_samples_of, dispatcher, "fails-1")
            body = {"agent_record_id": "ask-1", **select_set(dispatcher, "fails1", samples), **train_body("do it")}
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            assert await asyncio.to_thread(became_true, lambda: len(evaluation_rows()) == 1)
            assert calls == [("do it", ("fails-1",))]
            assert evaluation_rows() == [(1, 2, True)]
            # The next request step takes the two failures that it names and grows the evaluation on top of the
            # collected one.
            for receipt in ("fails-2", "fails-3"):
                dispatcher.records.accept_record(inference(receipt))
                dispatcher.records.accept_record(report(receipt))
            samples = await asyncio.to_thread(stored_samples_of, dispatcher, "fails-2", "fails-3")
            body = {"agent_record_id": "ask-2", **select_set(dispatcher, "fails2", samples), **train_body("again")}
            response = await client.post("/reef/train", headers={"x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            assert await asyncio.to_thread(became_true, lambda: len(evaluation_rows()) == 2)
            # Newest first: the second request step's row, then the first one's.
            assert evaluation_rows() == [(2, 4, True), (1, 2, True)]
            assert calls[1] == ("again", ("fails-2", "fails-3"))

    asyncio.run(run())


class _FirstJobWaits(StubTrainingComponent):
    """Holds the job of the request ``one`` until ``release`` is set."""

    def __init__(self, checkpoint_root):
        super().__init__(checkpoint_root)
        self.started, self.release = Event(), Event()

    def train(self, job):
        if job.request_id == "one":
            self.started.set()
            assert self.release.wait(10)
        return super().train(job)


def test_a_client_cancels_a_queued_request_and_the_job_of_a_request(tmp_path, open_dispatcher):
    component = _FirstJobWaits(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component))
    for receipt in ("a", "b", "c"):
        dispatcher.records.accept_record(
            AgentRecord.create(
                scenario="s",
                request_type=RequestType.INFERENCE,
                payload={"response": {"training": {}}},
                agent_record_id=receipt,
            )
        )
        dispatcher.records.accept_record(report(receipt))
    file_request(dispatcher, "one", stored_samples_of(dispatcher, "a"))
    assert component.started.wait(10)
    file_request(dispatcher, "two", stored_samples_of(dispatcher, "b"))
    file_request(dispatcher, "three", stored_samples_of(dispatcher, "c"))

    async def cancel(request_id):
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post(f"/reef/scenarios/s/requests/{request_id}/cancel")
            return response.status, await response.json() if response.status == 200 else None

    try:
        # A queued request fails, and has no job.
        assert asyncio.run(cancel("two")) == (200, {"scenario": "s", "request_id": "two", "queued": True, "job": None})
        # The job of a request that a commit consumed is cancelled.
        status, body = asyncio.run(cancel("one"))
        assert (status, body["queued"]) == (200, False)
        assert (body["job"]["state"], body["job"]["error"]) == ("failed", "cancelled by request")
        assert asyncio.run(cancel("missing"))[0] == 404
    finally:
        component.release.set()
    assert became_true(lambda: committed_skip(dispatcher, "two") == "request failed"), job_events(dispatcher)
    assert committed_row(dispatcher, "two")["error"] == "cancelled by request"
    # The queue moves on to the next request, and the cancelled one never got a job.
    assert became_true(lambda: ("three", "submitted") in job_events(dispatcher)), job_events(dispatcher)
    assert became_true(lambda: dispatcher.get_or_create_scenario("s").pending_requests() == 0)
    assert became_true(
        lambda: [job.request_id for job in component.submitted] == ["one", "three"]
    ), component.submitted
    # A second cancel changes nothing.
    assert asyncio.run(cancel("two")) == (200, {"scenario": "s", "request_id": "two", "queued": False, "job": None})


def test_a_training_request_that_a_recipe_asks_for_is_filed_once_and_trains(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(_RequestJobRecipe(training_mode="manual"), live_objects(component))
    scenario = dispatcher.get_or_create_scenario("s")
    dispatcher.records.accept_record(
        AgentRecord.create(
            scenario="s",
            request_type=RequestType.INFERENCE,
            payload={"response": {"training": {}}},
            agent_record_id="a",
        )
    )
    dispatcher.records.accept_record(report("a"))
    calls = RecipeCalls()
    runner = RecipeCallRunner(dispatcher, calls, ArtifactEvaluations(dispatcher))
    trainer = scenario.trainer.pipeline.store.trainer
    samples = dispatcher.storage.sample_store("s", scenario.store)
    ids = list(stored_samples_of(dispatcher, "a"))
    samples.data.update(samples.owner, ids, {"trajectory_sets": ["round-data"]})
    body = {"text": "round 1", "session": "", "artifact_id": "", "sets": [{"name": "round-data", "scenario": "s"}]}
    with pytest.raises(ValueError, match="select training data with sets"):
        RequestTraining("bad", {**body, "samples": ["t1"]})
    call = RecipeCall("s", trainer, RequestTraining("round-1", body))
    ends: list[tuple[str | None, str | None]] = []
    pipeline = scenario.trainer.pipeline
    give_end = pipeline.job_ended

    def keep_end(outcome, request_id=None, artifact_id=None):
        ends.append((request_id, artifact_id))
        give_end(outcome, request_id, artifact_id)

    pipeline.job_ended = keep_end

    runner.make(call)
    runner.make(call)
    accepted = CallFinished("round-1", result={"request_id": call.key, "samples": len(ids)})
    assert calls.take("s", trainer) == [accepted, accepted], "the same call again gets the answer of the first"
    assert became_true(lambda: [job.request_id for job in component.submitted] == [call.key])

    # The recipe gets the job's end with the request that the job answered and the artifact that it made.
    assert became_true(lambda: bool(ends))
    assert ends == [(call.key, dispatcher.list_artifacts("s")[0]["artifact_id"])]
    [job] = scenario_jobs(dispatcher.queue, "s")
    assert job["request"]["id"] == call.key
    assert job["sources"] == [{"kind": "set", "name": "round-data", "scenario": "s", "count": 1}]

    runner.make(RecipeCall("s", trainer, RequestTraining("round-2", {**body, "train_from": "no-such-artifact"})))
    [refused] = calls.take("s", trainer)
    assert refused.call_id == "round-2" and "train_from names no artifact of the scenario" in refused.error
    runner.make(RecipeCall("none", trainer, RequestTraining("round-3", body)))
    [unknown] = calls.take("none", trainer)
    assert "unknown scenario" in unknown.error


def test_replaying_a_training_call_reuses_an_old_request_only_in_its_scenario(tmp_path):
    recipe, live = recipe_in("manual", tmp_path, lambda workspace, services: None)
    with closing(harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)) as dispatcher:
        first = dispatcher.get_or_create_scenario("first")
        second = dispatcher.get_or_create_scenario("second")
        calls = RecipeCalls()
        runner = RecipeCallRunner(dispatcher, calls, ArtifactEvaluations(dispatcher))
        decision = RequestTraining("step-0-0", train_body("train"))
        old_id = "recipe:0::step-0-0"
        dispatcher.records.accept_request(first.name, decision.request, request_id=old_id)

        for scenario in (first, second):
            call = RecipeCall(scenario.name, "", decision)
            runner.make(call)
            runner.make(call)
            request_id = old_id if scenario is first else call.key
            accepted = CallFinished(decision.call_id, result={"request_id": request_id, "samples": 0})
            assert calls.take(scenario.name, "") == [accepted, accepted]
            assert [queued.id for queued in scenario.training_requests.queued()] == [request_id]
            expired = RecipeCall(scenario.name, "", RequestTraining(decision.call_id, decision.request, deadline=0))
            runner.make(expired)
            runner.make(expired)
            assert scenario.training_requests.failures() == {request_id: "cancelled by request"}
            assert not calls.take(scenario.name, "")


@pytest.mark.integration
@pytest.mark.parametrize("case", ["late_ack", "reload", "reject", "cancel"])
@pytest.mark.parametrize("named", [False, True], ids=["directed", "named"])
def test_a_procedure_observes_the_end_of_a_training_request_once(tmp_path, case, named):
    def method(workspace, services):
        # The harness scorer gives one point for the marker. Without it both trees score zero.
        rules = "other rules\n" if case == "reject" else "marker rules\n"
        workspace.write_tree(workspace.tree().apply(TreePatch(changed_rules(rules))))
        workspace.write_output("changed rules", {})

    recipe, live = recipe_in("manual", tmp_path, method, evaluation={"policy": "compare", "statistic": "mean"})
    step = {"kind": "train", "request": train_body("train")}
    if named:
        program = {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe.program:Sequence.run",
            "config": {"steps": [step]},
        }
        settings = {"recipes": {"fit": program}, "run_policy": {"kinds": ["train"], "live_training": True}}
        command, arguments, key = "run", {"name": "fit", "request_id": "one"}, "recipe_runs"
    else:
        procedure = {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe.directed:Directed.run",
            "config": {"max_steps": 2},
        }
        settings = {"procedure": procedure}
        command, arguments, key = "step", step, "procedure"
    stages = PipelineSettings.from_setting(settings, spec=recipe.pipeline_spec(), environ={})
    recipe, live = rebuilt_recipe(recipe, live, pipeline_stages=stages)
    calls = RecipeCalls()
    dispatcher = harness_dispatcher(tmp_path, recipe, replace(live, recipe_calls=calls), hold_local_cycles=True)
    with closing(without_samples_worker(dispatcher)):
        scenario = dispatcher.get_or_create_scenario("s")
        pipeline = scenario.trainer.pipeline
        produce_samples(scenario)
        dispatcher.commands.give_recipe_command("s", command, arguments)
        call = calls.submitted.get_nowait()
        RecipeCallRunner(dispatcher, calls, ArtifactEvaluations(dispatcher)).make(call)
        # For late_ack the pipeline reads the request ID only after the job ends.
        if case != "late_ack":
            produce_samples(scenario)
        assert pipeline.read_state(key)["request_id"] == (None if case == "late_ack" else call.key)
        if case == "cancel":
            cancelled = dispatcher.records.cancel_request("s", call.key)
            assert cancelled.queued and cancelled.job is None
            scenario.commit(scenario.next_commit())
        else:
            drive_job(scenario)

        if case == "reload":
            # The new pipeline starts with the acknowledged step and sees no new commits.
            scenario = dispatcher.registry.reload("s")
            assert scenario.trainer.pipeline is not pipeline
            pipeline = scenario.trainer.pipeline
        produce_samples(scenario)
        state = pipeline.read_state(key)
        produce_samples(scenario)
        assert pipeline.read_state(key) == state and calls.submitted.empty()
        [entry] = state["procedure"]["runs" if named else "steps"]
        if case == "cancel":
            assert state["status"] == "paused" and "cancelled by request" in state["reason"]
            assert job_events(dispatcher) == []
            return
        if named and case == "reject":
            assert state["status"] == "paused" and "made no artifact" in state["reason"]
            return
        assert state["status"] == "waiting"
        result = entry["result"]
        assert result["request_id"] == call.key and result["job_id"]
        assert job_events(dispatcher).count(("train", "submitted")) == 1
        if case == "reject":
            assert result["artifact_id"] is None and result["outcome"] == "rejected"
            assert "0.0000 against 0.0000" in result["reason"]
        else:
            assert result["artifact_id"] == dispatcher.list_artifacts("s")[0]["artifact_id"]


@pytest.mark.integration
def test_early_stop_of_an_accepted_request_waits_for_the_cancel_commit(tmp_path):
    recipe, live = recipe_in("manual", tmp_path, lambda workspace, services: None)
    settings = {
        "recipes": {
            "fit": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "tests.support.run_programs:Experiment.run",
                "config": {"max_steps": 3},
            }
        },
        "run_policy": {"kinds": ["train"], "live_training": True},
    }
    stages = PipelineSettings.from_setting(settings, spec=recipe.pipeline_spec(), environ={})
    recipe, live = rebuilt_recipe(recipe, live, pipeline_stages=stages)
    calls = RecipeCalls()
    dispatcher = harness_dispatcher(tmp_path, recipe, replace(live, recipe_calls=calls), hold_local_cycles=True)
    with closing(without_samples_worker(dispatcher)):
        scenario = dispatcher.get_or_create_scenario("s")
        runner = RecipeCallRunner(dispatcher, calls, ArtifactEvaluations(dispatcher))
        produce_samples(scenario)
        dispatcher.commands.give_recipe_command("s", "run", {"name": "fit", "request_id": "one"})
        dispatcher.commands.give_recipe_command("s", "step", {"kind": "train", "request": train_body("train")})
        call = calls.submitted.get_nowait()
        runner.make(call)
        produce_samples(scenario)
        state = scenario.trainer.pipeline.recipe.status()["procedure"]
        args = {
            "expected_run_id": state["procedure"]["active_run_id"],
            "expected_step": state["number"],
            "expected_attempt": 0,
            "reason": "Insufficient data.",
        }
        dispatcher.commands.give_recipe_command("s", "early_stop", args)
        cancel = calls.submitted.get_nowait()
        runner.make(cancel)
        runner.make(cancel)
        assert scenario.trainer.pipeline.recipe.status()["procedure"]["status"] == "running"
        scenario.commit(scenario.next_commit())
        produce_samples(scenario)
        state = scenario.trainer.pipeline.recipe.status()["procedure"]
        assert state["status"] == "waiting" and not job_events(dispatcher)
        assert state["procedure"]["steps"][0]["result"] == {
            "outcome": "early_stopped",
            "request_id": call.key,
            "reason": args["reason"],
        }
