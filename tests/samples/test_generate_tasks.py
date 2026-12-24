"""``generate_tasks`` items: control's generated-task stage queues each round and each delivery of results, the
samples service runs them with the generator that it builds from the item's config, and the stage takes in the
published train tasks from the task store."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

import pytest
from tests.control.recipe.support import CommittingPipeline, handed_out_names, job_data_stage, train_job
from tests.support.coordination import memory_coordination
from tests.support.samples import sample_store
from tests.support.task_service_stubs import task_for

from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.core.plugins import class_reference
from reef.core.tasks.harbor import HarborTask
from reef.core.work.samples import (
    GENERATE_TASKS_KIND,
    GENERATE_TASKS_KIND_CONTRACT,
    RECORD_SELECTION_KIND,
    SAMPLES_QUEUE,
    GeneratedTasks,
    TaskWork,
    selection_triggers,
)
from reef.protocol.base import MessageError
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TaskSample
from reef.protocol.samples.generator import TaskGenerationRequest
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    DELIVERY_RECEIPT,
    DeliveryJob,
    DeliveryOutcome,
    GenerationJob,
    GenerationOutcome,
    generation_receipt,
    job_from_json,
    job_to_json,
    outcome_from_json,
    outcome_to_json,
)
from reef.samples.generated_tasks.generator import (
    GeneratedTaskResult,
    GeneratorState,
    TaskGenerator,
    TaskValidationResult,
)
from reef.samples.generated_tasks.samples import GeneratedTaskSamples, GeneratedTaskStage
from reef.samples.service.generating import QueuedGenerations, TaskGeneration
from reef.samples.service.making import SampleSources, ScenarioStores, StoredSampleSources
from reef.samples.service.worker import SamplesWorker
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.jobs.base import JobsSettings

pytestmark = pytest.mark.unit


class CountedGenerator(TaskGenerator):
    """Makes ``count`` valid tasks of each generation, and notes each generation whose results it took."""

    delivered: list[int] = []

    def __init__(self, count: int) -> None:
        self.count = count

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, scenario: str, environ: Mapping[str, str], state: GeneratorState
    ) -> Self:
        return cls(int(config.get("count", 1)))

    async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
        number = request.generation
        return tuple(
            task_for(f"harbor-{number:05d}-{index:03d}", f"designer-{index}", 9000 + 10 * number + index)
            for index in range(self.count)
        )

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        return TaskValidationResult(())

    async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
        CountedGenerator.delivered.append(generation)


CONFIG = {
    "rounds": 1,
    "description": "shell tasks",
    "generator_url": "http://127.0.0.1:1",
    "generator": {"module": f"{__name__}:CountedGenerator", "config": {"count": 2}},
}


class WithoutSampleStore(SampleSources):
    """The stores of each scenario without a sample store, as a Cell's samples service opens them."""

    def __init__(self, sources: SampleSources) -> None:
        self.sources = sources

    @contextmanager
    def opened(self, scenario: str) -> Iterator[ScenarioStores]:
        with self.sources.opened(scenario) as stores:
            yield ScenarioStores(stores.records, stores.tasks, None)


def queued_rounds(
    tmp_path: Path,
    config: Mapping[str, Any] = CONFIG,
    *,
    sample_store_in_service: bool = True,
    generator: Mapping[str, Any] | None = None,
) -> tuple:
    """A generated-task pipeline of scenario ``tasks`` whose stage queues its jobs, the queue, and a samples worker
    that runs them on the same storage. ``generator`` replaces the generator of the settings that the items carry."""
    storage = SQLiteScenarioStorage(tmp_path / "records")
    session = storage.open("tasks")
    samples = sample_store(storage, "tasks", session)
    trainer_samples = samples.for_trainer("")
    context = PipelineContext("tasks", task_reads=session.tasks, sample_listing=trainer_samples.store)
    generated = GeneratedTaskSamples.from_config(CONFIG, context=context, environ={})
    pipeline = CommittingPipeline(
        context,
        session,
        samples=generated,
        jobs=job_data_stage(JobsSettings(buffer_size=2), context),
        stores=PipelineStores(session.tasks, trainer_samples),
    )
    stage = pipeline.classic_recipe.stage
    assert isinstance(stage, GeneratedTaskStage)
    queue = memory_coordination().work_queue
    pipeline.use_generations(
        QueuedGenerations(
            queue,
            "tasks",
            component="weights",
            trainer="",
            samples_class=class_reference(type(generated)),
            samples_config=config,
            report_type=None,
            generation=(
                generated.generation_settings()
                if generator is None
                else replace(generated.generation_settings(), generator=generator)
            ),
            task_store=stage.task_store,
        )
    )
    sources: SampleSources = StoredSampleSources(storage)
    if not sample_store_in_service:
        sources = WithoutSampleStore(sources)
    worker = SamplesWorker(queue, None, worker_id="task-generation", generation=TaskGeneration(sources, {}))
    return pipeline, queue, worker


def generate_items(queue) -> list:
    return list(queue.items(SAMPLES_QUEUE, scenario="tasks", kind=GENERATE_TASKS_KIND))


@pytest.mark.parametrize("sample_store_in_service", [True, False])
def test_a_round_runs_in_the_samples_service_and_its_tasks_train_from_the_task_store(
    tmp_path: Path, sample_store_in_service: bool
) -> None:
    CountedGenerator.delivered.clear()
    pipeline, queue, worker = queued_rounds(tmp_path, sample_store_in_service=sample_store_in_service)

    pipeline.ready(1)
    (item,) = generate_items(queue)
    work = GENERATE_TASKS_KIND_CONTRACT.payload_of(item)
    assert (work.generation, item.serial_key) == (0, "generate_tasks:tasks:weights")
    # A delivery that the stage asks for while the round runs waits for it.
    pipeline.classic_recipe.stage.deliver_later()
    assert len(generate_items(queue)) == 1
    assert not pipeline.ready(1), "the stage made nothing itself"

    assert worker.run_once() is True
    (selection,) = queue.items(SAMPLES_QUEUE, scenario="tasks", kind=RECORD_SELECTION_KIND)
    assert [trigger["name"] for trigger in selection_triggers(selection)] == ["made"]
    pipeline.ready(1)

    assert sorted(handed_out_names(pipeline)) == ["harbor-00000-000", "harbor-00000-001"]
    # The job's end saves the results and asks for a delivery, which the next item makes.
    train_job(pipeline)
    pipeline.ready(1)
    delivery = [item for item in generate_items(queue) if not item.final]
    assert [GENERATE_TASKS_KIND_CONTRACT.payload_of(item).generation for item in delivery] == [None]
    assert worker.run_once() is True
    assert CountedGenerator.delivered == [0]
    pipeline.close()


def test_a_round_whose_item_fails_for_good_is_tried_again(tmp_path: Path) -> None:
    # The samples service builds the runner from settings that name no generator class: the item fails for good.
    pipeline, queue, worker = queued_rounds(tmp_path, generator={"module": "tests.no_such_module:Generator"})
    pipeline.ready(1)
    assert worker.run_once() is True
    (item,) = generate_items(queue)
    assert item.state == "failed"

    pipeline.ready(1)

    stage = pipeline.classic_recipe.stage
    assert isinstance(stage, GeneratedTaskStage)
    assert stage.running_round is None and "did not finish" in stage.last_error
    assert handed_out_names(pipeline) == []
    assert stage.completed_rounds == 0, "a round whose job did not run uses up no round"
    pipeline.close()


@pytest.mark.parametrize(
    "build",
    [
        lambda: TaskWork("weights", "harness", "m:C", {}, None, 0),
        lambda: TaskWork("weights", "", "m:C", {}, None, -1),
        lambda: TaskWork("weights", "", "m:C", {}, None, None, ("r1",)),
        lambda: TaskWork("weights", "", "m:C", {}, None, 0, ("r1", "r1")),
        lambda: GeneratedTasks(None, False, "lost"),
        lambda: GeneratedTasks(0, False, ""),
    ],
)
def test_the_messages_refuse_values_outside_their_definition(build) -> None:
    with pytest.raises(MessageError):
        build()


def test_the_messages_read_back_what_they_wrote() -> None:
    work = TaskWork("weights", "weights", "m:C", {"rounds": 1}, "m:R", 3, ("i1", "r1"), {"description": "x"})
    assert TaskWork.from_json(work.to_json()) == work
    # An item of an older control has no generation settings.
    older = {key: value for key, value in work.to_json().items() if key != "generation_settings"}
    assert TaskWork.from_json(older) == replace(work, generation_settings=None)
    result = GeneratedTasks(3, False, "the generator timed out")
    assert GeneratedTasks.from_json(result.to_json()) == result


def test_a_job_and_its_outcome_read_back_from_the_json_that_control_and_the_recipe_exchange() -> None:
    record = AgentRecord.create(scenario="tasks", request_type=RequestType.REPORT, payload={"score": 1.0})
    task = TaskSample(Path("/tasks/harbor-00002-000"), metadata={"task": {"name": "harbor-00002-000"}})
    generation = GenerationJob(receipt=generation_receipt(2), generation=2, source_records=(record,))
    delivery = DeliveryJob(receipt=DELIVERY_RECEIPT)
    assert [job_from_json(job_to_json(job)) for job in (generation, delivery)] == [generation, delivery]
    outcomes = (
        GenerationOutcome(receipt=generation.receipt, generation=2, tasks=(task,), is_complete=True, error=""),
        DeliveryOutcome(receipt=DELIVERY_RECEIPT, error="the generator is down"),
    )
    assert tuple(outcome_from_json(outcome.receipt, outcome_to_json(outcome)) for outcome in outcomes) == outcomes


def test_an_item_of_an_older_control_runs_with_the_samples_class_that_it_names(tmp_path: Path) -> None:
    # An item without generation settings, as the control of the release before writes it: the service builds the
    # samples class from the item's config, so a config that the class refuses fails the item.
    _, queue, worker = queued_rounds(tmp_path)
    work = TaskWork("weights", "", class_reference(GeneratedTaskSamples), {**CONFIG, "unknown": 1}, None, 0)
    assert work.to_json()["generation_settings"] is None
    queue.append(
        GENERATE_TASKS_KIND_CONTRACT.new_work(
            SAMPLES_QUEUE, "generate_tasks:tasks:weights:old", "tasks", GENERATE_TASKS_KIND, work
        )
    )
    assert worker.run_once() is True
    (item,) = generate_items(queue)
    assert item.state == "failed"


def test_a_test_runs_one_generation_of_a_generator_as_the_stage_does(tmp_path: Path) -> None:
    import asyncio

    from reef.testing.generated_tasks import generated_task_store, generator_state, run_generation

    with generated_task_store(tmp_path / "scenario", "s") as store:
        state = generator_state(store)
        assert isinstance(state, GeneratorState)
        outcome = asyncio.run(run_generation("s", store, CountedGenerator(2), description="shell tasks"))
        assert outcome.is_complete and outcome.error == ""
        # The worker published the tasks that the generator made and that passed its validation.
        assert sorted(stored.name for stored in store.tasks(split="train")) == ["harbor-00000-000", "harbor-00000-001"]
        assert len(outcome.tasks) == 2
        # A generation of the store is saved: the same number gives it back and does not ask the generator again.
        again = asyncio.run(run_generation("s", store, CountedGenerator(5), description="shell tasks"))
        assert len(again.tasks) == 2
        following = asyncio.run(run_generation("s", store, CountedGenerator(1), generation=1, description="more"))
        assert following.is_complete and len(following.tasks) == 1
        # The state of the generator is in the same store, beside the stage's own documents.
        state.write("note", "kept")
        assert generator_state(store).read("note") == "kept"


def test_task_training_needs_items_for_room_and_combined_store_read(tmp_path: Path) -> None:
    from reef.samples.generated_tasks.pool import PoolReviewRule, TrainingPool
    from reef.samples.generated_tasks.training import SingleUseTraining
    from reef.storage.scenario.data_service import ServiceTaskStoreReads, StaticDataServiceCredentials
    from reef.testing.generated_tasks import generated_task_store

    single = SingleUseTraining(2)
    assert single.needs_items_for_room({"t1"}) is False
    assert single.needs_items_for_room({"t1", "t2"}) is True

    with generated_task_store(tmp_path / "scenario", "s") as store:
        pool = TrainingPool("s", store, 4, PoolReviewRule())
        assert pool.needs_items_for_room({"t1", "t2", "t3", "t4"}) is False

    calls: list[str] = []

    class EmptyStoreReads(ServiceTaskStoreReads):
        def read(self, route: str, **query: str) -> Mapping[str, Any]:
            calls.append(route)
            return {"generations": [], "tasks": []}

    reader = EmptyStoreReads("https://data.example", StaticDataServiceCredentials("token"), "s", "generated-tasks")
    assert reader.generations_and_tasks(split="train") == ((), ())
    assert calls == [""]


def test_a_task_store_snapshot_refuses_generations_and_tasks_that_no_store_has(tmp_path: Path) -> None:
    import asyncio

    from reef.samples.generated_tasks.samples import SnapshotTaskStoreReads
    from reef.storage.data.tasks import TaskStoreError
    from reef.testing.generated_tasks import generated_task_store, run_generation

    with generated_task_store(tmp_path / "scenario", "s") as store:
        asyncio.run(run_generation("s", store, CountedGenerator(1), description="shell tasks"))
        (state,), (stored,) = store.generations_and_tasks()
        train = replace(stored, split="train")
        assert SnapshotTaskStoreReads(store, (state,), (train,), {}).tasks(split="train") == (train,)
        for generations, tasks, problem in (
            ((state, state), (), "out of order"),
            ((state,), (replace(stored, split="eval"),), "another split"),
            ((state,), (train, train), "two train tasks"),
        ):
            with pytest.raises(TaskStoreError, match=problem):
                SnapshotTaskStoreReads(store, generations, tasks, {})


def test_assigned_split_reuses_source_cache_across_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.samples.generated_tasks import generation as generation_module
    from reef.testing.generated_tasks import generated_task_store, run_generation

    with generated_task_store(tmp_path / "scenario", "s") as store:
        import asyncio

        asyncio.run(run_generation("s", store, CountedGenerator(2), description="shell tasks"))
        reads: list[Path] = []
        original_read = generation_module.read_harbor_task

        def counting_read(path: Path):
            reads.append(path)
            return original_read(path)

        monkeypatch.setattr(generation_module, "read_harbor_task", counting_read)
        cache: dict[str, tuple[str, ...]] = {}
        stored = store.tasks()[0]
        from dataclasses import replace

        new_task = replace(
            original_read(store.path(stored.files_digest)),
            name="harbor-new-task",
            source_agent_record_ids=("fresh-src",),
        )
        generation_module.assigned_split(store, new_task, seed=0, eval_fraction=0.2, source_cache=cache)
        first_reads = len(reads)
        generation_module.assigned_split(store, new_task, seed=0, eval_fraction=0.2, source_cache=cache)
        assert first_reads == len(store.tasks())
        assert len(reads) == first_reads
