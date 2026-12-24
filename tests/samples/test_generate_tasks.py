"""``generate_tasks`` items: control's generated-task stage queues each round and each delivery of results, the
samples service runs them with the generator that it builds from the item's config, and the stage takes in the
published train tasks from the task store."""

from __future__ import annotations

import asyncio
import threading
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
    GenerationRunner,
    SplitSourceCache,
    assigned_split,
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


def test_generation_caches_split_sources_and_runs_assigned_split_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reef.samples.generated_tasks.generation as generation_module
    from reef.testing.generated_tasks import generated_task_store

    calls: list[tuple[Path, int]] = []
    real_read = generation_module.read_harbor_task

    def counted_read(path: Path) -> HarborTask:
        calls.append((path, threading.get_ident()))
        return real_read(path)

    monkeypatch.setattr(generation_module, "read_harbor_task", counted_read)

    async def exercise() -> tuple[int, int]:
        event_loop_thread = threading.get_ident()
        with generated_task_store(tmp_path / "scenario", "s") as store:
            runner = GenerationRunner(
                "s",
                store,
                CountedGenerator(20),
                description="shell tasks",
                generation_attempts=1,
                generation_failure_limit=1,
                generation_deadline_seconds=30.0,
                eval_fraction=0.2,
                split_seed=0,
                validation_concurrency=4,
            )
            await runner.generated(GenerationJob(receipt=generation_receipt(0), generation=0))
            assert len(store.tasks()) == 20
            # Each candidate is read once (20 total); assigned_split never re-parses earlier publications.
            assert len(calls) == 20

            # Calling assigned_split directly with a shared cache reads the 20 published tasks only once.
            calls.clear()
            cache = SplitSourceCache()
            extra_first = task_for("harbor-extra-000", "designer-extra-0", 9500)
            extra_second = task_for("harbor-extra-001", "designer-extra-1", 9501)
            assigned_split(store, extra_first, seed=0, eval_fraction=0.2, source_cache=cache)
            assigned_split(store, extra_second, seed=0, eval_fraction=0.2, source_cache=cache)
            assert len(calls) == 20

            # With pre-existing published tasks in the store, assigned_split reads them off the event loop thread.
            calls.clear()
            second_runner = GenerationRunner(
                "s",
                store,
                CountedGenerator(1),
                description="shell tasks",
                generation_attempts=1,
                generation_failure_limit=1,
                generation_deadline_seconds=30.0,
                eval_fraction=0.2,
                split_seed=0,
                validation_concurrency=1,
            )
            await second_runner.generated(GenerationJob(receipt=generation_receipt(1), generation=1))
            assert len(store.tasks()) == 21
            assert len(calls) == 21
            # calls[0] reads the candidate; calls[1:] read the 20 pre-existing tasks inside assigned_split.
            assert calls[0][1] == event_loop_thread
            assert all(thread_id != event_loop_thread for _, thread_id in calls[1:])
            return event_loop_thread, len({thread_id for _, thread_id in calls[1:]})

    loop_thread, off_loop_thread_count = asyncio.run(exercise())
    assert off_loop_thread_count >= 1
    assert any(thread_id != loop_thread for _, thread_id in calls)


def test_generation_serializes_split_assignment_through_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reef.samples.generated_tasks.generation as generation_module
    from reef.testing.generated_tasks import generated_task_store

    class SharedSourceGenerator(TaskGenerator):
        def __init__(self, both_validated: asyncio.Event) -> None:
            self.validated = 0
            self.both_validated = both_validated

        @classmethod
        def from_config(
            cls, config: Mapping[str, Any], *, scenario: str, environ: Mapping[str, str], state: GeneratorState
        ) -> Self:
            return cls(asyncio.Event())

        async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
            first = replace(task_for("harbor-00000-000", "d0", 9600), source_agent_record_ids=("x",))
            second = replace(task_for("harbor-00000-001", "d1", 9601), source_agent_record_ids=("x", "y"))
            return (first, second)

        async def validate(self, task: HarborTask) -> TaskValidationResult:
            self.validated += 1
            if self.validated == 2:
                self.both_validated.set()
            await asyncio.wait_for(self.both_validated.wait(), timeout=5.0)
            return TaskValidationResult(())

        async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
            return None

    real_assigned_split = generation_module.assigned_split
    guard = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def tracked_assigned_split(store, task, *, seed, eval_fraction, source_cache=None):
        nonlocal in_flight, max_in_flight
        with guard:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            threading.Event().wait(0.05)
            return real_assigned_split(store, task, seed=seed, eval_fraction=eval_fraction, source_cache=source_cache)
        finally:
            with guard:
                in_flight -= 1

    monkeypatch.setattr(generation_module, "assigned_split", tracked_assigned_split)

    async def exercise() -> set[str]:
        with generated_task_store(tmp_path / "scenario", "s") as store:
            runner = GenerationRunner(
                "s",
                store,
                SharedSourceGenerator(asyncio.Event()),
                description="shell tasks",
                generation_attempts=1,
                generation_failure_limit=1,
                generation_deadline_seconds=30.0,
                eval_fraction=0.5,
                split_seed=0,
                validation_concurrency=2,
            )
            await runner.generated(GenerationJob(receipt=generation_receipt(0), generation=0))
            stored = store.tasks()
            assert len(stored) == 2
            return {entry.split for entry in stored}

    splits = asyncio.run(exercise())
    assert max_in_flight == 1
    assert len(splits) == 1


def test_a_deadline_during_split_assignment_keeps_the_publication_of_a_validated_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reef.samples.generated_tasks.generation as generation_module
    from reef.testing.generated_tasks import generated_task_store

    real_assigned_split = generation_module.assigned_split
    entered = threading.Event()
    release = threading.Event()

    def held_assigned_split(store, task, *, seed, eval_fraction, source_cache=None):
        entered.set()
        release.wait(5)
        return real_assigned_split(store, task, seed=seed, eval_fraction=eval_fraction, source_cache=source_cache)

    monkeypatch.setattr(generation_module, "assigned_split", held_assigned_split)

    async def exercise() -> int:
        with generated_task_store(tmp_path / "scenario", "s") as store:
            runner = GenerationRunner(
                "s",
                store,
                CountedGenerator(1),
                description="shell tasks",
                generation_attempts=1,
                generation_failure_limit=1,
                generation_deadline_seconds=30.0,
                eval_fraction=0.2,
                split_seed=0,
                validation_concurrency=1,
            )
            attempt = asyncio.create_task(runner.generated(GenerationJob(receipt=generation_receipt(0), generation=0)))
            assert await asyncio.to_thread(entered.wait, 5)
            # The deadline cancels the attempt while the split of the validated candidate is read.
            attempt.cancel()
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await attempt
            return len(store.tasks())

    assert asyncio.run(exercise()) == 1
