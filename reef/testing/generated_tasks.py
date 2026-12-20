"""One generation of the generated-task stage, for a test of a task generator (``TaskGenerator``).

The stage gives a generator a state in the task store of its scenario, and runs each generation with a worker that
calls ``generate`` and ``validate`` and publishes the tasks that pass. A test of a generator of a deployment needs
the same three things. These tools make them on files in a directory, with no service and no queue.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from reef.core.records_types import AgentRecord
from reef.samples.generated_tasks.generation import GenerationJob, GenerationOutcome, GenerationRunner
from reef.samples.generated_tasks.generator import GeneratorState, TaskGenerator
from reef.samples.generated_tasks.settings import DEFAULT_GENERATION_FAILURE_LIMIT, StoredGeneratorState
from reef.samples.generated_tasks.training import TASK_STORE_NAME
from reef.storage.data.tasks import TaskStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@contextmanager
def generated_task_store(directory: str | Path, scenario: str) -> Iterator[TaskStore]:
    """In the block, the task store of the generated-task stage of ``scenario``, in a SQLite scenario store under
    ``directory``. The end of the block closes the scenario store and its database.

    The stage keeps its generations and its published tasks in it, and the state of the generator is in the same
    store (``generator_state``). A test reads the published tasks with ``TaskStore.tasks``.
    """
    storage = SQLiteScenarioStorage(Path(directory))
    try:
        session = storage.open(scenario)
        try:
            yield session.tasks.open(TASK_STORE_NAME)
        finally:
            session.close()
    finally:
        storage.close()


def generator_state(store: TaskStore) -> GeneratorState:
    """The state that the stage gives the generator of the scenario of ``store`` (``TaskGenerator.from_config``)."""
    return StoredGeneratorState(store)


async def run_generation(
    scenario: str,
    store: TaskStore,
    generator: TaskGenerator,
    source_records: Sequence[AgentRecord] = (),
    *,
    generation: int = 0,
    description: str = "",
    deadline_seconds: float = 60.0,
) -> GenerationOutcome:
    """Run generation ``generation`` of ``scenario`` with ``generator``, once, as the stage's worker runs it.

    ``source_records`` are the records of the source sessions of the round; none is a generation from the
    ``description`` alone. The stage refuses an empty ``description``, so the outcome of such a generation is
    incomplete with that error.

    The worker asks the generator for tasks, validates each one, and publishes the tasks that pass as train tasks
    in ``store``. One attempt runs, within ``deadline_seconds``. Before and after it, the worker gives the
    generator the results that it has not received (``TaskGenerator.record_results``), as for each job. The result
    says whether the generation is complete, with its tasks or the error of the attempt.

    A store keeps each generation. A second call with the same ``generation`` on the same store continues the saved
    generation: a complete one comes back and the generator is not asked again, and one whose attempt failed is
    tried again from what the store holds. Give each generation of one store its own number, and give a second
    try of a failed generation the same ``source_records``: the stage does so, and the tool does not check it.
    ``TypeError``: the worker gave another kind of result, which no generation job gives.
    """
    runner = GenerationRunner(
        scenario,
        store,
        generator,
        description=description,
        generation_attempts=1,
        generation_failure_limit=DEFAULT_GENERATION_FAILURE_LIMIT,
        generation_deadline_seconds=deadline_seconds,
        eval_fraction=0.0,
        split_seed=0,
        validation_concurrency=1,
    )
    job = GenerationJob(
        receipt=f"generation-{generation:05d}", generation=generation, source_records=tuple(source_records)
    )
    outcome = await runner.run(job)
    if not isinstance(outcome, GenerationOutcome):
        raise TypeError(f"a generation job gave {type(outcome).__name__}")
    return outcome
