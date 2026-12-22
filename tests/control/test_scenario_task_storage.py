"""The training pipeline of a scenario opens the generated task stores of its scenario session."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from pathlib import Path

from tests.support.component_trainers import HARNESS, WEIGHTS, two_trainer_live, two_trainer_recipe
from tests.support.runtime_stubs import StubTrainingComponent
from tests.support.samples import data_storage, sample_store

from reef.artifact.components import ComponentSpec, ScenarioComponents, TextFileTree
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.factory import read_trainer_specs
from reef.control.trainers.builder import ComponentTrainerSpecs, TrainerSpec, build_trainers
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def test_a_scenario_pipeline_opens_the_task_stores_of_its_session(tmp_path: Path) -> None:
    initial = tmp_path / "initial"
    initial.mkdir()
    (initial / "model.txt").write_text("initial", encoding="utf-8")
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        task_storage = scenario.trainer.pipeline.stores.task_storage
        assert task_storage is not None
        task_storage.open("tasks").begin_generation(generation=0, source_record_ids=("record-1",))
        assert scenario.store.tasks.open("tasks").generation(0) is not None
    finally:
        dispatcher.close()


def without_jobs(specs: TrainerSpec | ComponentTrainerSpecs) -> ComponentTrainerSpecs:
    """The composite's trainer ``specs`` without their job components."""
    assert isinstance(specs, ComponentTrainerSpecs)
    return replace(specs, specs={name: replace(spec, job_component=None) for name, spec in specs.specs.items()})


def test_each_composite_component_opens_its_own_task_stores_and_shares_the_sample_store() -> None:
    with closing(data_storage()) as storage, closing(storage.open("math")) as session:
        samples = sample_store(storage, "math", session)
        trainers = build_trainers(
            # The trainers only read records here: they submit no job.
            without_jobs(
                read_trainer_specs(
                    two_trainer_recipe(),
                    two_trainer_live(
                        {
                            WEIGHTS: StubTrainingComponent(),
                            HARNESS: StubTrainingComponent(name="harness", spec=ComponentSpec(files=TextFileTree())),
                        }
                    ),
                )
            ),
            "math",
            session.records,
            components=ScenarioComponents(),
            algorithm_states={},
            task_storage=session.tasks,
            samples=samples,
        )
        for component_trainer in trainers:
            component_trainer.trainer.close()
        first_storage, second_storage = (
            component_trainer.trainer.pipeline.stores.task_storage for component_trainer in trainers
        )
        assert first_storage is not None and second_storage is not None
        first_storage.open("tasks").begin_generation(generation=0, source_record_ids=("record-1",))

        assert second_storage.open("tasks").generations() == ()
        assert session.tasks.open(f"{WEIGHTS}/tasks").generation(0) is not None
        # The sample store, with its imported tasks, is one store that every component reads as itself.
        first_samples, second_samples = (
            component_trainer.trainer.pipeline.stores.samples for component_trainer in trainers
        )
        assert first_samples is not None and second_samples is not None
        assert first_samples == samples.for_trainer(WEIGHTS) and second_samples == samples.for_trainer(HARNESS)
