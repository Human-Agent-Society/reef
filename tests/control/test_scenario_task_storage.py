"""The training pipeline of a scenario opens the generated task stores of its scenario session."""

from __future__ import annotations

from pathlib import Path

from tests.support.component_trainers import HARNESS, WEIGHTS, _dispatcher, _scenario
from tests.support.coordination import memory_coordination

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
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


def test_each_component_opens_its_own_task_stores_and_shares_the_sample_store(tmp_path: Path) -> None:
    dispatcher, _ = _dispatcher(tmp_path)
    try:
        scenario = _scenario(dispatcher)
        weights, harness = (scenario.trainer_for(name).pipeline.stores for name in (WEIGHTS, HARNESS))
        assert weights.task_storage is not None and harness.task_storage is not None
        harness.task_storage.open("tasks").begin_generation(generation=0, source_record_ids=("record-1",))

        assert weights.task_storage.open("tasks").generations() == ()
        assert scenario.store.tasks.open(f"{HARNESS}/tasks").generation(0) is not None
        # The sample store, with its imported tasks, is one store that every component reads as itself. The weights
        # trainer owns the unnamed stores of the scenario.
        samples = dispatcher.storage.sample_store("agent", scenario.store)
        assert weights.samples == samples.for_trainer("") and harness.samples == samples.for_trainer(HARNESS)
    finally:
        dispatcher.close()
