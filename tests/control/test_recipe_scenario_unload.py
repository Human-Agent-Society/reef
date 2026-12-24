"""A scenario whose trainer reads records stays loaded while a record waits. This test ends with the recipe classes."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import pytest
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.harness_jobs import TEST_METHOD
from tests.support.recipe_stages import job_sized_stages
from tests.support.runtime_stubs import StubTrainingComponent, harness_live_objects
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.admission import ScenarioAdmission
from reef.core.training_jobs import SavedCheckpoint
from reef.evaluation.harness.settings import EvaluationSettings
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.settings import EvolutionSettings


class StepJobs(StubTrainingComponent):
    """A harness training component whose ``n``-th job saves one checkpoint holding ``model.txt`` = ``step <n>``. With
    ``block``, a job waits in ``submit``, on the thread of the training worker, so the job keeps running."""

    def __init__(self, artifact_dir: Path) -> None:
        super().__init__(artifact_dir, name="steps", shares_scenarios=True)
        self.block = False
        self.started = Event()
        self.resume = Event()

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        if self.block:
            self.started.set()
            assert self.resume.wait(10), "the test did not release the cycle"
        step = len(self.submitted)
        path = self.checkpoint_root / f"{job.data.data_id.replace(':', '-')}-{step}"
        path.mkdir(parents=True)
        (path / "model.txt").write_text(f"step {step}", encoding="utf-8")
        return (SavedCheckpoint(0, str(path), str(path)),)


def step_recipe() -> HarnessEvolutionRecipe:
    """A harness recipe whose trainer makes one job of each scored report."""
    return HarnessEvolutionRecipe(
        evolution=EvolutionSettings(method=TEST_METHOD),
        evaluation_settings=EvaluationSettings(policy="none"),
        pipeline_stages=job_sized_stages(PipelineSpec(ThresholdSamples, ThresholdJobData)),
    )


def make_dispatcher(
    tmp_path: Path,
    *,
    backend: StepJobs | None = None,
    admission: ScenarioAdmission | None = None,
    idle_unload_seconds: float | None = None,
    storage: SQLiteScenarioStorage | None = None,
    recipe: Recipe | None = None,
) -> Dispatcher:
    initial = tmp_path / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "model.txt").write_text("initial", encoding="utf-8")
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage if storage is not None else SQLiteScenarioStorage(tmp_path / "records"),
        scenario_admission=admission,
        scenario_idle_unload_seconds=idle_unload_seconds,
        coordination=memory_coordination(),
        live=None if backend is None else harness_live_objects(backend),
        recipes=FixedRecipe(Recipe() if recipe is None else recipe),
    ).start()


def scored_pair(scenario: str, index: int) -> tuple[AgentRecord, AgentRecord]:
    inference = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"tokens": [1, 2], "loss_mask": [0, 1], "rollout_log_probs": [-0.2]},
        agent_record_id=f"i{index}",
    )
    report = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": [f"i{index}"]},
        agent_record_id=f"r{index}",
        references=(f"i{index}",),
    )
    return inference, report


def loaded_names(dispatcher: Dispatcher) -> list[str]:
    return [row["scenario"] for row in dispatcher.scenarios.list() if row["loaded"]]


@pytest.mark.unit
def test_scenario_with_untrained_records_stays_loaded(tmp_path) -> None:
    dispatcher = make_dispatcher(tmp_path, backend=StepJobs(tmp_path / "candidates"), recipe=step_recipe())
    try:
        current = dispatcher.lifecycle.registry.get_or_create("math")
        assert current is not None
        # The rows go around the dispatcher. No worker reads them, so they stay untrained.
        for item in scored_pair("math", 1):
            current.records.append(item)

        assert not dispatcher.lifecycle.unload_if_idle("math")
        assert loaded_names(dispatcher) == ["math"]
    finally:
        dispatcher.close()
