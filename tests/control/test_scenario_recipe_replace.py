"""A scenario replaces its mounted recipe while it trains (RFC #1861, "Replace"): a running job finishes, the next
job runs the new recipe, and only the records that no job consumed train with it."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from tests.support.artifact_versions import inference, report
from tests.support.coordination import memory_coordination
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import wait_until
from tests.support.runtime_stubs import StubTrainingComponent, live_objects

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.scenario.factory import RecipeLoader
from reef.control.trainers.job_loop import JobLoopState
from reef.core.training_jobs import JobStatus
from reef.core.trajectory.atif import source_record_id
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

POLICY = "tests.support.policy_recipe:TestPolicyRecipe"
WAIT_SECONDS = 30.0


class HeldJobs(StubTrainingComponent):
    """A component whose jobs run until ``finish_jobs``; ``records`` holds the inference records of each job's
    samples, in submission order. A job enters ``submitted`` last: the test waits on ``submitted`` from another thread,
    so the job's records and status are set when the test sees the job."""

    def __init__(self, checkpoint_root: Path) -> None:
        super().__init__(checkpoint_root)
        self.records: list[list[str]] = []

    def submit(self, job: TrainingJob) -> None:
        if job.job_id not in self.statuses:
            self.records.append([source_record_id(sample) for sample in job.data.read().samples])
            self.statuses[job.job_id] = JobStatus(job.job_id, "running")
            self.submitted.append(job)

    def finish_jobs(self) -> None:
        for job in self.submitted:
            if self.statuses[job.job_id].state == "running":
                self.statuses[job.job_id] = JobStatus(job.job_id, "finished", self.train(job))


class PolicyRecipes(RecipeLoader):
    """Loads ``TestPolicyRecipe`` with the ``job_parameters`` of the mounted recipe's ``config``. A record of the
    artifact before the newest one trains, as with the recipe of a scenario that mounts none in these tests."""

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        return TestPolicyRecipe(job_parameters=recipe.get("config", {}).get("job_parameters"), max_artifact_lag=1)

    def unmounted(self) -> Recipe:
        return TestPolicyRecipe(max_artifact_lag=1)


def finished_jobs(dispatcher: Dispatcher) -> int:
    return JobLoopState.from_dict(dispatcher.lifecycle.registry.require("math").trainer.state).finished_jobs


def training_start(dispatcher: Dispatcher) -> str:
    return JobLoopState.from_dict(dispatcher.lifecycle.registry.require("math").trainer.state).start


@pytest.fixture
def held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    component = HeldJobs(tmp_path / "checkpoints")
    # A record that waits for a running job is one artifact behind when it trains (PolicyRecipes).
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(component),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=PolicyRecipes(),
    ).start()
    yield dispatcher, component
    dispatcher.close()


def test_a_running_job_finishes_and_the_waiting_records_train_with_the_new_recipe(held) -> None:
    dispatcher, component = held
    served = dispatcher.lifecycle.registry.get_or_create("math").serving_artifact_id()
    dispatcher.records.accept_records((inference(1, served), report(1)))
    wait_until(
        lambda: len(component.submitted) == 1,
        timeout_seconds=WAIT_SECONDS,
        message="the first record did not start a job",
    )
    # A continuing job runs one at a time: the second record waits for the first job.
    dispatcher.records.accept_records((inference(2, served), report(2)))
    loaded = dispatcher.lifecycle.registry.require("math")

    mounted = {"implementation": POLICY, "config": {"job_parameters": {"marker": "new"}}}
    assert dispatcher.settings.set_recipe("math", mounted) == {"recipe": mounted}
    current = dispatcher.lifecycle.registry.require("math")
    assert current is not loaded and current.recipe_setting == mounted
    # The new instance follows the running job, which goes on.
    (running,) = component.submitted
    assert component.status(running.job_id).state == "running"
    assert "marker" not in running.parameters

    component.finish_jobs()
    wait_until(
        lambda: len(component.submitted) == 2,
        timeout_seconds=WAIT_SECONDS,
        message="the waiting record did not start a job with the new recipe",
    )
    following = component.submitted[1]
    assert following.parameters["marker"] == "new"
    # The first job consumed the first record: only the record that waited trains with the new recipe.
    assert component.records == [["i1"], ["i2"]]
    component.finish_jobs()
    wait_until(
        lambda: finished_jobs(dispatcher) == 2,
        timeout_seconds=WAIT_SECONDS,
        message="the second job did not end",
    )
    assert len(component.submitted) == 2

    # Unmount: the scenario runs the deployment's recipe again, from the same training start.
    start = training_start(dispatcher)
    assert dispatcher.settings.set_recipe("math", None) == {"recipe": None}
    assert dispatcher.storage.read_settings("math").recipe is None
    assert training_start(dispatcher) == start
    assert dispatcher.settings.scenario_settings("math")["job_parameters"]["trajectory"] == {"objective": "sft"}


class RefusingRecipes(RecipeLoader):
    """A loader after a change of the deployment: no mounted recipe loads any more."""

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        raise ValueError("the recipe no longer loads")

    def unmounted(self) -> Recipe:
        return TestPolicyRecipe()


def test_a_stored_recipe_that_no_longer_loads_is_replaced_by_the_next_mount(tmp_path: Path) -> None:
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def restart(recipes: RecipeLoader) -> Dispatcher:
        return assemble_dispatcher(
            repository,
            live=live_objects(StubTrainingComponent(tmp_path / "checkpoints")),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
            recipes=recipes,
        ).start()

    with closing(restart(PolicyRecipes())) as dispatcher:
        dispatcher.lifecycle.registry.get_or_create("math")
        dispatcher.settings.set_recipe("math", {"implementation": POLICY})
    # After a change of the deployment, the stored recipe no longer loads, and the scenario does not load.
    with closing(restart(RefusingRecipes())) as dispatcher:
        with pytest.raises(RecipeConfigError, match="no longer loads"):
            dispatcher.lifecycle.registry.require("math")
        # Reef cannot read the rule of the recipe, so the removal names the rule of the scenario.
        with pytest.raises(ValueError, match="send activation"):
            dispatcher.settings.set_recipe("math", None)
        always = {"module": "always", "config": {}}
        removed = dispatcher.settings.remove_recipe("math", {"activation": always})
        assert removed == {"recipe": None, "activation": always}
        assert dispatcher.lifecycle.registry.require("math").recipe_setting is None


def test_a_recipe_left_by_an_interrupted_creation_is_not_the_recipe_of_the_next_one(held, monkeypatch) -> None:
    dispatcher, _ = held
    registry = dispatcher.lifecycle.registry
    recipe = {"implementation": POLICY}
    # A creation stores the settings first: one that a stop interrupted leaves them without a registration.
    dispatcher.storage.write_settings("math", ScenarioSettings(recipe=recipe))

    def fail(*args, **kwargs):
        raise ValueError("the store does not open")

    # The same recipe again, whose first load fails: the scenario keeps no recipe.
    with monkeypatch.context() as patch:
        patch.setattr(registry.factory, "recover_scenario", fail)
        with pytest.raises(ValueError, match="does not open"):
            dispatcher.lifecycle.create_scenario("math", recipe=recipe)
    assert registry.directory.has("math") and dispatcher.storage.read_settings("math").recipe is None
    dispatcher.lifecycle.delete_scenario("math")

    dispatcher.storage.write_settings("code", ScenarioSettings(recipe=recipe))
    assert dispatcher.lifecycle.create_scenario("code")[0].recipe_setting is None
    dispatcher.lifecycle.delete_scenario("code")

    # JSON's true and 1 are equal in Python, and still two recipes.
    left, given = ({"implementation": POLICY, "config": {"job_parameters": {"x": value}}} for value in (True, 1))
    dispatcher.storage.write_settings("art", ScenarioSettings(recipe=left))
    with monkeypatch.context() as patch:
        # A creation that fails before the registration leaves the settings that it found.
        patch.setattr(registry.factory, "load_or_create", fail)
        with pytest.raises(ValueError, match="does not open"):
            dispatcher.lifecycle.create_scenario("art", recipe=given)
    found = dispatcher.storage.read_settings("art").recipe
    assert found is not None and found["config"]["job_parameters"]["x"] is True
    dispatcher.lifecycle.create_scenario("art", recipe=given)
    kept = dispatcher.storage.read_settings("art").recipe
    assert kept is not None and kept["config"]["job_parameters"]["x"] is not True


def test_set_recipe_unloads_published_instance_when_scenario_reloaded_fails(held, monkeypatch) -> None:
    dispatcher, _ = held
    dispatcher.lifecycle.registry.get_or_create("math")
    mounted = {"implementation": POLICY, "config": {"job_parameters": {"marker": "new"}}}

    def fail_on_reloaded(instance) -> None:
        raise RuntimeError("reload hook failed")

    monkeypatch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_reloaded", fail_on_reloaded)
    with pytest.raises(RuntimeError, match="reload hook failed"):
        dispatcher.settings.set_recipe("math", mounted)
    assert dispatcher.storage.read_settings("math").recipe is None
    assert dispatcher.lifecycle.registry.get_optional("math") is None

    monkeypatch.undo()
    assert dispatcher.settings.set_recipe("math", mounted) == {"recipe": mounted}
    assert dispatcher.storage.read_settings("math").recipe == mounted
    assert dispatcher.lifecycle.registry.require("math").recipe_setting == mounted


def test_set_recipe_on_unloaded_scenario_unloads_published_instance_when_scenario_loaded_fails(
    held, monkeypatch
) -> None:
    dispatcher, _ = held
    dispatcher.lifecycle.registry.get_or_create("math")
    with dispatcher.lifecycle.registry.lock_for("math"):
        dropped = dispatcher.lifecycle.registry.unload("math")
    assert dropped is not None
    dropped.close()
    mounted = {"implementation": POLICY, "config": {"job_parameters": {"marker": "new"}}}

    def fail_on_loaded(instance) -> None:
        raise RuntimeError("load hook failed")

    monkeypatch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_loaded", fail_on_loaded)
    with pytest.raises(RuntimeError, match="load hook failed"):
        dispatcher.settings.set_recipe("math", mounted)
    assert dispatcher.storage.read_settings("math").recipe is None
    assert dispatcher.lifecycle.registry.get_optional("math") is None

    monkeypatch.undo()
    assert dispatcher.settings.set_recipe("math", mounted) == {"recipe": mounted}
    assert dispatcher.storage.read_settings("math").recipe == mounted
    assert dispatcher.lifecycle.registry.require("math").recipe_setting == mounted


def test_the_settings_report_the_recipes_job_parameters_over_the_components_defaults(tmp_path: Path) -> None:
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=live_objects(StubTrainingComponent(tmp_path / "checkpoints", job_defaults={"batch_size": 4})),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
            recipes=PolicyRecipes(),
        ).start()
    ) as dispatcher:
        dispatcher.lifecycle.registry.get_or_create("math")
        # What a job of each kind trains with: the recipe names the objective, and the component the batch size.
        assert dispatcher.settings.scenario_settings("math")["job_parameters"] == {
            kind: {"objective": "sft", "batch_size": 4} for kind in ("trajectory", "task")
        }
