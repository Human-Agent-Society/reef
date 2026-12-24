"""A training worker goes on when the process of its scenario's recipe exits. This test ends with the recipe classes."""

from __future__ import annotations

from collections.abc import Mapping
from threading import Event
from types import SimpleNamespace

import pytest
from tests.support.coordination import memory_coordination

from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.factory import RecipeLoader
from reef.control.training_errors import TrainingErrors
from reef.control.workers.training import LocalTrainingWorkers
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def registry_double(scenario: SimpleNamespace, others: Mapping[str, SimpleNamespace] | None = None) -> SimpleNamespace:
    """A registry with one scenario named s followed by the other scenarios in insertion order."""
    scenarios = {"s": scenario, **(others or {})}
    return SimpleNamespace(
        training_status_scenario_names=tuple(scenarios),
        get_optional=scenarios.get,
        loaded_scenarios=lambda: tuple(scenarios.values()),
        preload_errors={},
    )


def test_worker_wait_handles_recipe_host_error_without_dying(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from reef.control.recipe.channel import RecipeHostError

    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    ran = Event()
    fail_once = [True]

    class StubTrainer:
        trains = True

        def needs_polling(self) -> bool:
            if fail_once[0]:
                fail_once[0] = False
                raise RecipeHostError("recipe process exited")
            return False

    scenario = SimpleNamespace(name="s", trainer_for=lambda component: StubTrainer())
    workers = LocalTrainingWorkers(registry_double(scenario), TrainingErrors(), held=False)

    def drain_and_signal(sc: str, component: str | None) -> None:
        ran.set()

    monkeypatch.setattr(workers, "drain", drain_and_signal)
    try:
        with caplog.at_level("WARNING", logger="reef.control.workers.training"):
            workers.start("s", "c")
            assert ran.wait(timeout=2.0), "worker died when needs_polling raised RecipeHostError"
        assert "recipe process exited" in caplog.text
        assert ("s", "c") in workers.workers
    finally:
        for worker in workers.begin_close():
            worker.thread.join(timeout=2.0)


@pytest.mark.parametrize("wait_for_control", [False, True])
def test_recipe_environment_is_loaded_before_reserving_control(wait_for_control) -> None:
    class BrokenRecipes(RecipeLoader):
        """A recipe loader whose stage environment is unavailable during assembly."""

        def load(self, recipe):
            raise ValueError("no mounted recipe")

        def stage_environ(self):
            assert coordination.control_lease.acquire("other") is not None
            assert coordination.control_lease.release("other")
            raise ValueError("missing stage environment")

    coordination = memory_coordination()
    storage = SQLiteScenarioStorage()
    try:
        with pytest.raises(ValueError, match="missing stage environment"):
            assemble_dispatcher(
                scenario_storage=storage,
                coordination=coordination,
                recipes=BrokenRecipes(),
                wait_for_control=wait_for_control,
            )
        assert coordination.control_lease.acquire("replacement") is not None
    finally:
        storage.close()
        coordination.close()
