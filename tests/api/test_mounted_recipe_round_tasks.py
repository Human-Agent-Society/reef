"""A mounted recipe whose jobs train no imported task refuses a train split of a round's tasks. This test ends with the recipe classes."""

from __future__ import annotations

import io
import tarfile
from collections.abc import Mapping
from pathlib import Path

from aiohttp.test_utils import TestClient
from tests.support.harbor_tasks import packed
from tests.support.harness_jobs import IdleMethod
from tests.support.harness_recipes import harness_dispatcher, harness_recipe, mode_mount
from tests.support.round_scripts import TOKEN, bearer
from tests.support.trajectory_uploads import served

from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.storage.data.queries import ItemFilter

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def tasks_of(dispatcher: Dispatcher) -> dict[str, Mapping[str, object]]:
    return {
        item.item_id: item.metadata
        for item in dispatcher.data.store.query("s", ItemFilter(kind="task"), content=False)
    }


TASKS = "/reef/scenarios/s/rounds/v1/tasks"


class Round:
    """The open round 0 of a new recipe run of the scenario ``s``, whose scripts call the task routes."""

    def __init__(self, client: TestClient, dispatcher: Dispatcher, actions: tuple[str, ...]) -> None:
        self.client, self.dispatcher = client, dispatcher
        with dispatcher.lifecycle.access.locked("s") as current:
            runs = scenario_recipe_runs(current)
            running = runs.running()
            if running is not None:
                runs.end(running, "stopped", "the test starts another run")
            self.run_id = runs.start("0" * 64, "weights", {}, actions=actions).run_id
            scenario_recipe_rounds(current, self.run_id).open(0, 1, None, None)

    def headers(self, phase: str) -> dict[str, str]:
        return bearer(self.run_id, phase)

    async def register(self, status: int = 200, phase: str = "src", **body: object):
        response = await self.client.post(TASKS, headers=self.headers(phase), json=body)
        assert response.status == status, await response.text()
        return await response.json() if status == 200 else await response.text()

    async def listed(self, benchmark: str, status: int = 200, phase: str = "src", **query: int):
        response = await self.client.get(TASKS, headers=self.headers(phase), params={"benchmark": benchmark, **query})
        assert response.status == status, await response.text()
        return await response.json() if status == 200 else await response.text()

    async def files(self, item_id: str, target: Path, status: int = 200, phase: str = "src") -> Path | None:
        response = await self.client.get(f"{TASKS}/{item_id}/archive", headers=self.headers(phase))
        assert response.status == status, await response.text()
        if status != 200:
            return None
        target.mkdir()
        with tarfile.open(fileobj=io.BytesIO(await response.read()), mode="r:gz") as tar:
            tar.extractall(target, filter="data")
        (directory,) = target.iterdir()
        return directory

    def plan(self, key: str):
        with self.dispatcher.lifecycle.access.locked("s") as current:
            return scenario_recipe_rounds(current, self.run_id).task_set_plan(key)


def test_a_train_split_that_a_mounted_recipe_does_not_train_is_refused(tmp_path: Path) -> None:
    _, live = harness_recipe(tmp_path, IdleMethod())
    dispatcher = harness_dispatcher(tmp_path, Recipe(), live)
    dispatcher.lifecycle.round_loop.stop()

    async def served_check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
        # Without a mounted recipe, the scenario takes any train task, for the scripts of the run.
        dispatcher.settings.set_recipe("s", mode_mount("auto"))
        opened = Round(client, dispatcher, ("register_tasks",))
        body = {"key": "k", "archive": packed(tmp_path, "one")}
        assert "does not train on imported tasks" in await opened.register(400, **body, split="train")
        assert opened.plan("k") is None and tasks_of(dispatcher) == {}

    served(dispatcher, served_check, token=TOKEN)
