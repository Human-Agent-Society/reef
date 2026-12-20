"""A scenario that runs no recipe of its own, on a deployment that evolves a harness, evolves it on training requests
alone (RFC #2370): each request names the job's method in ``parameters.objective``."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.runtime_stubs import RecordingComponent
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, upload_trajectories

from reef.control.api.app import create_app
from reef.control.recipe import Recipe
from reef.control.scenario.factory import request_component
from reef.control.scenario.live_objects import LiveObjects
from reef.evaluation.harness import EvaluationSettings
from reef.train.component import TrainingJob
from reef.train.harness_backend.facts import HarnessFacts
from reef.train.harness_backend.methods import BUILTIN_METHODS
from reef.train.harness_backend.settings import HarnessJobSettings, JobLimits

AUTH = {"Authorization": f"Bearer {TOKEN}"}


class ParameterJobs(RecordingComponent):
    """A harness component that keeps each job it ran."""

    def __init__(self) -> None:
        super().__init__(name="harness")
        self.jobs: list[TrainingJob] = []

    def train(self, job: TrainingJob):
        self.jobs.append(job)
        return super().train(job)


@pytest.mark.unit
def test_the_harness_facts_list_the_built_in_methods() -> None:
    assert HarnessFacts.builtin_algorithms == frozenset(BUILTIN_METHODS)


@pytest.mark.unit
def test_a_harness_job_takes_its_method_from_its_objective() -> None:
    plain = HarnessJobSettings.of_parameters({"objective": "gepa"})
    assert plain == HarnessJobSettings(method="gepa", evaluation=EvaluationSettings(policy="none"))
    configured = HarnessJobSettings.of_parameters({"objective": "ace", "algorithm_options": {"max_lessons": 3}})
    assert configured.method == {"module": "ace", "config": {"max_lessons": 3}}

    evaluation = EvaluationSettings(tasks=("task",))
    recipe = HarnessJobSettings(method="ace", evaluation=evaluation, limits=JobLimits(max_steps=4))
    # A recipe's settings keep their evaluation and limits; an objective gives the method over the recipe's.
    assert HarnessJobSettings.of_parameters({"harness": recipe.to_json()}) == recipe
    assert HarnessJobSettings.of_parameters({"harness": recipe.to_json(), "objective": "gepa"}).method == "gepa"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({}, "names its method"),
        ({"objective": ""}, "must name its method"),
        ({"algorithm_options": {"x": 1}}, "config of its objective"),
    ],
)
def test_a_harness_job_without_a_method_is_refused(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        HarnessJobSettings.of_parameters(parameters)


@pytest.mark.integration
def test_a_scenario_without_a_recipe_evolves_its_harness_with_the_method_a_request_names(tmp_path) -> None:
    component = ParameterJobs()
    live = LiveObjects(harness=component)
    assert request_component(Recipe(), live) == "harness"
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1", "t2")).status == 201
            current = dispatcher.get_or_create_scenario("s")
            store = dispatcher.storage.sample_store("s", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            headers = {**AUTH, "x-reef-scenario": "s"}
            body = {"text": "evolve", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            response = await client.post(
                "/reef/train", headers=headers, json={**body, "parameters": {"objective": "gepa"}}
            )
            assert response.status == 200, await response.text()
            # A request with no samples gives its method too: the job reads the request beside no traces.
            plain = {"text": "evolve the rules", "session": "", "artifact_id": "", "parameters": {"objective": "ace"}}
            response = await client.post("/reef/train", headers=headers, json=plain)
            assert response.status == 200, await response.text()
            async with asyncio.timeout(20):
                while len(component.jobs) < 2:
                    await asyncio.sleep(0.02)
            first, second = component.jobs
            assert (first.component, first.parameters["objective"]) == ("harness", "gepa")
            assert [sample.trajectory["session_id"] for sample in first.read_data().samples] == ["t1"]
            assert second.parameters["objective"] == "ace" and second.parameters["request"] is not None
            settings = await (await client.get("/reef/scenarios/s/settings", headers=AUTH)).json()
            assert settings["training_mode"] == "manual" and settings["recipe"] is None

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
