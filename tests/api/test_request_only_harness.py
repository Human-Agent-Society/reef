"""A scenario that runs no recipe of its own, on a deployment that evolves a harness, evolves it on training requests
alone (RFC #2370): each request names the job's method in ``parameters.objective``."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.runtime_stubs import RecordingComponent
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, upload_trajectories

from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import request_component
from reef.control.scenario.live_objects import LiveObjects
from reef.core.training_request import TrainingRequest
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters import get_adapter
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.store import ScenarioSettings
from reef.train.harness_backend.facts import HarnessFacts
from reef.train.harness_backend.methods import BUILTIN_METHODS
from reef.train.harness_backend.settings import HarnessJobSettings, JobLimits
from reef.train.jobs.traces import TraceJobData

AUTH = {"Authorization": f"Bearer {TOKEN}"}
#: A method that is no built-in one, by its reference.
METHOD = "tests.support.harness_jobs:IdleMethod"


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
    plain = HarnessJobSettings.of_parameters({"objective": METHOD})
    assert plain == HarnessJobSettings(method=METHOD, evaluation=EvaluationSettings(policy="none"))
    configured = HarnessJobSettings.of_parameters({"objective": "reefine", "algorithm_options": {"max_answers": 3}})
    assert configured.method == {"module": "reefine", "config": {"max_answers": 3}}

    evaluation = EvaluationSettings(tasks=("task",))
    recipe = HarnessJobSettings(method="reefine", evaluation=evaluation, limits=JobLimits(max_steps=4))
    # A recipe's settings keep their evaluation and limits; an objective gives the method over the recipe's.
    assert HarnessJobSettings.of_parameters({"harness": recipe.to_json()}) == recipe
    assert HarnessJobSettings.of_parameters({"harness": recipe.to_json(), "objective": METHOD}).method == METHOD


NO_EVALUATION = HarnessJobSettings(method="reefine", evaluation=EvaluationSettings(policy="none"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({}, "names its method"),
        ({"objective": ""}, "must name its method"),
        ({"algorithm_options": {"x": 1}}, "config of its objective"),
        # The parameters choose the method; the evaluation and its tasks come from a recipe.
        ({"objective": METHOD, "evaluation": {"tasks": ["task"]}}, "not its evaluation"),
        ({"objective": "reefine", "evaluation": {}, "harness": NO_EVALUATION.to_json()}, "not its evaluation"),
    ],
)
def test_harness_job_parameters_without_a_method_or_with_an_evaluation_are_refused(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        HarnessJobSettings.of_parameters(parameters)


@pytest.mark.unit
def test_a_request_that_changes_the_objective_does_not_get_the_recipes_options() -> None:
    recipe = {"trajectory": {"objective": "reefine", "algorithm_options": {"a": 1}}}
    stage = TraceJobData(PipelineContext("s", training_mode="manual", job_parameters=recipe), None, None)

    def parameters(request_parameters) -> dict:
        request = TrainingRequest(text="evolve", session="", artifact_id="", parameters=request_parameters, id="r")
        return dict(stage.job_parameters(JobData("d", (), request=request), ()))

    # With no samples, as with samples: another objective takes only the options that the request gives.
    assert "algorithm_options" not in parameters({"objective": METHOD})
    assert parameters({"objective": METHOD, "algorithm_options": {"b": 2}})["algorithm_options"] == {"b": 2}
    assert parameters({})["algorithm_options"] == {"a": 1}


@pytest.mark.integration
def test_a_scenario_whose_default_tree_the_adapter_refuses_is_not_created(tmp_path) -> None:
    component = ParameterJobs()
    # The python adapter's tree needs program/main.py, which the backend's empty default tree does not have.
    component.facts = HarnessFacts(get_adapter("python"))
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=LiveObjects(harness=component))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for _ in range(2):
                # Refused before it is registered: the same request is refused again, not found to exist.
                response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
                assert response.status == 400
                assert "the default root cannot start it" in await response.text()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_scenario_without_a_recipe_evolves_its_harness_with_the_method_a_request_names(tmp_path) -> None:
    component = ParameterJobs()
    live = LiveObjects(harness=component)
    assert request_component(Recipe(), live, ScenarioSettings()) == "harness"
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1", "t2")).status == 201
            current = dispatcher.lifecycle.registry.get_or_create("s")
            store = dispatcher.storage.sample_store("s", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            headers = {**AUTH, "x-reef-scenario": "s"}
            body = {"text": "evolve", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            response = await client.post(
                "/reef/train", headers=headers, json={**body, "parameters": {"objective": METHOD}}
            )
            assert response.status == 200, await response.text()
            # A request with no samples gives its method too: the job reads the request beside no traces.
            plain = {
                "text": "evolve the rules",
                "session": "",
                "artifact_id": "",
                "parameters": {"objective": "reefine"},
            }
            response = await client.post("/reef/train", headers=headers, json=plain)
            assert response.status == 200, await response.text()
            async with asyncio.timeout(20):
                while len(component.jobs) < 2:
                    await asyncio.sleep(0.02)
            first, second = component.jobs
            assert (first.component, first.parameters["objective"]) == ("harness", METHOD)
            assert [sample.trajectory["session_id"] for sample in first.data.read().samples] == ["t1"]
            assert second.parameters["objective"] == "reefine" and second.parameters["request"] is not None
            settings = await (await client.get("/reef/scenarios/s/settings", headers=AUTH)).json()
            assert settings["training_mode"] == "manual" and settings["recipe"] is None

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
