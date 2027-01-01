"""A scenario that runs no recipe of its own, on a deployment that evolves a harness, evolves it on training requests
alone (RFC #2370): each request names the job's method in ``parameters.objective``."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient
from tests.support.runtime_stubs import RecordingComponent
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, served, upload_trajectories

from reef.control.scenario.live_objects import LiveObjects
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters import get_adapter
from reef.storage.data.training_job import TrainingJob
from reef.train.harness_backend.facts import HarnessFacts
from reef.train.harness_backend.methods import BUILTIN_METHODS
from reef.train.harness_backend.settings import HarnessJobSettings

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


@pytest.mark.property
def test_every_advertised_method_and_a_custom_method_accept_plain_and_configured_jobs() -> None:
    assert HarnessFacts.builtin_algorithms == frozenset(BUILTIN_METHODS)
    assert "reefine" in HarnessFacts.builtin_algorithms
    for method in (*HarnessFacts.builtin_algorithms, METHOD):
        plain = HarnessJobSettings.of_parameters({"objective": method})
        assert plain == HarnessJobSettings(method=method, evaluation=EvaluationSettings(policy="none"))
        configured = HarnessJobSettings.of_parameters({"objective": method, "algorithm_options": {"max_answers": 3}})
        assert configured.method == {"module": method, "config": {"max_answers": 3}}


@pytest.mark.property
@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({}, "names its method"),
        ({"objective": ""}, "must name its method"),
        ({"algorithm_options": {"x": 1}}, "config of its objective"),
        # The parameters choose the method alone.
        ({"objective": METHOD, "evaluation": {"tasks": ["task"]}}, "take no evaluation"),
        ({"objective": "reefine", "harness": {}}, "take no harness"),
    ],
)
def test_harness_job_parameters_without_a_method_or_with_an_evaluation_are_refused(parameters, message) -> None:
    from itertools import permutations

    for order in permutations(parameters):
        with pytest.raises(ValueError, match=message):
            HarnessJobSettings.of_parameters({key: parameters[key] for key in order})


@pytest.mark.integration
def test_a_scenario_whose_default_tree_the_adapter_refuses_is_not_created(tmp_path) -> None:
    component = ParameterJobs()
    # The python adapter's tree needs program/main.py, which the backend's empty default tree does not have.
    component.facts = HarnessFacts(get_adapter("python"))
    dispatcher = dispatcher_for(tmp_path, live=LiveObjects(harness=component))

    async def check(client: TestClient) -> None:
        for _ in range(2):
            # Refused before it is registered: the same request is refused again, not found to exist.
            response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
            assert response.status == 400
            assert "the default root cannot start it" in await response.text()

    served(dispatcher, check)


@pytest.mark.integration
def test_a_scenario_without_a_recipe_evolves_its_harness_with_the_method_a_request_names(tmp_path) -> None:
    component = ParameterJobs()
    live = LiveObjects(harness=component)
    dispatcher = dispatcher_for(tmp_path, live=live)

    async def check(client: TestClient) -> None:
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

    served(dispatcher, check)
