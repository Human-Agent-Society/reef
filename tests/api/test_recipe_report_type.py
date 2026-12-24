"""The report type of a recipe class and the report schema of a running recipe directory both check a report. This test ends with the recipe classes."""

from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.learning_recipe import LearningRecipe, dispatcher_for
from tests.support.step_recipe import StepJobData, StepReport, StepSamples

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import Report, ReportValidationError
from reef.samples.context import PipelineContext
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def report_dispatcher(recipe: Recipe | None = None) -> Dispatcher:
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        recipes=None if recipe is None else FixedRecipe(recipe),
    ).start()


def report_record(agent_record_id: str, payload: dict) -> AgentRecord:
    return AgentRecord.create(
        scenario="workload",
        request_type=RequestType.REPORT,
        agent_record_id=agent_record_id,
        payload=payload,
    )


@pytest.mark.integration
def test_a_report_type_and_a_running_recipe_both_check(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, LearningRecipe())
    dispatcher.lifecycle.round_loop.stop()
    needs_step = {"required": ["metadata"], "properties": {"metadata": {"required": ["step"]}}}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            current = await asyncio.to_thread(dispatcher.lifecycle.registry.get_or_create, "s")
            assert current is not None and current.report_type is not None
            with dispatcher.lifecycle.access.locked("s") as current:
                scenario_recipe_runs(current).start("0" * 64, "weights", {}, report_schema=needs_step)
            contract = await (await client.get("/reef/scenarios/s/contract")).json()
            assert contract["report_schema"] == {"allOf": [current.report_type.json_schema(), needs_step]}
            for body, message in (
                ({"score": 1}, "metadata.step is required"),
                ({"metadata": {"step": 1}}, "score is"),
            ):
                answer = await client.post("/reef/report", headers={"x-reef-scenario": "s"}, json=body)
                assert answer.status == 400 and message in await answer.text()

    with closing(dispatcher):
        asyncio.run(run())


def test_scenario_contract_route_serves_the_report_types_schema(tmp_path) -> None:
    class Scored(Recipe):
        @property
        def report_type(self) -> type[Report]:
            return ScoredRolloutReport

    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        scenario_storage=SQLiteScenarioStorage(None),
        coordination=memory_coordination(),
        recipes=FixedRecipe(Scored()),
    ).start()
    dispatcher.lifecycle.registry.get_or_create("math")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.get("/reef/scenarios/math/contract")
            assert response.status == 200
            contract = await response.json()
            assert contract["report_schema"] == ScoredRolloutReport.json_schema()
            assert contract["jobs"] and "sample2job" not in contract and "processor" not in contract

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_declared_schema_is_enforced_at_ingress(dispatcher_stack) -> None:
    class ScoredRecipe(Recipe):
        @property
        def report_type(self) -> type[Report]:
            return ScoredRolloutReport

    dispatcher = dispatcher_stack.enter_context(report_dispatcher(ScoredRecipe(name="scored")))
    with pytest.raises(ReportValidationError, match="score must be a number"):
        dispatcher.records.accept_record(report_record("bad", {"score": "high"}))
    # A compliant report on the same scenario still lands.
    stored = dispatcher.records.accept_record(report_record("good", {"score": 1.0}))
    assert stored.agent_record_id == "good"
    scenario = dispatcher.lifecycle.registry.get_or_create("workload")
    assert scenario is not None
    assert scenario.trainer.pipeline.context.report_type is ScoredRolloutReport


def test_a_pipeline_refuses_a_report_that_breaks_the_recipes_schema() -> None:
    context = PipelineContext("discovery", report_type=StepReport)
    samples = StepSamples(context)
    processor = TrainingPipeline(
        context,
        samples=samples,
        jobs=StepJobData(context, None, None),
    )
    processor.push(
        AgentRecord.create(
            scenario="discovery",
            request_type=RequestType.INFERENCE,
            agent_record_id="inference-a",
            payload={},
        )
    )
    with pytest.raises(ReportValidationError, match="metadata"):
        processor.push(
            AgentRecord.create(
                scenario="discovery",
                request_type=RequestType.REPORT,
                agent_record_id="uncoordinated",
                payload={"score": 1.0, "references": ["inference-a"]},
            )
        )
