"""The deployment's activation rule of a recipe file, and the evaluations and trajectory sets that a recipe class asks
Reef for. These tests end with the recipe classes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    ModelCallingLab,
    created,
    evaluating_server,
    finished,
    settings_of,
)
from tests.support.runtime_stubs import served_weights_live
from tests.support.upload_recipes import dispatcher_for

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluation_progress import CANCELLED_ERROR
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.operations.scored_rollouts import ScoredRolloutProcessor
from reef.control.recipe.base import Recipe
from reef.control.recipe.interface.decisions import StartEvaluation
from reef.control.recipe.interface.events import CallFinished
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.evaluation.activation import AlwaysActivate, NeverActivate, activation_reference
from reef.protocol.base import ReefError
from reef.storage.data.items import ItemConflictError
from reef.storage.data.queries import ItemFilter


@pytest.mark.integration
def test_a_scenario_activation_overrides_the_deployment_rule_and_applies_again_after_a_restart(
    tmp_path: Path,
) -> None:
    recipe = Recipe(activation=activation_reference({"module": "never"}))
    live = served_weights_live(ArtifactRuntime())
    (tmp_path / "initial").mkdir()
    # The in-memory repository keeps its registrations in its factory: a restart reuses it.
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(tmp_path, recipe, factory, live=live)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            active = await created(client, tmp_path, "add")
            assert await settings_of(client) == {
                "scenario": "s",
                # A scenario that runs no recipe of its own trains on training requests alone.
                "training_mode": "manual",
                "artifact_evaluation": None,
                "activation": None,
                "effective_activation": {"module": "never", "config": {}},
                "serving_config": {},
                "effective_serving_config": {"weights": {}},
                "served": {"weights": {active: 100}},
                "samples_config": {},
                "recipe": None,
                "model": None,
                "job_parameters": {"trajectory": {}, "task": {}},
            }
            rule = {"module": "always", "config": {}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": rule})
            assert response.status == 200, await response.text()
            assert await response.json() == {"scenario": "s", "activation": rule}
            settings = await settings_of(client)
            assert settings["activation"] == rule and settings["effective_activation"] == rule
            assert isinstance(dispatcher.lifecycle.registry.get_loaded("s").activation_rule, AlwaysActivate)

    asyncio.run(run())
    dispatcher.close()

    restarted = dispatcher_for(tmp_path, recipe, factory, live=live)

    async def after_restart() -> None:
        async with TestClient(TestServer(create_app(restarted, tokens=TOKEN))) as client:
            assert (await settings_of(client))["effective_activation"]["module"] == "always"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, AlwaysActivate)
            # null follows the deployment's rule again.
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": None})
            assert (await response.json())["activation"] is None
            settings = await settings_of(client)
            assert settings["activation"] is None and settings["effective_activation"]["module"] == "never"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, NeverActivate)
            missing = await client.get("/reef/scenarios/other/settings", headers=AUTH)
            assert missing.status == 404

    asyncio.run(after_restart())
    restarted.close()


@pytest.mark.unit
def test_a_scenario_under_a_deployment_evaluated_rule_without_artifact_evaluation_loads_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    evaluated = activation_reference({"module": "evaluated", "config": {"min_mean_score": 0.5}})
    dispatcher = dispatcher_for(
        tmp_path,
        Recipe(activation=evaluated),
        live=served_weights_live(ArtifactRuntime()),
    )
    with caplog.at_level("WARNING", logger="reef.control.scenario.registry"):
        dispatcher.lifecycle.registry.get_or_create("s", allow_implicit_creation=True)
    assert "activates no new artifact" in caplog.text
    with pytest.raises(ValueError, match="set artifact_evaluation"):
        dispatcher.settings.set_evaluation_and_activation("s", {"artifact_evaluation": None, "activation": None})
    dispatcher.close()


@pytest.mark.integration
def test_an_evaluation_that_a_recipe_asks_for_starts_once_and_gives_its_end_back(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.control.operations.recipe_calls.POLL_SECONDS", 0.05)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    calls = RecipeCalls()

    async def ended(trainer: str = "") -> CallFinished:
        for _ in range(600):
            taken = calls.take("s", trainer)
            if taken:
                (finished_call,) = taken
                return finished_call
            await asyncio.sleep(0.05)
        raise AssertionError("the call did not end")

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0, "sort": 0.0}))
        runner = RecipeCallRunner(dispatcher, calls, evaluations)
        async with TestClient(server) as client:
            runner.open()
            artifact_id = await created(client, tmp_path, "add", "sort")
            request = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            call = RecipeCall("s", "", StartEvaluation("round-1", request))
            calls.submit(call)
            first = await ended()
            assert first.call_id == "round-1" and first.error is None and first.result is not None
            assert first.result["mean_score"] == 0.5
            assert [task["task"] for task in first.result["evaluation"]["scores"]] == ["add", "sort"]
            stored = await finished(client, first.result["evaluation_id"])
            assert stored["state"] == "finished" and stored["mean_score"] == 0.5

            # The same call again, as after a restart of control, reads the first evaluation and starts no other.
            calls.submit(call)
            assert await ended() == first
            listed = await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json()
            assert [row["evaluation_id"] for row in listed["evaluations"]] == [first.result["evaluation_id"]]
            # Each read says which call of which trainer's recipe started it.
            summaries = await (await client.get("/reef/scenarios/s/evaluations?summary=true", headers=AUTH)).json()
            assert [row["recipe_call"] for row in summaries["evaluations"]] == [{"trainer": "", "call_id": "round-1"}]
            assert stored["recipe_call"] == {"trainer": "", "call_id": "round-1"}

            # Control gives a request that it refuses back as the call's error, to the trainer that asked.
            calls.submit(RecipeCall("s", "weights", StartEvaluation("round-2", {"harness": {"name": "terminus-2"}})))
            refused = await ended("weights")
            assert refused.call_id == "round-2" and refused.error is not None and "artifact_id" in refused.error
            assert runner.open_evaluations == {}
            await asyncio.to_thread(runner.close)

    asyncio.run(run())


@pytest.mark.integration
def test_reefs_processor_writes_the_rollouts_with_the_score_into_a_trajectory_set(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0, "sort": 0.0}))
        reads = evaluations.reads
        processor = ScoredRolloutProcessor(dispatcher.data.store, reads)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            request = {"evaluation_id": evaluation_id, "name": "rounds round 1", "min_score": 0.5}
            with pytest.raises(ValueError, match="is running"):
                await asyncio.to_thread(processor.start, "s", "s", "run-1", request)
            assert (await finished(client, evaluation_id))["state"] == "finished"

            # A subagent's conversation is a second trajectory of the same scored rollout.
            summary = EvaluationCallSummary(0, 0, 1, 1, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0)
            question = {"messages": [{"role": "user", "content": "check the sum"}]}
            reply = {"choices": [{"message": {"role": "assistant", "content": "correct"}}]}
            call = EvaluationCall(summary, question, reply)
            dispatcher.lifecycle.candidates.add_evaluation_call("s", evaluation_id, artifact_id, call)
            await asyncio.to_thread(processor.start, "s", "s", "run-1", request)
            result = processor.end("s", "s", "run-1")
            with pytest.raises(ReefError, match="ran in this process"):
                processor.end("s", "other", "run-1")
            restarted = ScoredRolloutProcessor(dispatcher.data.store, reads)
            await asyncio.to_thread(restarted.start, "s", "s", "run-1", request)
            assert restarted.end("s", "s", "run-1") == result
            assert result == {"set": result["set"], "read": 2, "kept": 1, "trajectory_count": 2}
            store = dispatcher.data.store
            (written,) = store.stored_sets.read("s", "trajectory_set", source_key="recipe-run:s:run-1")
            assert (written.name, written.attributes["title"]) == (result["set"], "rounds round 1")
            items = store.query("s", ItemFilter(kind="trajectory", trajectory_set=result["set"]))
            assert [item.content["extra"]["reef"]["evaluation"]["task"] for item in items] == ["add", "add"]
            assert len(items) == result["trajectory_count"], "a second start of the run writes no duplicate items"

            # Without min_score, every scored rollout stays; another run writes another set.
            create_calls = 0
            original_create = store.create

            def counting_create(owner, items):
                nonlocal create_calls
                create_calls += 1
                return original_create(owner, items)

            monkeypatch.setattr(store, "create", counting_create)
            await asyncio.to_thread(
                processor.start, "s", "s", "run-2", {"evaluation_id": evaluation_id, "name": "all"}
            )
            monkeypatch.undo()
            assert create_calls == 1
            everything = processor.end("s", "s", "run-2")
            assert (everything["read"], everything["kept"]) == (2, 2) and everything["set"] != result["set"]
            assert everything["trajectory_count"] == 3

            # A conflict of the last rollout refuses only its own items: the rollouts before it stay.
            creates: list[list[str]] = []

            def rollout_of_item(item_id: str) -> str:
                return item_id.rsplit(".", 1)[0]

            def conflicting_create(owner, items):
                creates.append([item.item_id for item in items])
                if any(rollout_of_item(item.item_id) == rollout_of_item(creates[0][-1]) for item in items):
                    raise ItemConflictError("a replay with other content")
                return original_create(owner, items)

            monkeypatch.setattr(store, "create", conflicting_create)
            conflict = {"evaluation_id": evaluation_id, "name": "conflict"}
            with pytest.raises(ItemConflictError):
                await asyncio.to_thread(processor.start, "s", "s", "run-conflict", conflict)
            monkeypatch.undo()
            (conflicting,) = store.stored_sets.read("s", "trajectory_set", source_key="recipe-run:s:run-conflict")
            stayed = store.query("s", ItemFilter(kind="trajectory", trajectory_set=conflicting.name), content=False)
            earlier = [
                item_id for item_id in creates[0] if rollout_of_item(item_id) != rollout_of_item(creates[0][-1])
            ]
            assert earlier and sorted(item.item_id for item in stayed) == sorted(earlier)

            # A group that fails where each of its rollouts does not, as a segment write can, writes each rollout.
            def failing_group(owner, items):
                if len({rollout_of_item(item.item_id) for item in items}) > 1:
                    raise OSError("the segment file is not writable")
                return original_create(owner, items)

            monkeypatch.setattr(store, "create", failing_group)
            grouped = {"evaluation_id": evaluation_id, "name": "grouped"}
            await asyncio.to_thread(processor.start, "s", "s", "run-group", grouped)
            monkeypatch.undo()
            assert processor.end("s", "s", "run-group")["trajectory_count"] == 3

            # A failed read of a later rollout also keeps the rollouts read before it.
            reconstruct = reads.iter_rollout_trajectories
            reconstructed: list[int] = []

            def failing_reconstruction(*args, **kwargs):
                reconstructed.append(len(reconstructed))
                if len(reconstructed) > 1:
                    raise OSError("the rollout's calls are not readable")
                return reconstruct(*args, **kwargs)

            monkeypatch.setattr(reads, "iter_rollout_trajectories", failing_reconstruction)
            with pytest.raises(OSError, match="not readable"):
                await asyncio.to_thread(
                    processor.start, "s", "s", "run-read", {"evaluation_id": evaluation_id, "name": "read"}
                )
            monkeypatch.undo()
            (partial,) = store.stored_sets.read("s", "trajectory_set", source_key="recipe-run:s:run-read")
            assert store.query("s", ItemFilter(kind="trajectory", trajectory_set=partial.name), content=False)

            for refused, message in (
                ({"evaluation_id": "none", "name": "x"}, "has no evaluation 'none'"),
                ({"evaluation_id": evaluation_id}, "name is the non-empty title"),
                ({"evaluation_id": evaluation_id, "name": "x", "min_score": "high"}, "min_score is a number"),
                ({"evaluation_id": evaluation_id, "name": "x", "steps": []}, "is {evaluation_id, name, min_score"),
            ):
                with pytest.raises(ValueError, match=message):
                    processor.start("s", "s", "run-3", refused)
            with pytest.raises(ReefError, match="ran in this process"):
                processor.end("s", "s", "run-3")

    asyncio.run(run())


@pytest.mark.integration
def test_recipe_cancels_only_its_existing_evaluation(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    calls = RecipeCalls()
    evaluations = assemble_evaluations(dispatcher)
    runner = RecipeCallRunner(dispatcher, calls, evaluations)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact = await created(client, tmp_path, "add", "sort")
            request = {"artifact_id": artifact, "harness": {"name": "terminus-2"}}
            runner.make(RecipeCall("s", "", StartEvaluation("trial", request)))
            [(scenario, evaluation_id)] = runner.open_evaluations
            runner.make(RecipeCall("s", "other", StartEvaluation("trial", request, cancel=True)))
            assert calls.take("s", "other")[0].error == "no evaluation matches this recipe call"
            assert [(scenario, evaluation_id)] == list(runner.open_evaluations)
            for _ in range(2):
                runner.make(RecipeCall("s", "", StartEvaluation("trial", request, cancel=True)))
                runner.end_evaluations()
                [end] = calls.take("s", "")
                assert end.cancelled_id == evaluation_id and end.error == CANCELLED_ERROR
            listed = await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json()
            assert [row["evaluation_id"] for row in listed["evaluations"]] == [evaluation_id]

    asyncio.run(run())
