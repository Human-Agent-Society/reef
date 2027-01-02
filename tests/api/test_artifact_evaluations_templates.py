"""Artifact evaluations that wait for, build or reuse the sandbox templates of their tasks."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import CANCELLED_ERROR
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    rollout_item_id,
    template_item_id,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.evaluations import (
    EvaluationStateConflictError,
)
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    EnvironmentCallingLab,
    OwnerTemplates,
    PayloadReads,
    created,
    evaluating_server,
    finished,
    open_items,
    taken,
)
from tests.support.polling import async_wait_for_value, async_wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


@pytest.mark.integration
def test_an_evaluation_keeps_at_most_its_max_concurrent_rollouts_in_the_queue(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    def scored(item: WorkItem, value: float) -> None:
        queue.start(EVALUATIONS_QUEUE, item.id, "w")
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 2,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            assert accepted["request"]["task_names"] == ["add", "sort"]
            assert accepted["request"]["max_concurrent_rollouts"] == 2
            rollouts_route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}/rollouts"

            first, second = await open_items(queue, 2)
            listed = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
            assert [(row["task"], row["repeat"], row["state"]) for row in listed] == [
                ("add", 0, "queued"),
                ("add", 1, "queued"),
                ("sort", 0, "waiting"),
                ("sort", 1, "waiting"),
            ]
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == first.id
            states_seen: list[object] = []
            prefixes_seen: list[tuple[object, object]] = []
            read_items = queue.items

            def spy_items(*args: Any, id_prefix: Any = None, states: Any = None, **kwargs: Any) -> Any:
                states_seen.append(states)
                prefixes_seen.append((id_prefix, states))
                return read_items(*args, id_prefix=id_prefix, states=states, **kwargs)

            queue.items = spy_items
            running = await client.get(f"{rollouts_route}?limit=2&state=running&calls=false", headers=AUTH)
            page = await running.json()
            assert (page["total"], [row["state"] for row in page["rollouts"]]) == (1, ["assigned"])
            assert ("assigned", "running") in states_seen
            scored(first, 1.0)
            still_queued, third = await open_items(queue, 2)
            assert still_queued.id == second.id and third.id.endswith(":00001:00000")
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == second.id
            states_seen.clear()
            prefixes_seen.clear()
            running = await client.get(f"{rollouts_route}?limit=2&state=running&calls=false", headers=AUTH)
            page = await running.json()
            assert len(page["rollouts"]) == 1 and page["rollouts"][0]["score"] is None
            assert ("assigned", "running") in states_seen
            assert any(
                isinstance(prefix, str) and prefix.endswith(":00000:") and states == ("finished",)
                for prefix, states in prefixes_seen
            )
            assert page["task_means"] == {"0": 1.0}
            queue.items = read_items
            scored(second, 0.0)
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == third.id
            scored(third, 0.0)
            [last] = await open_items(queue, 1)
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == last.id
            scored(last, 1.0)

            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0, 0.0]},
                {"task": "sort", "scores": [0.0, 1.0]},
            ]
            assert "score_levels" not in answer["progress"]
            view = await client.get(f"{rollouts_route.removesuffix('/rollouts')}?score_levels=true", headers=AUTH)
            summary = (await view.json())["progress"]
            assert summary["score_levels"] == {"full": 2, "part": 0, "zero": 2, "failed": 0, "pending": 0}

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_on_e2b_adds_the_rollouts_of_each_task_whose_template_item_is_final(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    def scored(item: WorkItem, value: float) -> None:
        assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == item.id
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})

    async def run() -> None:
        # No worker runs: the test takes and ends each item itself.
        evaluations = assemble_evaluations(dispatcher)
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 2,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"

            # Each task has a template item first, and no rollout runs while the templates build.
            add_template, sort_template = await open_items(queue, 2, TASK_TEMPLATE_KIND)
            assert [item.payload["task_name"] for item in (add_template, sort_template)] == ["add", "sort"]
            assert queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND) == ()
            # A ready template of a later task starts its rollouts while the template of an earlier task builds.
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == add_template.id
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == sort_template.id
            queue.finish(EVALUATIONS_QUEUE, sort_template.id, "w", {})
            first, second = await open_items(queue, 2, EVALUATION_ROLLOUT_KIND)
            assert [(item.payload["task_name"], item.payload["repeat"]) for item in (first, second)] == [
                ("sort", 0),
                ("sort", 1),
            ]
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["task"], row["repeat"], row["state"]) for row in listed] == [
                ("add", 0, "waiting"),
                ("add", 1, "waiting"),
                ("sort", 0, "queued"),
                ("sort", 1, "queued"),
            ]
            # The rollouts of a task are a run of their own: the held rollouts of the later task do not make a
            # rollout of the earlier task, which waits for its template, a lost one.
            with pytest.raises(ValueError) as refusal:
                evaluations.run_again(
                    "s", evaluation_id, "retry", expected_attempts={rollout_item_id(evaluation_id, 0, 0): 1}
                )
            assert not isinstance(refusal.value, EvaluationStateConflictError)
            # The rollouts of the earlier task start once its template is ready and the limit lets them.
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            await asyncio.sleep(0.3)
            assert len(await open_items(queue, 2, EVALUATION_ROLLOUT_KIND)) == 2
            for item in (first, second):
                scored(item, 0.0)
            for item in await open_items(queue, 2, EVALUATION_ROLLOUT_KIND):
                scored(item, 1.0)

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0, 1.0]},
                {"task": "sort", "scores": [0.0, 0.0]},
            ]

    asyncio.run(run())


@pytest.mark.integration
def test_a_failed_template_item_still_adds_its_tasks_rollouts_and_a_cancel_ends_the_others(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            add_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            assert add_template.payload["task_name"] == "add"
            # The trial of a task whose build failed builds the template itself, so its failure is the rollout's.
            queue.fail(EVALUATIONS_QUEUE, add_template.id, "w", "aenv build of add failed", retryable=False)
            [rollout] = await open_items(queue, 1, EVALUATION_ROLLOUT_KIND)
            assert rollout.payload["task_name"] == "add"

            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/cancel", headers=AUTH)).status == 200
            sort_template = queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1))
            assert (sort_template.state, sort_template.error) == ("failed", CANCELLED_ERROR)

            # A resume builds the cancelled template again; the failed build of "add" stays failed.
            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            assert queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)).state == "queued"
            assert queue.read(EVALUATIONS_QUEUE, add_template.id).state == "failed"

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("rollout_kept", [True, False])
def test_a_resume_of_an_e2b_evaluation_needs_the_rollouts_of_the_tasks_before_its_first_template_item(
    dispatcher_stack, tmp_path: Path, rollout_kept: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            add_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            await async_wait_until(
                lambda: bool(queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND))
            )
            assert (await client.post(f"{route}/cancel", headers=AUTH)).status == 200
            # The template item of "add" goes, as after its retention or in an evaluation that ran "add" before Reef
            # had template items. Its rollout goes too when the retention deleted it.
            deleted = {add_template.id} if rollout_kept else {add_template.id, rollout_item_id(evaluation_id, 0, 0)}
            kept = [item.id for item in queue.items(EVALUATIONS_QUEUE, scenario="s") if item.id not in deleted]
            queue.maintenance.delete_final(finished_before=time.time() + 1, keep={EVALUATIONS_QUEUE: kept})
            resumed = await client.post(f"{route}/resume", headers=AUTH)
            if rollout_kept:
                assert resumed.status == 202, await resumed.text()
                assert queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)).state == "queued"
            else:
                assert resumed.status == 409, await resumed.text()

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_on_e2b_builds_the_templates_of_the_next_tasks_ahead(
    dispatcher_stack, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("reef.control.evaluations.settlement.scheduling.TEMPLATE_TASKS_AHEAD", 1)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            [add_template] = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=TASK_TEMPLATE_KIND)
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == add_template.id
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            # The rollout of "add" is added, and the window moves on to the template of "sort".
            await async_wait_until(
                lambda: queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)) is not None
            )
            [rollout] = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)
            assert rollout.payload["task_name"] == "add"
            assert queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)).state == "queued"

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_runs_while_an_outside_service_builds_its_template(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            route = f"/reef/scenarios/s/evaluations/{(await response.json())['evaluation_id']}"
            # Hold the scenario, so that control first sees the item after the whole check.
            with dispatcher.lifecycle.access.locked("s"):
                template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
                later = queue.current_time() + 600
                queue.give_back(EVALUATIONS_QUEUE, template.id, "w", available_at=later, deferred=True, claim=template)
            async with asyncio.timeout(10):
                while (await (await client.get(route, headers=AUTH)).json())["state"] != "running":
                    await asyncio.sleep(0.02)

    asyncio.run(run())


@pytest.mark.integration
def test_the_template_worker_builds_for_the_owner_of_the_scenarios_record_not_its_name(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    builder = OwnerTemplates()
    dispatcher.workers.add(
        TaskTemplateWorker(
            queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), builder, worker_id="evaluation-templates"
        )
    )

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            # The scenario's name says nothing of the owner whose data holds its tasks.
            artifact_id = await created(client, tmp_path, "add", owner="workspace-7")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            await async_wait_until(
                lambda: bool(queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND))
            )
            template = queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 0))
            assert (template.state, template.payload["owner"]) == ("finished", "workspace-7")
            assert builder.builds == [("workspace-7", "s", "add")]

    asyncio.run(run())


@pytest.mark.integration
def test_with_prepared_templates_required_a_failed_template_runs_no_trial_and_a_retry_builds_it_first(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    lab = EnvironmentCallingLab({"add": 1.0, "sort": 0.5})
    unprepared = "the templates of task 'add' were not prepared: the registry holds no image of task add"

    async def rollouts(client: TestClient, route: str) -> list[dict[str, Any]]:
        return (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]

    async def run() -> None:
        # No template worker runs: the test takes and ends each template item itself.
        server, _ = evaluating_server(dispatcher, lab, requires_prepared_templates=True)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "rollouts_per_task": 2,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            add_template = queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND])
            sort_template = queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND])
            assert [add_template.payload["task_name"], sort_template.payload["task_name"]] == ["add", "sort"]
            error = "the registry holds no image of task add"
            queue.fail(EVALUATIONS_QUEUE, add_template.id, "builder", error, retryable=False)
            queue.finish(EVALUATIONS_QUEUE, sort_template.id, "builder", {})

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": ["failed", "failed"]},
                {"task": "sort", "scores": [0.5, 0.5]},
            ]
            progress = answer["progress"]
            assert (progress["ended"], progress["scored"], progress["failed"]) == (4, 2, 2)
            # Each rollout of "add" reports the template's error and ran no trial, so nothing built its template.
            # Each trial of "sort" tells Reef's e2b class to build no template.
            add_rollouts = [view for view in await rollouts(client, route) if view["task"] == "add"]
            assert [(view["state"], view["attempt_count"], view["error"]) for view in add_rollouts] == [
                ("failed", 1, unprepared)
            ] * 2
            assert [task for task, _ in lab.trials] == ["sort", "sort"]
            assert all(environment["kwargs"]["builds_templates"] is False for _, environment in lab.trials)

            # A retry builds the template of "add" again; its rollouts wait until that build ends. The retry reads
            # no payload of all the rollouts or templates.
            reads = PayloadReads(queue)
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            assert reads.flags and not any(reads.flags)
            assert queue.read(EVALUATIONS_QUEUE, add_template.id).state == "queued"
            add_rollouts = [view for view in await rollouts(client, route) if view["task"] == "add"]
            assert [view["state"] for view in add_rollouts] == ["waiting", "waiting"]
            await asyncio.sleep(0.3)
            assert len(lab.trials) == 2
            assert queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND]).id == add_template.id
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "builder", {})

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0, 1.0]},
                {"task": "sort", "scores": [0.5, 0.5]},
            ]
            assert sorted(task for task, _ in lab.trials) == ["add", "add", "sort", "sort"]
            assert all(environment["kwargs"]["builds_templates"] is False for _, environment in lab.trials)

    asyncio.run(run())


@pytest.mark.integration
def test_with_prepared_templates_required_a_retry_that_waits_for_its_template_holds_back_no_ready_task(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def rollout_of(task: str) -> WorkItem:
        async def read() -> WorkItem | None:
            items = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)
            return next((item for item in items if item.payload["task_name"] == task), None)

        return await async_wait_for_value(read, message=f"the queue holds no rollout of {task!r}")

    async def states(client: TestClient, route: str) -> list[tuple[str, str]]:
        listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
        return [(row["task"], row["state"]) for row in listed]

    async def run() -> None:
        # No worker runs: the test takes and ends each item itself.
        evaluations = assemble_evaluations(dispatcher, requires_prepared_templates=True)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "max_concurrent_rollouts": 1,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            add_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            sort_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            assert [add_template.payload["task_name"], sort_template.payload["task_name"]] == ["add", "sort"]
            error = "the registry holds no image of task add"
            queue.fail(EVALUATIONS_QUEUE, add_template.id, "w", error, retryable=False)
            # The worker fails the rollout of a task whose templates were not prepared, as ``score`` does.
            add = await rollout_of("add")
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == add.id
            unprepared = f"the templates of task 'add' were not prepared: {error}"
            queue.fail(EVALUATIONS_QUEUE, add.id, "w", unprepared, retryable=False)

            # The retry builds the template of "add" again, and its rollout waits for that build.
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            assert queue.read(EVALUATIONS_QUEUE, add_template.id).state == "queued"
            # The template of "sort" is ready meanwhile: its rollout takes the one place, which the waiting retry
            # does not keep.
            queue.finish(EVALUATIONS_QUEUE, sort_template.id, "w", {})
            sort = await rollout_of("sort")
            assert await states(client, route) == [("add", "waiting"), ("sort", "queued")]

            # Once the template of "add" is ready, its retry waits for the place, and then runs.
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == add_template.id
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            await asyncio.sleep(0.3)
            assert await states(client, route) == [("add", "waiting"), ("sort", "queued")]
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == sort.id
            queue.finish(EVALUATIONS_QUEUE, sort.id, "w", {"score": RolloutScore(0.5).to_json()})
            assert (await taken(queue)).id == add.id
            queue.finish(EVALUATIONS_QUEUE, add.id, "w", {"score": RolloutScore(1.0).to_json()})

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0]},
                {"task": "sort", "scores": [0.5]},
            ]

    asyncio.run(run())
