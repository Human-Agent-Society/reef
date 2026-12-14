"""Read sample and grouped evaluation results through their business resource URLs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import quote

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from tests.support.queue_transport import headers, queue_server

from reef.core.values import JsonValue
from reef.evaluation.service.messages import EvaluationRollout, RolloutResult
from reef.samples.service.generating import GeneratedTasks, TaskWork


async def post_resource(
    client: ClientSession,
    server: TestServer,
    path: str,
    role: str,
    key: str,
    body: dict[str, JsonValue],
    status: int = 200,
) -> dict[str, JsonValue]:
    """Post one real HTTP request and return its checked object response."""
    response = await client.post(server.make_url("/internal/v1" + path), headers=headers(role, key), json=body)
    assert response.status == status, await response.text()
    value = await response.json()
    assert isinstance(value, dict)
    return value


def assignment_claim(assignment: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Use the server-issued assignment credential without its read-only expiry."""
    lease = assignment["lease"]
    assert isinstance(lease, dict)
    return {key: value for key, value in lease.items() if key != "expires_at"}


def rollout(scenario: str, evaluation_id: str, task_index: int, repeat: int) -> dict[str, JsonValue]:
    """A canonical rollout that needs no real sandbox for a transport test."""
    return EvaluationRollout.from_json(
        {
            "scenario": scenario,
            "evaluation_id": evaluation_id,
            "artifact_id": "artifact-1",
            "component": "weights",
            "task_index": task_index,
            "task_name": f"task-{task_index}",
            "repeat": repeat,
            "model": {"name": "demo", "adapter": None},
            "agent": {"name": "test-agent"},
            "sandbox": "docker",
            "selection": {"weights": "artifact-1"},
            "tree": None,
        }
    ).to_json()


def test_sample_generation_result_is_readable_before_and_after_completion(tmp_path: Path) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue), ClientSession() as client:
            generation_id = "generation-1"
            work = TaskWork("weights", "", "reef.samples.generated_tasks.samples:GeneratedTaskSamples", {}, None, 7)
            submitted = await post_resource(
                client,
                server,
                "/samples/generations",
                "control",
                "submit-generation",
                {
                    "generation_id": generation_id,
                    "scenario": "demo",
                    "operation": "generate_tasks",
                    **work.to_json(),
                },
                202,
            )
            result_path = server.make_url(f"/internal/v1/samples/generations/{generation_id}/results")
            pending = await client.get(result_path, headers=headers("control"))
            assert pending.status == 200, await pending.text()
            assert await pending.json() == {
                "generation_id": generation_id,
                "scenario": "demo",
                "status": "queued",
                "result": None,
                "error": None,
                "revision": submitted["revision"],
            }
            control = await post_resource(
                client, server, "/samples/generations/claim", "control", "claim-selection", {"worker_id": "control"}
            )
            assert control["assignments"] == []
            claimed = await post_resource(
                client,
                server,
                "/samples/generations/claim",
                "samples",
                "claim-generation",
                {"worker_id": "sample-worker"},
            )
            assignments = claimed["assignments"]
            assert isinstance(assignments, list) and len(assignments) == 1
            assignment = assignments[0]
            assert isinstance(assignment, dict)
            claim = assignment_claim(assignment)
            await post_resource(
                client,
                server,
                f"/samples/generations/{generation_id}/complete",
                "samples",
                "wrong-generation",
                {"claim": claim, "result": GeneratedTasks(8, True, "").to_json()},
                422,
            )
            result = GeneratedTasks(7, True, "").to_json()
            completed = await post_resource(
                client,
                server,
                f"/samples/generations/{generation_id}/complete",
                "samples",
                "complete-generation",
                {"claim": claim, "result": result},
            )
            response = await client.get(result_path, headers=headers("control"))
            assert response.status == 200, await response.text()
            assert await response.json() == {
                "generation_id": generation_id,
                "scenario": "demo",
                "status": "finished",
                "result": result,
                "error": None,
                "revision": completed["revision"],
            }
            assert queue.read("samples", generation_id).result == result

    asyncio.run(run())


def test_evaluation_results_page_only_exact_evaluation_and_scenario(tmp_path: Path) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue), ClientSession() as client:
            evaluation_id = "evaluation-1"
            definitions = (
                ("demo", evaluation_id, 0, 0, "rollout"),
                ("demo", evaluation_id + ":child", 0, 0, "rollout"),
                ("demo", evaluation_id, 0, 1, "rollout"),
                ("demo", evaluation_id + ":child", 1, 0, "rollout"),
                ("demo", evaluation_id, 1, 0, "rollout"),
                ("other", evaluation_id, 99, 0, "rollout"),
                ("demo", evaluation_id, 0, 0, "template"),
            )
            expected_ids = []
            submissions = {}
            for index, (scenario, name, task_index, repeat, operation) in enumerate(definitions):
                body = {"operation": operation, **rollout(scenario, name, task_index, repeat)}
                submitted = await post_resource(
                    client, server, "/evaluations", "control", f"submit-{index}", body, 202
                )
                item_id = submitted["rollout_id"]
                assert isinstance(item_id, str)
                submissions[item_id] = (scenario, name, task_index, operation)
                if scenario == "demo" and name == evaluation_id and operation == "rollout":
                    expected_ids.append(item_id)
            claimed = await post_resource(
                client,
                server,
                "/evaluations/claim",
                "evaluation",
                "claim-rollouts",
                {"worker_id": "evaluation-worker", "operations": ["rollout", "template"], "limit": 16},
            )
            assignments = claimed["assignments"]
            assert isinstance(assignments, list) and len(assignments) == len(definitions)
            for index, assignment in enumerate(assignments):
                assert isinstance(assignment, dict)
                item_id = assignment["rollout_id"]
                assert isinstance(item_id, str)
                scenario, name, task_index, operation = submissions[item_id]
                claim = assignment_claim(assignment)
                failed = scenario == "demo" and name == evaluation_id and task_index == 1 and operation == "rollout"
                if failed:
                    body = {
                        "claim": claim,
                        "error": {"code": "sandbox_error", "message": "sandbox stopped", "retryable": False},
                    }
                else:
                    result = (
                        {} if operation == "template" else RolloutResult.from_json({"score": index / 10}).to_json()
                    )
                    body = {"claim": claim, "result": result}
                action = "fail" if failed else "complete"
                await post_resource(
                    client,
                    server,
                    f"/evaluations/{quote(item_id, safe='')}/{action}",
                    "evaluation",
                    f"finish-{index}",
                    body,
                )

            path = server.make_url(f"/internal/v1/evaluations/{evaluation_id}/results")
            first = await client.get(
                path, headers=headers("control"), params={"scenario": "demo", "after_sequence": "0", "limit": "100"}
            )
            assert first.status == 200, await first.text()
            grouped = await first.json()
            assert grouped["evaluation_id"] == evaluation_id and grouped["scenario"] == "demo"
            assert [item["rollout_id"] for item in grouped["items"]] == expected_ids
            assert grouped["has_more"] is False
            assert [(item["task_index"], item["repeat"]) for item in grouped["items"]] == [(0, 0), (0, 1), (1, 0)]
            assert grouped["items"][-1]["status"] == "failed"
            assert grouped["items"][-1]["error"] == "sandbox stopped"
            assert grouped["items"][-1]["result"] is None
            for item in grouped["items"]:
                stored = queue.read("evaluations", item["rollout_id"])
                assert item["result"] == stored.result and item["revision"] == stored.changed_sequence

            cursor = 0
            paged = []
            for page_number in range(3):
                response = await client.get(
                    path,
                    headers=headers("control"),
                    params={"scenario": "demo", "after_sequence": str(cursor), "limit": "1"},
                )
                assert response.status == 200, await response.text()
                page = await response.json()
                assert len(page["items"]) == 1 and page["next_sequence"] > cursor
                paged.extend(page["items"])
                cursor = page["next_sequence"]
                assert page["has_more"] is (page_number < 2)
            assert paged == grouped["items"]
            other = await client.get(path, headers=headers("control"), params={"scenario": "other"})
            assert other.status == 200, await other.text()
            other_result = await other.json()
            assert len(other_result["items"]) == 1 and other_result["items"][0]["task_index"] == 99

    asyncio.run(run())
