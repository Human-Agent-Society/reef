"""Serving request and route transactions over the authenticated Data Service API."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy
from aiohttp import ClientSession

from reef.control.workers.served_models import ControlInstance, ServedModelsPublisher
from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation.policy import PolicyModel
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import EvaluationRollout, candidate_work
from reef.core.work.inference import WITHDRAWAL, ScenarioModel, ServePayload, ServeRequest, ServeResult
from reef.core.work.queue import NewWork
from reef.data.serving_client import RemoteServingRequests
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.store import Coordination
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.served_models import SQLServedModels
from tests.support.queue_transport import headers, queue_server, remote
from tests.support.serving import published_round, take_inference_owner

A0_ROUTE = ServedArtifact("a0", "http://engine:8000", "demo-a0")
A1_ROUTE = ServedArtifact("a1", "http://engine:8000", "demo-a1")


def selection(artifact: str, *, redeploy: int | None = None) -> ServePayload:
    return ServePayload(
        ServeRequest(artifact, ArtifactSelection({"weights": artifact}), (), {}, {}, redeploy=redeploy)
    )


@pytest.mark.parametrize("database_error", [-3600.0, 3600.0])
def test_a_request_under_a_live_lease_passes_whatever_the_clock_of_the_data_host_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, database_error: float
) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue):
            monkeypatch.setattr(queue.database, "current_time", lambda: time.time() + database_error)
            lease = SQLControlLease(queue.database)
            holder = lease.acquire("control-1")
            assert holder is not None
            with closing(remote(server, "control")) as control_queue:
                request = RemoteServingRequests(control_queue).request
                item = await asyncio.to_thread(request, "demo", selection("a1"), control_lease_number=holder.number)
                assert item.state == "queued"
                lease.release("control-1")
                with pytest.raises(ControlLeaseConflictError):
                    await asyncio.to_thread(request, "demo", selection("a2"), control_lease_number=holder.number)

    asyncio.run(run())


def test_remote_serving_publishes_recovers_withdraws_and_completes_cleanup(tmp_path: Path) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue):
            lease = SQLControlLease(queue.database)
            holder = lease.acquire("control-1")
            assert holder is not None
            local = SQLServedModels(queue, lease)
            with (
                closing(remote(server, "control")) as control_queue,
                closing(remote(server, "inference")) as inference_queue,
            ):
                control = RemoteServingRequests(control_queue)
                inference = RemoteServingRequests(inference_queue)
                assert await asyncio.to_thread(control.current_request, "demo") is None
                selected = await asyncio.to_thread(
                    control.request, "demo", selection("a1"), control_lease_number=holder.number
                )
                unchanged = await asyncio.to_thread(
                    control.request, "demo", selection("a1"), control_lease_number=holder.number
                )
                assert unchanged.id == selected.id
                owner = await asyncio.to_thread(take_inference_owner, inference_queue, "worker")
                item = await asyncio.to_thread(inference_queue.take, "serving", "worker", {"serve"})
                assert item is not None
                route = ServedArtifact("a1", "http://engine:8000", "demo-a1")
                finished = await asyncio.to_thread(
                    inference.complete_request,
                    item,
                    "worker",
                    {"active": route},
                    serving_config={"temperature": 0.5},
                    stop_delay_seconds=0,
                    owner=owner,
                )
                assert finished.state == "finished"
                assert local.read(ScenarioModel("demo", "active")) == route
                assert local.read_serving_config("demo") == {"temperature": 0.5}
                local.write_traffic_weights("demo", {"a1": 1}, control_lease_number=holder.number)
                await asyncio.to_thread(
                    inference.recover_completed, owner, "worker", kept=[route], stop_delay_seconds=0
                )
                recovery = await asyncio.to_thread(control.current_request, "demo")
                assert recovery is not None and recovery.id != item.id and recovery.state == "queued"
                assert recovery.metadata["recovery"] is True
                assert local.read(ScenarioModel("demo", "active")) == route
                withdrawn = await asyncio.to_thread(
                    control.request, "demo", WITHDRAWAL, control_lease_number=holder.number
                )
                assert withdrawn.state == "finished" and withdrawn.result == {}
                assert queue.read("serving", recovery.id).state == "failed"
                assert local.read_scenario("demo") == {}
                assert local.read_serving_config("demo") == {}
                assert local.read_traffic_weights("demo") == {}
                stops = local.due_stops(time.time() + 1)
                assert len(stops) == 1 and stops[0].served == route
                await asyncio.to_thread(
                    inference_queue.append, NewWork("serving", "stop-1", "demo", "stop_serving", stops[0].to_json())
                )
                stop_item = await asyncio.to_thread(inference_queue.take, "serving", "worker", {"stop_serving"})
                assert stop_item is not None
                done = await asyncio.to_thread(inference.complete_stop, stop_item, "worker", stops[0], owner=owner)
                assert done.state == "finished" and not local.due_stops(time.time() + 1)
                lease.release("control-1")
                with pytest.raises(ControlLeaseConflictError):
                    await asyncio.to_thread(
                        control.request, "demo", selection("a2"), control_lease_number=holder.number
                    )
                assert (await asyncio.to_thread(control.current_request, "demo")).id == withdrawn.id

    asyncio.run(run())


def test_serving_idempotency_and_stale_owner_do_not_republish(tmp_path: Path) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue), ClientSession() as client:
            lease = SQLControlLease(queue.database)
            holder = lease.acquire("control-1")
            assert holder is not None
            local = SQLServedModels(queue, lease)
            path = server.make_url("/internal/v1/serving/request")
            body = {
                "scenario": "demo",
                "configuration": selection("a1", redeploy=1).to_json(),
                "control_lease_number": holder.number,
            }
            legacy = await client.post(
                path,
                headers=headers("control", "legacy-payload"),
                json={
                    "scenario": "demo",
                    "payload": body["configuration"],
                    "control_lease_number": holder.number,
                },
            )
            assert legacy.status == 422, await legacy.text()
            invalid = await client.post(
                path,
                headers=headers("control", "invalid-configuration"),
                json={**body, "configuration": {**body["configuration"], "unknown": True}},
            )
            assert invalid.status == 422, await invalid.text()
            assert queue.items("serving") == ()
            first = await client.post(path, headers=headers("control", "redeploy-once"), json=body)
            assert first.status == 200, await first.text()
            result = await first.json()
            assert not {"task", "reef", "queue", "kind", "message", "payload"} & result.keys()
            assert result["configuration"] == body["configuration"]
            assert result["status"] == "queued"
            assert result["serving_request_id"] == queue.items("serving")[0].id
            replay = await client.post(path, headers=headers("control", "redeploy-once"), json=body)
            assert replay.status == 200 and await replay.json() == result
            conflict = await client.post(
                path, headers=headers("control", "redeploy-once"), json={**body, "stop_delay_seconds": 1}
            )
            assert conflict.status == 409
            denied = await client.post(path, headers=headers("inference", "not-control"), json=body)
            assert denied.status == 403
            assert len(queue.items("serving")) == 1
            with closing(remote(server, "inference")) as inference_queue:
                inference = RemoteServingRequests(inference_queue)
                owner = await asyncio.to_thread(take_inference_owner, inference_queue, "worker")
                item = await asyncio.to_thread(inference_queue.take, "serving", "worker", {"serve"})
                assert item is not None
                queue.give_back("inference-owner", owner.id, "worker", claim=owner)
                replacement = queue.take("inference-owner", "replacement", {"inference-owner"})
                assert replacement is not None
                with pytest.raises(WorkLeaseLostError):
                    await asyncio.to_thread(
                        inference.complete_request,
                        item,
                        "worker",
                        {"active": ServedArtifact("a1", "http://engine:8000", "demo")},
                        serving_config={},
                        stop_delay_seconds=0,
                        owner=owner,
                    )
                assert local.read_scenario("demo") == {}
                assert queue.read("serving", item.id).state == "assigned"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("before", "models", "after"),
    [
        ({}, {"active": A1_ROUTE}, {}),
        ({"active": A0_ROUTE}, {"active": A1_ROUTE}, {"active": A1_ROUTE}),
        ({"active": A0_ROUTE}, {"active": A1_ROUTE, "a0": A0_ROUTE}, {"active": A0_ROUTE}),
        ({"active": A0_ROUTE}, {}, {"active": A0_ROUTE}),
    ],
    ids=["no-route", "route-replaced", "route-kept", "never-started"],
)
def test_superseded_serving_claim_publishes_only_when_it_drops_a_published_route(
    tmp_path: Path,
    before: dict[str, ServedArtifact],
    models: dict[str, ServedArtifact],
    after: dict[str, ServedArtifact],
) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue):
            lease = SQLControlLease(queue.database)
            holder = lease.acquire("control-1")
            assert holder is not None
            local = SQLServedModels(queue, lease)
            for name, route in before.items():
                local.write(ScenarioModel("demo", name), route, control_lease_number=holder.number)
            with (
                closing(remote(server, "control")) as control_queue,
                closing(remote(server, "inference")) as inference_queue,
            ):
                control = RemoteServingRequests(control_queue)
                inference = RemoteServingRequests(inference_queue)
                await asyncio.to_thread(control.request, "demo", selection("a1"), control_lease_number=holder.number)
                owner = await asyncio.to_thread(take_inference_owner, inference_queue, "worker")
                item = await asyncio.to_thread(inference_queue.take, "serving", "worker", {"serve"})
                assert item is not None
                newer = await asyncio.to_thread(
                    control.request, "demo", selection("a2"), control_lease_number=holder.number
                )
                result = await asyncio.to_thread(
                    inference.complete_request,
                    item,
                    "worker",
                    models,
                    serving_config={},
                    stop_delay_seconds=0,
                    owner=owner,
                )
                published = models if after == models else {}
                assert ServeResult.from_json(result.result).routes == published and result.state == "finished"
                assert local.read_scenario("demo") == after
                assert (await asyncio.to_thread(control.current_request, "demo")).id == newer.id
                stopped = {stop.served for stop in local.due_stops(time.time() + 1)}
                assert stopped == {*before.values(), *models.values()} - set(after.values())

    asyncio.run(run())


def test_failed_withdrawal_rolls_back_routes_work_and_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue), ClientSession() as client:
            lease = SQLControlLease(queue.database)
            holder = lease.acquire("control-1")
            assert holder is not None
            local = SQLServedModels(queue, lease)
            route = ServedArtifact("a1", "http://engine:8000", "demo")
            local.write(ScenarioModel("demo", "active"), route, control_lease_number=holder.number)
            original = SQLServedModels.write_serving_config

            def fail_after_routes(self, connection, counter, scenario, serving_config):
                original(self, connection, counter, scenario, serving_config)
                raise ValueError("injected failure after route withdrawal")

            path = server.make_url("/internal/v1/serving/request")
            body = {"scenario": "demo", "configuration": {}, "control_lease_number": holder.number}
            with monkeypatch.context() as patch:
                patch.setattr(SQLServedModels, "write_serving_config", fail_after_routes)
                failed = await client.post(path, headers=headers("control", "withdraw-once"), json=body)
                assert failed.status == 422, await failed.text()
            assert local.read_scenario("demo") == {"active": route}
            assert local.current_request("demo") is None
            assert queue.items("serving") == ()
            assert local.due_stops(time.time() + 1) == ()
            retried = await client.post(path, headers=headers("control", "withdraw-once"), json=body)
            assert retried.status == 200, await retried.text()
            response = await retried.json()
            assert response["status"] == "finished"
            assert local.read_scenario("demo") == {}
            assert len(queue.items("serving")) == 1
            replay = await client.post(path, headers=headers("control", "withdraw-once"), json=body)
            assert await replay.json() == response
            assert len(queue.items("serving")) == 1

    asyncio.run(run())


def test_candidate_completion_uses_canonical_result_without_a_message_wrapper(tmp_path: Path) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue), ClientSession() as client:
            queue.append(
                NewWork(
                    "serving",
                    "candidate-1",
                    "demo",
                    "serve_artifact",
                    {"selection": {"weights": "a1"}, "component": "weights"},
                )
            )
            with closing(remote(server, "inference")) as inference:
                item = await asyncio.to_thread(inference.take, "serving", "worker", ["serve_artifact"])
                assert item is not None
                _, claim = await asyncio.to_thread(inference.held_claim, "serving", item.id, "worker", item)
                path = server.make_url("/internal/v1/serving/requests/candidate-1/complete")
                for suffix, fields in (
                    ("legacy", {"message": {"kind": "serve_artifact", "result": {"served": None}}}),
                    ("extra-field", {"result": {"served": None, "unknown": True}}),
                ):
                    rejected = await client.post(
                        path, headers=headers("inference", suffix), json={"claim": claim, **fields}
                    )
                    assert rejected.status == 422, await rejected.text()
                    assert queue.read("serving", item.id).state == "assigned"
                completed = await client.post(
                    path, headers=headers("inference", "complete"), json={"claim": claim, "result": {"served": None}}
                )
                assert completed.status == 200, await completed.text()
                response = await completed.json()
                assert response["serving_request_id"] == item.id
                assert response["status"] == "finished"
                assert response["result"] == {"served": None}

    asyncio.run(run())


def test_control_owns_the_dedicated_start_across_the_queue_transport(tmp_path: Path) -> None:
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, queue):
            rollout = EvaluationRollout(
                "demo",
                "evaluation",
                "model",
                "weights",
                0,
                "add",
                0,
                PolicyModel("model"),
                {"name": "terminus-2"},
                "docker",
                {"weights": "model"},
                serving_config={"dedicated_evaluation": True},
            )
            work = candidate_work(rollout)
            with closing(remote(server, "control")) as control, closing(remote(server, "evaluation")) as worker:
                accepted = await asyncio.to_thread(control.append, work)
                assert accepted.payload == work.payload
                [pending] = await asyncio.to_thread(worker.read_items, work.queue, [work.id], payload=False)
                assert not pending.payload and pending.state == "queued"
                async with ClientSession() as client:
                    route = server.make_url("/internal/v1/serving/requests")
                    for role, request in [("evaluation", work), ("control", candidate_work(rollout, 1))]:
                        response = await client.post(
                            route,
                            headers=headers(role, "wrong-owner"),
                            json={
                                "scenario": "demo",
                                "operation": "candidate",
                                "serving_request_id": request.id,
                                "ordering_key": request.serial_key,
                                **request.payload,
                            },
                        )
                        assert response.status == 403, await response.text()
                    denied = await client.post(
                        server.make_url(f"/internal/v1/serving/requests/{work.id}/cancel"),
                        headers=headers("evaluation", "wrong-cancel"),
                        json={**worker.producer_body(accepted), "reason": "cancel"},
                    )
                    assert denied.status == 403
                cancelled = await asyncio.to_thread(control.cancel, work.queue, work.id, "cancel")
                assert cancelled.cancelled
                resumed = await asyncio.to_thread(control.retry, work.queue, work.id)
                assert resumed.state == "queued"
                assert len(queue.items(work.queue)) == 1

    asyncio.run(run())


def test_steady_state_publisher_round_writes_no_work_request_receipts(tmp_path: Path) -> None:
    class IdleInstance(ControlInstance):
        def control_lease_lost(self) -> None:
            return

    scenario = SimpleNamespace(
        name="demo",
        runtime=SimpleNamespace(serves_requests=True),
        serves=True,
        serving_config_refusal=None,
        published_artifacts=lambda: ("a1", ("a1",)),
        artifact_selection=lambda: ArtifactSelection({"weights": "a1"}),
        artifact_catalog=SimpleNamespace(served_beside=dict),
        served_serving_config=dict,
        named_model=None,
    )

    class SingleScenarioRegistry:
        def loaded_scenarios(self) -> tuple[SimpleNamespace, ...]:
            return (scenario,)

        def get_settled(self, name: str) -> SimpleNamespace | None:
            return scenario if name == "demo" else None

        @contextmanager
        def lock_for(self, name: str, *, blocking: bool = True) -> Iterator[bool]:
            # The publisher takes the scenario's registry lock before its own; one scenario, one thread here.
            yield True

    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue):
            lease = SQLControlLease(queue.database)
            local = SQLServedModels(queue, lease)
            with closing(remote(server, "control")) as control_queue:
                control = RemoteServingRequests(control_queue)
                store = Coordination(queue.database, control_queue, local, lease, serving_requests=control)
                publisher = ServedModelsPublisher(
                    SingleScenarioRegistry(),
                    store,
                    IdleInstance(),
                    instance_id="control-1",
                    stop_delay_seconds=60,
                )
                await asyncio.to_thread(publisher.acquire)
                assert await asyncio.to_thread(published_round, publisher)
                with queue.database.read() as connection:
                    initial_receipts = connection.execute(
                        sqlalchemy.select(sqlalchemy.func.count()).select_from(queue.database.tables.work_request)
                    ).scalar_one()
                assert initial_receipts == 1
                assert await asyncio.to_thread(published_round, publisher)
                with queue.database.read() as connection:
                    after_receipts = connection.execute(
                        sqlalchemy.select(sqlalchemy.func.count()).select_from(queue.database.tables.work_request)
                    ).scalar_one()
                assert after_receipts == 1

    asyncio.run(run())
