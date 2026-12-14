"""Exercise queue coordination through the Data Service over real loopback HTTP."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from urllib.parse import quote

import httpx
import pytest
from aiohttp.test_utils import TestClient
from tests.support.queue_transport import headers, queue_server, remote

from reef.core.values import JsonValue
from reef.execution.workers import QueueWorker
from reef.storage.coordination.queue_wire import work_item
from reef.storage.coordination.work_queue import (
    NewWork,
    WorkConflictError,
    WorkItem,
    WorkLeaseLostError,
    WorkLogLine,
    WorkQueue,
)
from reef.train.service.messages import JobPayload, JobResult, StoredCheckpoint
from reef.train.service.worker import JOB_KIND_CONTRACT

KIND = "training_job:tinker"


def job(item_id: str = "job:demo/round %2F 名称") -> NewWork:
    payload = JobPayload(
        "tinker",
        "snapshot:0",
        {"data_id": "data-1", "uri": "file:///data/job-1", "key": "job-1", "sample_count": 3, "kind": "trajectory"},
        {"learning_rate": 0.001},
        component="weights",
    )
    return JOB_KIND_CONTRACT.new_work("jobs", item_id, "demo", KIND, payload, serial_key="training:demo:weights")


def checkpoint() -> dict[str, JsonValue]:
    return StoredCheckpoint.from_json(
        {
            "step": 1,
            "path": "/worker/checkpoint-1",
            "content": "checkpoint-content-1",
            "metrics": {"loss": 0.5},
            "changed_parts": ["weights"],
        }
    ).to_json()


def submission(item: NewWork) -> dict[str, JsonValue]:
    return {
        "task_id": item.id,
        "scenario": item.scenario,
        "message": {"kind": item.kind, "payload": dict(item.payload)},
        "serial_key": item.serial_key,
        "max_attempts": 3,
    }


class CheckpointWorker(QueueWorker):
    """Run the real worker lifecycle, pausing after a typed checkpoint for Control to read it.

    Values: a jobs queue, a ready event and a finish event belong to one test.
    The events coordinate the test's reader; the queue holds all task state.
    """

    def __init__(self, queue: WorkQueue) -> None:
        super().__init__(queue, "jobs", [KIND], worker_id="training-worker")
        self.checkpoint_ready = threading.Event()
        self.finish_allowed = threading.Event()

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        payload = JOB_KIND_CONTRACT.payload_of(item)
        self.queue.append_progress("jobs", item.id, self.worker_id, checkpoint(), number=0, claim=item)
        self.checkpoint_ready.set()
        if not self.finish_allowed.wait(timeout=10):
            raise TimeoutError("Control did not finish reading the checkpoint")
        if lease_lost.is_set():
            raise WorkLeaseLostError("The checkpoint worker lost its claim")
        return JobResult({"trained_samples": payload.sample_count}).to_json()


class LostClaimReply(httpx.HTTPTransport):
    """Lose one successful claim reply after the real server has committed it.

    Values: keys records the idempotency keys of claim requests in send order.
    Only the first successful claim reply is replaced by a transport failure.
    """

    def __init__(self) -> None:
        super().__init__()
        self.keys: list[str] = []
        self.lost = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = super().handle_request(request)
        if request.url.path.endswith("/claims"):
            self.keys.append(request.headers["Idempotency-Key"])
            if response.status_code == 200 and not self.lost:
                self.lost = True
                response.read()
                response.close()
                raise httpx.ReadError("The committed claim reply was lost", request=request)
        return response


def test_control_worker_and_control_exchange_typed_work_over_http(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                queued = await asyncio.to_thread(control.append, job())
                worker = CheckpointWorker(training)
                execution = asyncio.create_task(asyncio.to_thread(worker.run_once))
                try:
                    assert await asyncio.to_thread(worker.checkpoint_ready.wait, 5)
                    running = await asyncio.to_thread(control.read, "jobs", queued.id)
                    assert running is not None and running.state == "running"
                    assert JOB_KIND_CONTRACT.progress_of(running)[0].checkpoint.content == "checkpoint-content-1"
                    assert running.result is None
                    changes = await asyncio.to_thread(control.read_changes, "jobs", queued.changed_sequence)
                    assert [item.id for item in changes] == [queued.id]
                    assert changes[0].progress == running.progress
                finally:
                    worker.finish_allowed.set()
                    assert await execution
                    await asyncio.to_thread(worker.stop)
                finished = await asyncio.to_thread(control.read, "jobs", queued.id)
                assert finished is not None and finished.state == "finished"
                assert JOB_KIND_CONTRACT.result_of(finished) == JobResult({"trained_samples": 3})
                assert finished.attempt_count == 1
                assert finished.changed_sequence > running.changed_sequence
                assert local.read("jobs", queued.id) == finished

    asyncio.run(run())


def test_lost_claim_reply_retries_the_same_durable_assignment(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            transport = LostClaimReply()
            with (
                closing(remote(server, "control")) as control,
                closing(remote(server, "training", transport=transport, retries=1)) as training,
            ):
                first = await asyncio.to_thread(control.append, job("first"))
                await asyncio.to_thread(control.append, replace(job("second"), serial_key="training:other"))
                taken = await asyncio.to_thread(training.take, "jobs", "worker-1", [KIND])
                assert taken is not None and taken.id == first.id
                assert taken.attempt_count == 1
                assert len(transport.keys) == 2 and transport.keys[0] == transport.keys[1]
                assert local.read("jobs", "second").state == "queued"
                await asyncio.to_thread(
                    training.finish, "jobs", taken.id, "worker-1", JobResult().to_json(), claim=taken
                )
                assert (await asyncio.to_thread(control.read, "jobs", first.id)).state == "finished"

    asyncio.run(run())


def test_worker_can_flush_logs_after_completion_but_cannot_replace_history(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                await asyncio.to_thread(control.append, job())
                claim = await asyncio.to_thread(training.take, "jobs", "worker-1", [KIND])
                assert claim is not None
                await asyncio.to_thread(training.start, "jobs", claim.id, "worker-1", claim=claim)
                first = WorkLogLine(0, 123.5, "INFO", "training", "step 1")
                second = replace(first, number=1, message="done")
                await asyncio.to_thread(training.append_log, "jobs", claim.id, 1, [first])
                done = await asyncio.to_thread(
                    training.finish, "jobs", claim.id, "worker-1", JobResult().to_json(), claim=claim
                )
                await asyncio.to_thread(training.append_log, "jobs", claim.id, 1, [first, second])
                with pytest.raises(WorkConflictError):
                    await asyncio.to_thread(
                        training.append_log, "jobs", claim.id, 1, [replace(first, message="other")]
                    )
                assert await asyncio.to_thread(control.read_log, "jobs", claim.id, 1, after=0) == (second,)
                assert local.read("jobs", claim.id) == done

    asyncio.run(run())


def test_control_cannot_coalesce_two_trainers_or_write_untyped_annotations(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control:
                payload = {"scenario": "demo", "component": "weights"}
                with pytest.raises(ValueError):
                    await asyncio.to_thread(
                        control.request,
                        "samples",
                        "demo",
                        "record_selection",
                        "record_selection:demo:harness",
                        payload,
                    )
                assert not local.items("samples")
                queued = await asyncio.to_thread(control.append, job())
                with pytest.raises(ValueError):
                    await asyncio.to_thread(control.write_metadata, "jobs", queued.id, "experiment", 0)
                assert local.read("jobs", queued.id) == queued

    asyncio.run(run())


def test_expired_claim_cannot_renew_or_overwrite_a_new_attempt_with_the_same_worker_id(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination", lease_seconds=2) as (server, local):
            with (
                closing(remote(server, "control")) as control,
                closing(remote(server, "training", lease_seconds=2)) as old_worker,
                closing(remote(server, "training", lease_seconds=2)) as new_worker,
            ):
                queued = await asyncio.to_thread(control.append, job())
                old = await asyncio.to_thread(old_worker.take, "jobs", "same-worker", [KIND])
                assert old is not None and old.lease_expires_at is not None
                await asyncio.sleep(max(0, old.lease_expires_at - time.time()) + 0.03)
                with pytest.raises(WorkLeaseLostError):
                    await asyncio.to_thread(old_worker.extend_lease, "jobs", old.id, "same-worker", claim=old)
                await asyncio.to_thread(new_worker.requeue_expired)
                current = await asyncio.to_thread(new_worker.take, "jobs", "same-worker", [KIND])
                assert current is not None and current.attempt_count == 2
                before = local.read("jobs", queued.id)
                with pytest.raises(WorkLeaseLostError):
                    await asyncio.to_thread(
                        old_worker.append_progress, "jobs", old.id, "same-worker", checkpoint(), number=0, claim=old
                    )
                with pytest.raises(WorkLeaseLostError):
                    await asyncio.to_thread(
                        old_worker.finish, "jobs", old.id, "same-worker", JobResult().to_json(), claim=old
                    )
                assert local.read("jobs", queued.id) == before
                await asyncio.to_thread(
                    new_worker.finish,
                    "jobs",
                    current.id,
                    "same-worker",
                    JobResult({"winner": 2}).to_json(),
                    claim=current,
                )
                assert (await asyncio.to_thread(control.read, "jobs", queued.id)).result == JobResult(
                    {"winner": 2}
                ).to_json()

    asyncio.run(run())


def test_service_roles_and_deployment_are_required_before_any_queue_mutation(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            body = submission(job())
            for changes, status in (
                ({"Authorization": "Bearer public-secret"}, 401),
                ({"Authorization": "Bearer wrong-secret"}, 401),
                ({"Authorization": "Bearer samples-secret"}, 403),
                ({"X-Reef-Deployment": "different-deployment"}, 403),
            ):
                response = await client.post(
                    "/internal/v1/queues/jobs/tasks", headers={**headers(), **changes}, json=body
                )
                assert response.status == status, await response.text()
                assert "error" in await response.json()
                assert local.items("jobs") == ()
            response = await client.post(
                "/internal/v1/queues/jobs/claims",
                headers=headers("samples"),
                json={"worker_id": "samples-1", "kinds": [KIND]},
            )
            assert response.status == 403
            assert local.items("jobs") == ()

    asyncio.run(run())


def test_rejected_submit_does_not_poison_the_idempotency_key_and_conflicting_replay_is_rejected(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            path = "/internal/v1/queues/jobs/tasks"
            body = submission(job())
            malformed = {**body, "message": {"kind": KIND, "payload": {"backend": "tinker"}}}
            response = await client.post(path, headers=headers(), json=malformed)
            assert response.status == 422, await response.text()
            assert local.items("jobs") == ()
            response = await client.post(path, headers=headers(), json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            response = await client.post(path, headers=headers(), json=body)
            assert response.status in (200, 202)
            assert await response.json() == accepted
            changed = {**body, "scenario": "other"}
            response = await client.post(path, headers=headers(), json=changed)
            assert response.status == 409, await response.text()
            assert len(local.items("jobs")) == 1
            assert local.read("jobs", job().id).scenario == "demo"
            with closing(remote(server, "control")) as control:
                for conflicting in (
                    replace(job(), scenario="other"),
                    replace(job(), payload={**job().payload, "parameters": {"learning_rate": 0.002}}),
                ):
                    with pytest.raises(WorkConflictError):
                        await asyncio.to_thread(control.append, conflicting)
            assert local.read("jobs", job().id).payload == job().payload

    asyncio.run(run())


def test_claim_receipt_and_credentials_survive_data_service_and_database_restart(tmp_path):
    async def run() -> None:
        path = tmp_path / "coordination"
        claim = {"worker_id": "worker-1", "kinds": [KIND], "limit": 1, "lease_seconds": 60}
        async with queue_server(path) as (server, local), TestClient(server) as client:
            response = await client.post("/internal/v1/queues/jobs/tasks", headers=headers(), json=submission(job()))
            assert response.status == 202, await response.text()
            response = await client.post(
                "/internal/v1/queues/jobs/claims", headers=headers("training", "durable-claim"), json=claim
            )
            assert response.status == 200, await response.text()
            first = await response.json()
            before = local.read("jobs", job().id)
        async with queue_server(path) as (server, local), TestClient(server) as client:
            response = await client.post(
                "/internal/v1/queues/jobs/claims", headers=headers("training", "durable-claim"), json=claim
            )
            assert response.status == 200, await response.text()
            assert await response.json() == first
            assert local.read("jobs", job().id) == before
            credential = {key: value for key, value in first["tasks"][0]["lease"].items() if key != "expires_at"}
            response = await client.post(
                f"/internal/v1/queues/jobs/tasks/{quote(job().id, safe='')}/complete",
                headers=headers("training", "finish-after-restart"),
                json={"claim": credential, "message": {"kind": KIND, "result": JobResult().to_json()}},
            )
            assert response.status == 200, await response.text()
            finished = local.read("jobs", job().id)
            assert finished.state == "finished" and finished.attempt_count == 1

    asyncio.run(run())


def test_expired_claim_receipt_cannot_allocate_another_task(tmp_path):
    async def run() -> None:
        async with (
            queue_server(tmp_path / "coordination", lease_seconds=1) as (server, local),
            TestClient(server) as client,
        ):
            for index, item in enumerate((job("first"), replace(job("second"), serial_key="training:other"))):
                response = await client.post(
                    "/internal/v1/queues/jobs/tasks", headers=headers(key=f"submit-{index}"), json=submission(item)
                )
                assert response.status == 202, await response.text()
            claim = {"worker_id": "worker-1", "kinds": [KIND], "limit": 1, "lease_seconds": 1}
            response = await client.post(
                "/internal/v1/queues/jobs/claims", headers=headers("training", "expired-claim"), json=claim
            )
            assert response.status == 200, await response.text()
            assigned = local.read("jobs", "first")
            assert assigned is not None and assigned.lease_expires_at is not None
            await asyncio.sleep(max(0, assigned.lease_expires_at - time.time()) + 0.03)
            response = await client.post(
                "/internal/v1/queues/jobs/claims", headers=headers("training", "expired-claim"), json=claim
            )
            assert response.status == 409, await response.text()
            assert (await response.json())["error"]["code"] == "lease_lost"
            assert local.read("jobs", "first") == assigned
            assert local.read("jobs", "second").attempt_count == 0

    asyncio.run(run())


def test_response_limit_rolls_back_completion_and_its_receipt(tmp_path, monkeypatch):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            response = await client.post("/internal/v1/queues/jobs/tasks", headers=headers(), json=submission(job()))
            assert response.status == 202, await response.text()
            response = await client.post(
                "/internal/v1/queues/jobs/claims",
                headers=headers("training", "claim"),
                json={"worker_id": "worker-1", "kinds": [KIND]},
            )
            assert response.status == 200, await response.text()
            assigned = (await response.json())["tasks"][0]
            before = local.read("jobs", job().id)
            body = {
                "claim": {key: value for key, value in assigned["lease"].items() if key != "expires_at"},
                "message": {"kind": KIND, "result": JobResult({"trained_samples": 3}).to_json()},
            }
            path = f"/internal/v1/queues/jobs/tasks/{quote(job().id, safe='')}/complete"
            with monkeypatch.context() as budget:
                budget.setattr("reef.api.routes.queues.MAX_REQUEST_BYTES", 512)
                response = await client.post(path, headers=headers("training", "complete"), json=body)
                assert response.status == 413, await response.text()
                assert (await response.json())["error"]["code"] == "limit_exceeded"
                assert local.read("jobs", job().id) == before
            response = await client.post(path, headers=headers("training", "complete"), json=body)
            assert response.status == 200, await response.text()
            completed = await response.json()
            response = await client.post(path, headers=headers("training", "complete"), json=body)
            assert response.status == 200, await response.text()
            assert await response.json() == completed
            finished = local.read("jobs", job().id)
            assert finished.state == "finished" and finished.attempt_count == 1
            assert finished.result == JobResult({"trained_samples": 3}).to_json()

    asyncio.run(run())


def test_invalid_worker_progress_and_control_cancellation_preserve_task_authority(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                await asyncio.to_thread(control.append, job())
                assigned = await asyncio.to_thread(training.take, "jobs", "worker-1", [KIND])
                assert assigned is not None
                before = local.read("jobs", assigned.id)
                malformed = {**checkpoint(), "step": "not-an-integer"}
                with pytest.raises(ValueError):
                    await asyncio.to_thread(
                        training.append_progress, "jobs", assigned.id, "worker-1", malformed, number=0, claim=assigned
                    )
                assert local.read("jobs", assigned.id) == before
                cancelled = await asyncio.to_thread(control.cancel, "jobs", assigned.id, "Scenario stopped")
                assert cancelled is not None and cancelled.state == "failed"
                assert cancelled.error == "Scenario stopped"
                with pytest.raises(WorkLeaseLostError):
                    await asyncio.to_thread(
                        training.finish, "jobs", assigned.id, "worker-1", JobResult().to_json(), claim=assigned
                    )
                assert local.read("jobs", assigned.id) == cancelled
                assert cancelled.result is None and not cancelled.progress

    asyncio.run(run())


def test_long_poll_allows_another_http_request_to_submit_work(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            poll = asyncio.create_task(
                client.post(
                    "/internal/v1/queues/jobs/claims",
                    headers=headers("training", "waiting-claim"),
                    json={"worker_id": "worker-1", "kinds": [KIND], "wait_seconds": 3},
                )
            )
            try:
                await asyncio.sleep(0.15)
                assert not poll.done()
                submitted = await asyncio.wait_for(
                    client.post("/internal/v1/queues/jobs/tasks", headers=headers(), json=submission(job())), timeout=2
                )
                assert submitted.status == 202, await submitted.text()
                claimed = await asyncio.wait_for(poll, timeout=2)
                assert claimed.status == 200, await claimed.text()
                tasks = (await claimed.json())["tasks"]
                assert len(tasks) == 1 and tasks[0]["task"]["task_id"] == job().id
                assert local.read("jobs", job().id).attempt_count == 1
            finally:
                if not poll.done():
                    poll.cancel()
                    await asyncio.gather(poll, return_exceptions=True)

    asyncio.run(run())


def test_inference_owner_rejects_an_append_that_bypasses_the_singleton(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            response = await client.post(
                "/internal/v1/queues/inference-owner/tasks",
                headers=headers("inference"),
                json={
                    "task_id": "rogue-owner",
                    "scenario": "inference",
                    "message": {"kind": "inference-owner", "payload": {}},
                    "serial_key": "inference-owner",
                    "mode": "append",
                },
            )
            assert response.status == 422, await response.text()
            assert local.items("inference-owner") == ()

    asyncio.run(run())


def test_bulk_http_reads_page_by_creation_or_change_sequence_and_bound_batches(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            with closing(remote(server, "control")) as control:
                submitted = [
                    await asyncio.to_thread(control.append, job(name)) for name in ("first", "second", "third")
                ]
                await asyncio.to_thread(control.cancel, "jobs", "first", "Scenario stopped")
            for action, sequence, expected in (
                ("search", "created_sequence", ["first", "second", "third"]),
                ("changes", "changed_sequence", ["second", "third", "first"]),
            ):
                path = f"/internal/v1/queues/jobs/tasks/{action}"
                response = await client.post(path, headers=headers(), json={"after_sequence": 0, "limit": 2})
                assert response.status == 200, await response.text()
                page = await response.json()
                items = [work_item(value) for value in page["items"]]
                assert [item.id for item in items] == expected[:2]
                assert page["has_more"] is True
                response = await client.post(
                    path, headers=headers(), json={"after_sequence": getattr(items[-1], sequence), "limit": 2}
                )
                assert response.status == 200, await response.text()
                page = await response.json()
                assert [work_item(value).id for value in page["items"]] == expected[2:]
                assert page["has_more"] is False
            path = "/internal/v1/queues/jobs/tasks/read-batch"
            response = await client.post(
                path, headers=headers(), json={"task_ids": ["first", "missing", "third", "first"]}
            )
            assert response.status == 200, await response.text()
            assert [work_item(value).id for value in (await response.json())["items"]] == ["first", "third", "first"]
            response = await client.post(path, headers=headers(), json={"task_ids": ["first"] * 200})
            assert response.status == 200, await response.text()
            assert len((await response.json())["items"]) == 200
            response = await client.post(path, headers=headers(), json={"task_ids": ["first"] * 201})
            assert response.status == 422, await response.text()
            assert [item.created_sequence for item in local.items("jobs")] == [
                item.created_sequence for item in submitted
            ]

    asyncio.run(run())


def test_release_returns_the_slot_and_control_can_retry_a_failed_attempt(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                await asyncio.to_thread(control.append, job())
                first = await asyncio.to_thread(training.take, "jobs", "worker-1", [KIND])
                assert first is not None
                released = await asyncio.to_thread(
                    training.give_back, "jobs", first.id, "worker-1", deferred=True, claim=first
                )
                assert released.state == "queued" and released.worker_id is None
                assert released.stopped_attempt_count == 1 and released.deferred_attempt_count == 1
                second = await asyncio.to_thread(training.take, "jobs", "worker-2", [KIND])
                assert second is not None and second.attempt_count == 2
                failed = await asyncio.to_thread(
                    training.fail, "jobs", second.id, "worker-2", "Backend unavailable", retryable=False, claim=second
                )
                assert failed.state == "failed" and failed.error == "Backend unavailable"
                retried = await asyncio.to_thread(control.retry, "jobs", first.id, keep_deferrals=True)
                assert retried is not None and retried.state == "queued"
                third = await asyncio.to_thread(training.take, "jobs", "worker-3", [KIND])
                assert third is not None and third.attempt_count == 3
                with pytest.raises(WorkLeaseLostError):
                    await asyncio.to_thread(training.extend_lease, "jobs", first.id, "worker-1", claim=first)
                finished = await asyncio.to_thread(
                    training.finish, "jobs", third.id, "worker-3", JobResult().to_json(), claim=third
                )
                assert finished.state == "finished" and finished.deferred_attempt_count == 1
                assert local.read("jobs", first.id) == finished

    asyncio.run(run())
