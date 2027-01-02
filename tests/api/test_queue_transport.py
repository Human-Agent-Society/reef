"""Exercise queue coordination through the Data Service over real loopback HTTP."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from functools import partial
from urllib.parse import quote

import httpx
import pytest
from aiohttp.test_utils import TestClient

from reef.control.workers.serving import QueueStartupReporter
from reef.core.http.data import task_incarnation, task_response, utc_time
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, STOP_REASON_METADATA
from reef.core.work.inference import StartupReport
from reef.core.work.jobs import JobPayload, JobResult, StoredCheckpoint
from reef.core.work.queue import NewWork, WorkItem, WorkLogLine
from reef.core.work.training import (
    FAILED_METRICS_KEY,
    JOB_KIND_CONTRACT,
    RECORD_UPLOADS_KEY,
    ExperimentRun,
    JobMetadata,
    job_records_content,
)
from reef.data.queue_requests import OVERSIZED_ITEM_ERROR
from reef.execution.workers import QueueWorker
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkBacklog, WorkConflictError, WorkLeaseLostError, WorkQueue
from reef.storage.data.sync import data_sync_key
from reef.storage.sql.coordination.work_queue_claims import SQLWorkClaims
from tests.support.queue_transport import expire_lease, headers, queue_server, remote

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
        "job_id": item.id,
        "scenario": item.scenario,
        **item.payload,
        "ordering_key": item.serial_key,
        "max_attempts": 3,
    }


def test_training_job_rest_contract_uses_business_inputs_and_flat_results(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            request = {
                "job_id": "readable-job",
                "scenario": "demo",
                "backend": "tinker",
                "start": "snapshot:0",
                "data": {
                    "data_id": "data-1",
                    "uri": "file:///data/job-1",
                    "key": "job-1",
                    "sample_count": 3,
                    "kind": "trajectory",
                },
                "parameters": {"learning_rate": 0.001},
                "component": "weights",
                "ordering_key": "training:demo:weights",
            }
            path = "/internal/v1/training/jobs"
            response = await client.post(path, headers=headers(), json=request)
            assert response.status == 202, await response.text()
            created = await response.json()
            expected_fields = {
                "job_id",
                "scenario",
                "job",
                "operation",
                "status",
                "incarnation",
                "revision",
                "ordering_key",
                "available_at",
                "created_at",
                "started_at",
                "ended_at",
                "attempt",
                "worker_id",
                "lease_expires_at",
                "run_scope",
                "failure_budget",
                "release_count",
                "deferral_count",
                "terminal_reason",
                "error",
                "result",
                "metadata",
                "progress",
                "progress_count",
                "submission_mode",
                "created_sequence",
                "changed_sequence",
            }
            assert set(created) == expected_fields
            assert created["job_id"] == "readable-job"
            assert created["job"] == job().payload
            assert created["operation"] == "tinker" and created["status"] == "queued"
            assert created["ordering_key"] == "training:demo:weights"
            assert created["result"] is None and created["progress"] == []
            assert created["failure_budget"] == {"max_attempts": 3, "charged_attempts": 0}
            assert created["revision"] == created["changed_sequence"] == created["created_sequence"]
            assert isinstance(created["created_at"], (int, float)) and created["created_at"] > 0
            assert created["started_at"] is None and created["ended_at"] is None

            response = await client.post(
                path + "/claim",
                headers=headers("training", "claim-readable"),
                json={"worker_id": "trainer-1", "backends": ["tinker"]},
            )
            assert response.status == 200, await response.text()
            claimed = await response.json()
            assert set(claimed) == {"assignments", "server_time", "poll_after_seconds"}
            (assignment,) = claimed["assignments"]
            assert set(assignment) == expected_fields | {"lease"}
            assert assignment["job"] == created["job"] and assignment["job_id"] == created["job_id"]
            assert assignment["status"] == "assigned" and assignment["attempt"] == 1
            assert assignment["worker_id"] == "trainer-1"
            assert set(assignment["lease"]) == {"token", "incarnation", "attempt", "worker_id", "expires_at"}
            claim = {name: value for name, value in assignment["lease"].items() if name != "expires_at"}
            resource = path + "/readable-job"
            response = await client.post(
                resource + "/start", headers=headers("training", "start-readable"), json={"claim": claim}
            )
            assert response.status == 200, await response.text()
            assert (await response.json())["status"] == "running"
            response = await client.post(
                resource + "/progress",
                headers=headers("training", "progress-readable"),
                json={"claim": claim, "number": 0, "progress": checkpoint()},
            )
            assert response.status == 200, await response.text()
            progressed = await response.json()
            assert progressed["progress"] == [checkpoint()] and progressed["progress_count"] == 1
            result = {"state": "finished", "metrics": {"trained_samples": 3}}
            body = {"claim": claim, "result": result}
            response = await client.post(
                resource + "/complete", headers=headers("training", "finish-readable"), json=body
            )
            assert response.status == 200, await response.text()
            completed = await response.json()
            assert set(completed) == expected_fields
            assert completed["status"] == "finished" and completed["result"] == result
            assert completed["progress"] == [checkpoint()]
            assert completed["worker_id"] is None and completed["lease_expires_at"] is None
            assert completed["revision"] > progressed["revision"]
            response = await client.get(resource, headers=headers())
            assert response.status == 200 and await response.json() == completed
            response = await client.post(
                resource + "/complete", headers=headers("training", "finish-readable"), json=body
            )
            assert response.status == 200 and await response.json() == completed

            minimal = {name: request[name] for name in ("scenario", "backend", "start", "data", "parameters")}
            response = await client.post(path, headers=headers(key="generated-job"), json=minimal)
            assert response.status == 202, await response.text()
            generated = await response.json()
            assert isinstance(generated["job_id"], str) and generated["job_id"]
            assert generated["job_id"] != created["job_id"]
            assert generated["job"]["component"] is None and generated["ordering_key"] is None
            response = await client.post(path, headers=headers(key="generated-job"), json=minimal)
            assert response.status == 202 and await response.json() == generated
            assert len(local.items("jobs")) == 2
            assert all(
                route.resource is None or not route.resource.canonical.startswith("/internal/v1/queues")
                for route in server.app.router.routes()
            )
            response = await client.get(
                "/internal/v1/queues/jobs/tasks/readable-job", headers={"Authorization": "Bearer public-secret"}
            )
            assert response.status == 404

    asyncio.run(run())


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
        if not self.finish_allowed.wait(timeout=60):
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
        if request.url.path.endswith("/claim"):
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
                    assert await asyncio.to_thread(worker.checkpoint_ready.wait, 30)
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
                await asyncio.to_thread(training.logs.append, "jobs", claim.id, 1, [first])
                done = await asyncio.to_thread(
                    training.finish, "jobs", claim.id, "worker-1", JobResult().to_json(), claim=claim
                )
                await asyncio.to_thread(training.logs.append, "jobs", claim.id, 1, [first, second])
                with pytest.raises(WorkConflictError):
                    await asyncio.to_thread(
                        training.logs.append, "jobs", claim.id, 1, [replace(first, message="other")]
                    )
                assert await asyncio.to_thread(control.logs.read, "jobs", claim.id, 1, after=0) == (second,)
                assert local.read("jobs", claim.id) == done

    asyncio.run(run())


def test_a_log_append_that_a_concurrent_append_overtakes_reports_the_conflict_and_keeps_none_of_it(
    tmp_path, monkeypatch
):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                await asyncio.to_thread(control.append, job())
                claim = await asyncio.to_thread(training.take, "jobs", "worker-1", [KIND])
                assert claim is not None
                line = WorkLogLine(0, 123.5, "INFO", "training", "step 1")
                following = replace(line, number=1, message="step 2")
                other = replace(line, message="other")
                real_append = local.logs.append

                def overtaken(queue, item_id, attempt, lines, **options):
                    # Another request with other content for the same number commits between the check and the write.
                    monkeypatch.setattr(local.logs, "append", real_append)
                    real_append(queue, item_id, attempt, [other], **options)
                    real_append(queue, item_id, attempt, lines, **options)

                monkeypatch.setattr(local.logs, "append", overtaken)
                with pytest.raises(WorkConflictError):
                    await asyncio.to_thread(training.logs.append, "jobs", claim.id, 1, [line, following])
                # The conflicting batch kept none of its lines, not even the new number after the conflict.
                assert await asyncio.to_thread(control.logs.read, "jobs", claim.id, 1) == (other,)

    asyncio.run(run())


def test_a_request_with_the_key_of_another_resource_and_untyped_annotations_are_refused(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control, closing(remote(server, "data")) as data:
                with pytest.raises(ValueError):
                    await asyncio.to_thread(
                        data.request,
                        "data_sync",
                        "demo",
                        "data_sync",
                        data_sync_key("demo", "other"),
                        {"owner": "acme"},
                    )
                assert not local.items("data_sync")
                queued = await asyncio.to_thread(control.append, job())
                with pytest.raises(ValueError):
                    await asyncio.to_thread(control.write_metadata, "jobs", queued.id, "experiment", 0)
                assert local.read("jobs", queued.id) == queued

    asyncio.run(run())


def test_training_record_selection_survives_remote_retention_and_restart(tmp_path):
    async def run():
        path = tmp_path / "coordination"
        async with queue_server(path) as (server, _):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                queued = await asyncio.to_thread(control.append, job())
                claim = await asyncio.to_thread(training.take, "jobs", "worker", [KIND])
                assert claim is not None
                with pytest.raises(ValueError):
                    await asyncio.to_thread(
                        control.write_metadata, "jobs", queued.id, RECORD_UPLOADS_KEY, {"1": "stored"}
                    )
                for invalid in ({"1": "stored"}, {"2": "uploading"}, {"1": "invalid"}):
                    with pytest.raises(ValueError):
                        await asyncio.to_thread(
                            training.write_metadata, "jobs", claim.id, RECORD_UPLOADS_KEY, invalid, lease=claim
                        )
                for state in ("uploading", "stored"):
                    await asyncio.to_thread(
                        training.write_metadata, "jobs", claim.id, RECORD_UPLOADS_KEY, {"1": state}, lease=claim
                    )
                await asyncio.to_thread(
                    training.finish, "jobs", claim.id, "worker", JobResult().to_json(), claim=claim
                )
                assert await asyncio.to_thread(control.maintenance.delete_final, finished_before=time.time() + 1) == 1

        async with queue_server(path) as (server, _):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                assert await asyncio.to_thread(control.read, "jobs", queued.id) is None
                with pytest.raises(PermissionError):
                    await asyncio.to_thread(training.job_records.retained, queued.scenario, queued.id)
                with pytest.raises(PermissionError):
                    await asyncio.to_thread(training.job_records.forget, queued.scenario)
                selected = await asyncio.to_thread(control.job_records.retained, queued.scenario, queued.id)
                assert selected == job_records_content(queued.id, created_sequence=queued.created_sequence, attempt=1)
                await asyncio.to_thread(control.job_records.forget, queued.scenario)
                assert await asyncio.to_thread(
                    control.job_records.retained, queued.scenario, queued.id
                ) == job_records_content(queued.id)

    asyncio.run(run())


def test_job_experiment_metadata_uses_the_same_parser_for_workers_and_producers(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local):
            with closing(remote(server, "control")) as control, closing(remote(server, "training")) as training:
                queued = await asyncio.to_thread(control.append, job())
                with pytest.raises(ValueError):
                    await asyncio.to_thread(control.write_metadata, "jobs", queued.id, "experiment", {})
                assert local.read("jobs", queued.id) == queued
                claim = await asyncio.to_thread(training.take, "jobs", "worker-1", [KIND])
                assert claim is not None
                with pytest.raises(ValueError):
                    await asyncio.to_thread(training.write_metadata, "jobs", claim.id, "experiment", {}, lease=claim)
                assert local.read("jobs", claim.id) == claim
                run = ExperimentRun("wandb", "training", "run-1")
                updated = await asyncio.to_thread(
                    training.write_metadata, "jobs", claim.id, "experiment", run.to_dict(), lease=claim
                )
                assert JobMetadata.of(updated).experiment == run
                cleared = await asyncio.to_thread(
                    training.write_metadata, "jobs", claim.id, "experiment", None, lease=claim
                )
                assert JobMetadata.of(cleared).experiment is None
                failed = await asyncio.to_thread(
                    training.fail, "jobs", claim.id, "worker-1", "retry later", retryable=False, claim=claim
                )
                with pytest.raises(ValueError):
                    await asyncio.to_thread(control.retry, "jobs", claim.id, metadata={"experiment": {}})
                assert local.read("jobs", claim.id) == failed
                retried = await asyncio.to_thread(
                    control.retry, "jobs", claim.id, metadata={"experiment": run.to_dict()}
                )
                assert retried.state == "queued" and JobMetadata.of(retried).experiment == run

    asyncio.run(run())


def test_expired_claim_cannot_renew_or_overwrite_a_new_attempt_with_the_same_worker_id(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            with (
                closing(remote(server, "control")) as control,
                closing(remote(server, "training")) as old_worker,
                closing(remote(server, "training")) as new_worker,
            ):
                queued = await asyncio.to_thread(control.append, job())
                old = await asyncio.to_thread(old_worker.take, "jobs", "same-worker", [KIND])
                assert old is not None and old.lease_expires_at is not None
                expire_lease(local, local.read("jobs", old.id))
                with pytest.raises(WorkLeaseLostError):
                    await asyncio.to_thread(old_worker.extend_lease, "jobs", old.id, "same-worker", claim=old)
                await asyncio.to_thread(new_worker.maintenance.requeue_expired)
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
                ({"Authorization": "Bearer harness-secret"}, 403),
                ({"X-Reef-Deployment": "different-deployment"}, 403),
            ):
                response = await client.post("/internal/v1/training/jobs", headers={**headers(), **changes}, json=body)
                assert response.status == status, await response.text()
                assert "error" in await response.json()
                assert local.items("jobs") == ()
            response = await client.post(
                "/internal/v1/training/jobs/claim",
                headers=headers("harness"),
                json={"worker_id": "harness-1", "backends": ["tinker"]},
            )
            assert response.status == 403
            assert local.items("jobs") == ()

    asyncio.run(run())


def test_rejected_submit_does_not_poison_the_idempotency_key_and_conflicting_replay_is_rejected(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            path = "/internal/v1/training/jobs"
            body = submission(job())
            malformed = {**body, "data": {"sample_count": "three"}}
            response = await client.post(path, headers=headers(), json=malformed)
            assert response.status == 422, await response.text()
            assert local.items("jobs") == ()
            response = await client.post(path, headers=headers(), json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            response = await client.post(path, headers=headers(), json=body)
            assert response.status == 202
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
        claim = {"worker_id": "worker-1", "backends": ["tinker"], "limit": 1, "lease_seconds": 60}
        async with queue_server(path) as (server, local), TestClient(server) as client:
            response = await client.post("/internal/v1/training/jobs", headers=headers(), json=submission(job()))
            assert response.status == 202, await response.text()
            response = await client.post(
                "/internal/v1/training/jobs/claim", headers=headers("training", "durable-claim"), json=claim
            )
            assert response.status == 200, await response.text()
            first = await response.json()
            before = local.read("jobs", job().id)
        async with queue_server(path) as (server, local), TestClient(server) as client:
            response = await client.post(
                "/internal/v1/training/jobs/claim", headers=headers("training", "durable-claim"), json=claim
            )
            assert response.status == 200, await response.text()
            assert await response.json() == first
            assert local.read("jobs", job().id) == before
            credential = {key: value for key, value in first["assignments"][0]["lease"].items() if key != "expires_at"}
            response = await client.post(
                f"/internal/v1/training/jobs/{quote(job().id, safe='')}/complete",
                headers=headers("training", "finish-after-restart"),
                json={"claim": credential, "result": JobResult().to_json()},
            )
            assert response.status == 200, await response.text()
            finished = local.read("jobs", job().id)
            assert finished.state == "finished" and finished.attempt_count == 1

    asyncio.run(run())


def test_expired_claim_receipt_cannot_allocate_another_task(tmp_path):
    async def run() -> None:
        async with (
            queue_server(tmp_path / "coordination") as (server, local),
            TestClient(server) as client,
        ):
            for index, item in enumerate((job("first"), replace(job("second"), serial_key="training:other"))):
                response = await client.post(
                    "/internal/v1/training/jobs", headers=headers(key=f"submit-{index}"), json=submission(item)
                )
                assert response.status == 202, await response.text()
            claim = {"worker_id": "worker-1", "backends": ["tinker"], "limit": 1, "lease_seconds": 60}
            response = await client.post(
                "/internal/v1/training/jobs/claim", headers=headers("training", "expired-claim"), json=claim
            )
            assert response.status == 200, await response.text()
            assigned = expire_lease(local, local.read("jobs", "first"))
            response = await client.post(
                "/internal/v1/training/jobs/claim", headers=headers("training", "expired-claim"), json=claim
            )
            assert response.status == 409, await response.text()
            assert (await response.json())["error"]["code"] == "lease_lost"
            assert local.read("jobs", "first") == assigned
            assert local.read("jobs", "second").attempt_count == 0

    asyncio.run(run())


def test_response_limit_rolls_back_completion_and_its_receipt(tmp_path, monkeypatch):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            response = await client.post("/internal/v1/training/jobs", headers=headers(), json=submission(job()))
            assert response.status == 202, await response.text()
            response = await client.post(
                "/internal/v1/training/jobs/claim",
                headers=headers("training", "claim"),
                json={"worker_id": "worker-1", "backends": ["tinker"]},
            )
            assert response.status == 200, await response.text()
            assigned = (await response.json())["assignments"][0]
            before = local.read("jobs", job().id)
            body = {
                "claim": {key: value for key, value in assigned["lease"].items() if key != "expires_at"},
                "result": JobResult({"trained_samples": 3}).to_json(),
            }
            path = f"/internal/v1/training/jobs/{quote(job().id, safe='')}/complete"
            with monkeypatch.context() as budget:
                budget.setattr("reef.data.queue_requests.MAX_REQUEST_BYTES", 512)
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
                    "/internal/v1/training/jobs/claim",
                    headers=headers("training", "waiting-claim"),
                    json={"worker_id": "worker-1", "backends": ["tinker"], "wait_seconds": 20},
                )
            )
            try:
                await asyncio.sleep(0.15)
                assert not poll.done()
                submitted = await asyncio.wait_for(
                    client.post("/internal/v1/training/jobs", headers=headers(), json=submission(job())), timeout=10
                )
                assert submitted.status == 202, await submitted.text()
                claimed = await asyncio.wait_for(poll, timeout=10)
                assert claimed.status == 200, await claimed.text()
                assignments = (await claimed.json())["assignments"]
                assert len(assignments) == 1 and assignments[0]["job_id"] == job().id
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
                "/internal/v1/serving/owners",
                headers=headers("inference"),
                json={
                    "owner_id": "rogue-owner",
                    "scenario": "inference",
                    "ordering_key": "inference-owner",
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
                path = f"/internal/v1/training/jobs/{action}"
                response = await client.post(path, headers=headers(), json={"after_sequence": 0, "limit": 2})
                assert response.status == 200, await response.text()
                page = await response.json()
                items = page["items"]
                assert [item["job_id"] for item in items] == expected[:2]
                assert page["has_more"] is True
                response = await client.post(
                    path, headers=headers(), json={"after_sequence": items[-1][sequence], "limit": 2}
                )
                assert response.status == 200, await response.text()
                page = await response.json()
                assert [value["job_id"] for value in page["items"]] == expected[2:]
                assert page["has_more"] is False
            path = "/internal/v1/training/jobs/read-batch"
            response = await client.post(path, headers=headers(), json={"ids": ["first", "missing", "third", "first"]})
            assert response.status == 200, await response.text()
            assert [value["job_id"] for value in (await response.json())["items"]] == ["first", "third", "first"]
            response = await client.post(path, headers=headers(), json={"ids": ["first"] * 200})
            assert response.status == 200, await response.text()
            assert len((await response.json())["items"]) == 200
            response = await client.post(path, headers=headers(), json={"ids": ["first"] * 201})
            assert response.status == 422, await response.text()
            assert [item.created_sequence for item in local.items("jobs")] == [
                item.created_sequence for item in submitted
            ]

    asyncio.run(run())


def test_a_backlog_over_http_counts_the_open_items_at_the_time_of_the_data_service(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            now = time.time()
            for name, serial_key, available_at in (
                ("held", None, now - 30),
                ("ready", "shared", now - 20),
                ("blocked", "shared", now - 20),
                ("later", None, now + 3600),
            ):
                local.append(replace(job(name), serial_key=serial_key, available_at=available_at))
            assert local.take("jobs", "training-1", [KIND]).id == "held"
            with closing(remote(server, "training")) as training:
                # The clock of this process says that no item is available yet, and the data service ignores it.
                found = await asyncio.to_thread(training.backlog, "jobs", now=now - 3600)
                age = found.oldest_ready_age_seconds
                assert found == WorkBacklog(1, 2, 1, age) and 20 <= age < 3600
                assert await asyncio.to_thread(training.backlog, "jobs", kinds=[]) == WorkBacklog(0, 0, 0, None)
            path = "/internal/v1/training/jobs/backlog"
            for role, body, status in (
                ("control", {"operations": ["slime"]}, 200),
                ("harness", {}, 403),
                ("control", {"scenario": "demo"}, 422),
                ("control", {"operations": "tinker"}, 422),
                ("control", {"operations": None}, 422),
            ):
                response = await client.post(path, headers=headers(role), json=body)
                assert response.status == status, await response.text()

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
                with pytest.raises(ValueError):
                    await asyncio.to_thread(
                        training.fail,
                        "jobs",
                        second.id,
                        "worker-2",
                        "Backend unavailable",
                        retryable=False,
                        claim=second,
                        metadata={"unregistered": {}},
                    )
                assert local.read("jobs", second.id) == second
                failed = await asyncio.to_thread(
                    training.fail,
                    "jobs",
                    second.id,
                    "worker-2",
                    "Backend unavailable",
                    retryable=False,
                    claim=second,
                    metadata={FAILED_METRICS_KEY: {"loss": 0.5}},
                )
                assert failed.state == "failed" and failed.error == "Backend unavailable"
                assert failed.metadata[FAILED_METRICS_KEY] == {"loss": 0.5}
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


def test_recovery_splits_a_batch_that_exceeds_the_response_budget(tmp_path, monkeypatch):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            jobs = []
            for number in range(3):
                work = job(f"job-{number}")
                payload = {**work.payload, "parameters": {"text": "x" * 3000}}
                local.append(replace(work, serial_key=None, payload=payload), now=1)
                jobs.append(local.take("jobs", f"training-{number}", [KIND], now=2))
            # Each resource fits on its own. Rolling back all three must not stall the reaper.
            monkeypatch.setattr("reef.data.queue_requests.MAX_REQUEST_BYTES", 5000)
            with closing(remote(server, "training")) as training:
                recovered = await asyncio.to_thread(training.maintenance.requeue_expired)
                assert [item.id for item in recovered] == [item.id for item in jobs]
                assert all(item.state == "queued" for item in recovered)
                assert await asyncio.to_thread(training.maintenance.requeue_expired) == ()
            assert local.items("jobs") == recovered

    asyncio.run(run())


def test_diagnostic_pages_require_the_original_allocation(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            created = local.append(job("diagnostics"))
            path = "/internal/v1/training/jobs/diagnostics"
            token = task_incarnation(created)
            assert (await client.get(path, headers=headers())).status == 200
            for endpoint in ("/progress", "/logs"):
                params = {"attempt": "1"} if endpoint == "/logs" else {}
                assert (await client.get(path + endpoint, params=params, headers=headers())).status == 422
                params["incarnation"] = token
                response = await client.get(path + endpoint, params=params, headers=headers())
                assert response.status == 200, await response.text()
            local.take("jobs", "reporter", [KIND])
            local.logs.append(
                "jobs",
                created.id,
                1,
                [
                    WorkLogLine(0, 1, "INFO", "test", "first"),
                    WorkLogLine(1, 2, "INFO", "test", "second"),
                ],
            )
            params = {"attempt": "1", "incarnation": token, "limit": "1"}
            page = await client.get(path + "/logs", params=params, headers=headers())
            result = await page.json()
            assert result["has_more"] and result["next_number"] == 0
            assert [line["message"] for line in result["lines"]] == ["first"]
            local.cancel("jobs", created.id, "test")
            local.maintenance.delete_final(finished_before=time.time() + 10)
            replacement = local.append(job("diagnostics"))
            assert task_incarnation(replacement) != token
            for endpoint in ("/progress", "/logs"):
                params = {"incarnation": token}
                if endpoint == "/logs":
                    params["attempt"] = "1"
                assert (await client.get(path + endpoint, params=params, headers=headers())).status == 409

    asyncio.run(run())


def test_explicit_cancellation_survives_reads_and_retry_clears_it(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            with closing(remote(server, "control")) as control:
                for identifier in ("single", "batch"):
                    local.append(job(identifier))
                cancelled = await asyncio.to_thread(control.cancel, "jobs", "single", "operator requested stop")
                assert cancelled.cancelled and task_response(cancelled)["terminal_reason"] == "cancelled"
                assert local.cancel_items("jobs", ["batch"], "arbitrary text") == 1
                for identifier in ("single", "batch"):
                    response = await client.get("/internal/v1/training/jobs/" + identifier, headers=headers())
                    assert (await response.json())["terminal_reason"] == "cancelled"
                    assert not local.retry("jobs", identifier).cancelled
                claim = local.take("jobs", "worker", [KIND])
                failed = local.fail("jobs", claim.id, "worker", "cancelled", retryable=False)
                assert task_response(failed)["terminal_reason"] == "permanent_error"

    asyncio.run(run())


def test_a_batch_cancel_sets_only_the_stop_reason_of_evaluation_items(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            local.append(NewWork(EVALUATIONS_QUEUE, "r1", "demo", EVALUATION_ROLLOUT_KIND, {}))
            local.write_metadata(EVALUATIONS_QUEUE, "r1", "kept", 1)
            local.append(job("j1"))
            stop = {STOP_REASON_METADATA: {"reason": "cancelled", "error": "stop"}}
            for path, body in (
                ("evaluations", {"ids": ["r1"], "metadata": {**stop, "other": 1}}),
                ("evaluations", {"ids": ["r1"], "metadata": {"other": 1}}),
                ("training/jobs", {"ids": ["j1"], "metadata": stop}),
            ):
                response = await client.post(
                    f"/internal/v1/{path}/cancel-batch", headers=headers(), json={**body, "reason": "stop"}
                )
                assert response.status == 422, await response.text()
            assert local.read(EVALUATIONS_QUEUE, "r1").state == local.read("jobs", "j1").state == "queued"
            with closing(remote(server, "control")) as control:
                changed = await asyncio.to_thread(
                    control.cancel_items, EVALUATIONS_QUEUE, ["r1"], "stop", metadata=stop
                )
            assert changed == 1 and local.read(EVALUATIONS_QUEUE, "r1").metadata == {"kept": 1, **stop}

    asyncio.run(run())


def test_oversized_sql_item_does_not_block_independent_claims_or_recovery(tmp_path, monkeypatch):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            large = job("large")
            local.append(replace(large, payload={**large.payload, "parameters": {"text": "x" * 9000}}), now=1)
            local.take("jobs", "expired", [KIND], now=2)
            local.append(job("blocked"))
            local.append(replace(job("independent"), serial_key="other"))
            monkeypatch.setattr("reef.data.queue_requests.MAX_REQUEST_BYTES", 5000)
            with closing(remote(server, "training")) as training:
                await asyncio.to_thread(training.maintenance.requeue_expired)
            assert local.read("jobs", "large").state == "queued"
            request = {"worker_id": "training", "backends": ["tinker"], "limit": 2}
            # The first claim ends the large item, which also held the item behind it with its ordering key.
            for key, assigned in (("first", []), ("first", []), ("second", ["blocked", "independent"])):
                response = await client.post(
                    "/internal/v1/training/jobs/claim", headers=headers("training", key), json=request
                )
                assert response.status == 200, await response.text()
                assert [row["job_id"] for row in (await response.json())["assignments"]] == assigned
            ended = local.read("jobs", "large")
            assert (ended.state, ended.error) == ("failed", OVERSIZED_ITEM_ERROR)
            assert local.read("jobs", "blocked").attempt_count == 1
            assert local.read("jobs", "independent").attempt_count == 1

    asyncio.run(run())


def test_startup_progress_resumes_after_an_ambiguous_write(tmp_path, monkeypatch):
    async def run():
        async with queue_server(tmp_path / "coordination") as (_, local):
            local.append(job("startup"))
            item = local.take("jobs", "worker", [KIND])
            local.start("jobs", item.id, "worker", claim=item)
            reporter = QueueStartupReporter(local, item, "worker")
            append = local.append_progress

            def lose_reply(*args, **kwargs):
                append(*args, **kwargs)
                raise TimeoutError("reply lost")

            first = StartupReport("artifact", "prepare", None, None, 1)
            second = StartupReport("artifact", "start", None, None, 2)
            # Each report is stored with the time of the queue, not with the one of the process that made it.
            monkeypatch.setattr(local.database, "current_time", lambda: item.created_at + 5)
            with monkeypatch.context() as patch:
                patch.setattr(local, "append_progress", lose_reply)
                reporter.add(first)
            reporter.add(second)
            stored = tuple(replace(report, at=item.created_at + 5).to_json() for report in (first, second))
            assert local.read("jobs", item.id).progress == stored

    asyncio.run(run())


def test_cancel_allows_progress_but_still_validates_the_revision_and_allocation(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            created = local.append(job("race"))
            assigned = local.take("jobs", "worker", [KIND])
            assert assigned.changed_sequence > created.changed_sequence
            path = "/internal/v1/training/jobs/race/cancel"
            body = {
                "incarnation": task_incarnation(created),
                "expected_revision": created.changed_sequence,
                "reason": "stopped",
            }
            for patch, status in [({"expected_revision": 0}, 422), ({"incarnation": "other"}, 409)]:
                response = await client.post(path, json={**body, **patch}, headers=headers())
                assert response.status == status
                assert local.read("jobs", "race") == assigned
            response = await client.post(path, json=body, headers=headers())
            assert response.status == 200, await response.text()
            assert (await response.json())["terminal_reason"] == "cancelled"
            assert local.read("jobs", "race").cancelled

    asyncio.run(run())


def test_a_replayed_claim_gives_no_lease_that_ended_while_the_item_was_read(tmp_path, monkeypatch):
    async def run() -> None:
        async with (
            queue_server(tmp_path / "coordination", lease_seconds=60) as (server, local),
            TestClient(server) as client,
        ):
            local.append(job())
            claim = partial(
                client.post,
                "/internal/v1/training/jobs/claim",
                headers=headers("training", "claim-once"),
                json={"worker_id": "w", "backends": ["tinker"]},
            )
            async with claim() as first:
                (assignment,) = (await first.json())["assignments"]
            async with claim() as again:
                (replayed,) = (await again.json())["assignments"]
                assert replayed["lease"] == assignment["lease"]
            read = local.read

            def slow_read(queue: str, item_id: str):
                item = read(queue, item_id)
                monkeypatch.setattr(local.database, "current_time", lambda: time.time() + 61)
                return item

            monkeypatch.setattr(local, "read", slow_read)
            async with claim() as late:
                assert late.status == 409, await late.text()

    asyncio.run(run())


@pytest.mark.parametrize("looks_taken", [1, 3, 5])
@pytest.mark.parametrize("fair_group", [{}, {"fair_group": "id_prefix"}])
def test_a_claim_finds_work_when_others_took_the_items_that_it_read(tmp_path, monkeypatch, looks_taken, fair_group):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            local.append_many([replace(job(f"group:{number:03}"), serial_key=None) for number in range(32 * 6)])
            read = SQLWorkClaims.next_ids
            looks = []

            def read_then_lose(claims, *args, **kwargs):
                found = read(claims, *args, **kwargs)
                looks.append(found)
                if len(looks) <= looks_taken:
                    for _ in found:
                        claims.take("jobs", "other", [KIND])
                return found

            monkeypatch.setattr(SQLWorkClaims, "next_ids", read_then_lose)
            reply = await client.post(
                "/internal/v1/training/jobs/claim",
                json={"worker_id": "w1", "backends": ["tinker"], "limit": 2, **fair_group},
                headers=headers("training", "claim"),
            )
            assert reply.status == 200, await reply.text()
            # After three looks the request reads under the lock, where nobody takes an item first.
            taken = 32 * min(looks_taken, 4)
            assert [entry["job_id"] for entry in (await reply.json())["assignments"]] == [
                f"group:{taken:03}",
                f"group:{taken + 1:03}",
            ]
            assert len(looks) == min(looks_taken, 3) + 1

    asyncio.run(run())


def test_claims_accept_and_validate_fair_group(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            local.append(replace(job("groupA:0"), serial_key=None), now=0)
            local.append(replace(job("groupA:1"), serial_key=None), now=1)
            local.append(replace(job("groupB:0"), serial_key=None), now=2)
            claim_path = "/internal/v1/training/jobs/claim"
            bad = await client.post(
                claim_path,
                json={"worker_id": "w1", "backends": ["tinker"], "fair_group": "unknown"},
                headers=headers("training", "claim-bad"),
            )
            assert bad.status == 422
            first = await client.post(
                claim_path,
                json={"worker_id": "w1", "backends": ["tinker"], "fair_group": "id_prefix"},
                headers=headers("training", "claim-1"),
            )
            assert first.status == 200, await first.text()
            assert (await first.json())["assignments"][0]["job_id"] == "groupA:0"
            second = await client.post(
                claim_path,
                json={"worker_id": "w1", "backends": ["tinker"], "fair_group": "id_prefix"},
                headers=headers("training", "claim-2"),
            )
            assert second.status == 200, await second.text()
            assert (await second.json())["assignments"][0]["job_id"] == "groupB:0"
            third = await client.post(
                claim_path,
                json={"worker_id": "w1", "backends": ["tinker"]},
                headers=headers("training", "claim-3"),
            )
            assert third.status == 200, await third.text()
            assert (await third.json())["assignments"][0]["job_id"] == "groupA:1"

    asyncio.run(run())


def test_a_claim_with_ids_takes_no_other_task(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            local.append(replace(job("first"), serial_key="s/weights"), now=0)
            local.append(replace(job("second"), serial_key="s/harness"), now=1)

            async def claim(name, job_ids):
                return await client.post(
                    "/internal/v1/training/jobs/claim",
                    json={"worker_id": "w1", "backends": ["tinker"], "job_ids": job_ids},
                    headers=headers("training", name),
                )

            assert (await claim("claim-bad", "second")).status == 422
            taken = await claim("claim-1", ["second"])
            assert taken.status == 200, await taken.text()
            assert [each["job_id"] for each in (await taken.json())["assignments"]] == ["second"]
            assert (await (await claim("claim-2", ["second"])).json())["assignments"] == []
            waiting = local.read("jobs", "first")
            assert (waiting.state, waiting.attempt_count) == ("queued", 0)

    asyncio.run(run())


def test_fail_accepts_retry_delay_and_requeue_at_back_over_http(tmp_path):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            first_created = local.append(replace(job("first"), serial_key=None), now=0)
            local.append(replace(job("second"), serial_key=None), now=1)
            claim_path = "/internal/v1/training/jobs/claim"
            claimed = await client.post(
                claim_path,
                json={"worker_id": "w1", "backends": ["tinker"]},
                headers=headers("training", "claim-fail"),
            )
            assert claimed.status == 200, await claimed.text()
            assignment = (await claimed.json())["assignments"][0]
            assert assignment["job_id"] == "first"
            claim = {name: value for name, value in assignment["lease"].items() if name != "expires_at"}
            fail_path = "/internal/v1/training/jobs/first/fail"
            bad_delay = await client.post(
                fail_path,
                json={
                    "claim": claim,
                    "error": {"code": "tmp", "message": "boom", "retryable": True},
                    "available_at": "not-a-timestamp",
                },
                headers=headers("training", "fail-bad-delay"),
            )
            assert bad_delay.status == 422
            bad_requeue = await client.post(
                fail_path,
                json={
                    "claim": claim,
                    "error": {"code": "tmp", "message": "boom", "retryable": True},
                    "requeue_at_back": "yes",
                },
                headers=headers("training", "fail-bad-requeue"),
            )
            assert bad_requeue.status == 422
            later = time.time() + 30.0
            failed = await client.post(
                fail_path,
                json={
                    "claim": claim,
                    "error": {"code": "tmp", "message": "boom", "retryable": True},
                    "available_at": utc_time(later),
                    "requeue_at_back": True,
                },
                headers=headers("training", "fail-ok"),
            )
            assert failed.status == 200, await failed.text()
            stored = local.read("jobs", "first")
            assert stored is not None and stored.state == "queued"
            assert abs(stored.available_at - later) < 1.0
            assert stored.created_sequence == first_created.created_sequence
            # Logs sent with the original created_sequence are still accepted after requeue_at_back.
            logs = await client.post(
                "/internal/v1/training/jobs/first/logs",
                json={
                    "claim": claim,
                    "created_sequence": first_created.created_sequence,
                    "lines": [
                        {"number": 0, "at": utc_time(time.time()), "level": "ERROR", "logger": "w", "message": "m"}
                    ],
                },
                headers=headers("training", "logs-ok"),
            )
            assert logs.status == 200, await logs.text()
            # second is claimed before first even when both are eligible.
            assert local.take("jobs", "w2", [KIND], now=later + 1).id == "second"
            assert local.take("jobs", "w2", [KIND], now=later + 1).id == "first"

    asyncio.run(run())


def test_oversized_claim_recovery_ends_only_the_oversized_item_after_requeue_at_back(tmp_path, monkeypatch):
    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            small = replace(job("small"), serial_key=None)
            large = replace(job("large"), serial_key=None)
            created_small = local.append(small, now=1)
            local.append(replace(large, payload={**large.payload, "parameters": {"text": "x" * 9000}}), now=2)
            taken = local.take("jobs", "w1", [KIND], now=3)
            assert taken is not None and taken.id == "small"
            requeued = local.fail(
                "jobs", "small", "w1", "retry", retryable=True, now=4, claim=taken, requeue_at_back=True
            )
            assert requeued.created_sequence == created_small.created_sequence
            monkeypatch.setattr("reef.data.queue_requests.MAX_REQUEST_BYTES", 5000)
            for key, assigned in (("ends-large", []), ("takes-small", ["small"])):
                response = await client.post(
                    "/internal/v1/training/jobs/claim",
                    headers=headers("training", key),
                    json={"worker_id": "w2", "backends": ["tinker"], "limit": 2},
                )
                assert response.status == 200, await response.text()
                assert [row["job_id"] for row in (await response.json())["assignments"]] == assigned
            assert local.read("jobs", "large").state == "failed"

    asyncio.run(run())


def test_read_logs_heartbeat_logs_and_idle_polls_skip_work_sequence_and_receipts(tmp_path):
    import sqlalchemy

    from reef.core.http.data import utc_time

    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local), TestClient(server) as client:
            seq_table = local.database.tables.queue_sequence
            req_table = local.database.tables.work_request

            def snapshot():
                with local.database.read() as conn:
                    seq = conn.execute(
                        sqlalchemy.select(seq_table.c.value).where(seq_table.c.queue == "jobs")
                    ).scalar()
                    receipts = conn.execute(
                        sqlalchemy.select(sqlalchemy.func.count()).select_from(req_table)
                    ).scalar_one()
                return seq, int(receipts)

            # Invalid body on an empty queue still returns 422 before short-circuiting.
            bad = await client.post(
                "/internal/v1/training/jobs/claim",
                headers=headers("training", "bad-claim"),
                json={"worker_id": "w1", "backends": ["tinker"], "limit": 99},
            )
            assert bad.status == 422
            before_idle = snapshot()
            idle_claim = await client.post(
                "/internal/v1/training/jobs/claim",
                headers=headers("training", "idle-claim"),
                json={"worker_id": "w1", "backends": ["tinker"], "limit": 1},
            )
            assert idle_claim.status == 200
            assert (await idle_claim.json())["assignments"] == []
            idle_requeue = await client.post(
                "/internal/v1/maintenance/requeue-expired",
                headers=headers("training", "idle-requeue"),
                json={},
            )
            assert idle_requeue.status == 200
            assert snapshot() == before_idle

            # Commit one claim so its receipt can still replay when the queue is empty again.
            created = local.append(job("hot"))
            claim_resp = await client.post(
                "/internal/v1/training/jobs/claim",
                headers=headers("training", "real-claim"),
                json={"worker_id": "w1", "backends": ["tinker"], "limit": 1},
            )
            assert claim_resp.status == 200
            after_claim = snapshot()
            assignment = (await claim_resp.json())["assignments"][0]
            claim = {name: value for name, value in assignment["lease"].items() if name != "expires_at"}
            replay = await client.post(
                "/internal/v1/training/jobs/claim",
                headers=headers("training", "real-claim"),
                json={"worker_id": "w1", "backends": ["tinker"], "limit": 1},
            )
            assert replay.status == 200
            assert (await replay.json())["assignments"][0]["job_id"] == "hot"
            # Heartbeat, logs, and read-logs take no queue counter and write no work_request row.
            hb = await client.post(
                "/internal/v1/training/jobs/hot/heartbeat",
                headers=headers("training", "hb-1"),
                json={"claim": claim},
            )
            assert hb.status == 200
            log_write = await client.post(
                "/internal/v1/training/jobs/hot/logs",
                headers=headers("training", "log-1"),
                json={
                    "claim": claim,
                    "created_sequence": created.created_sequence,
                    "lines": [
                        {"number": 0, "at": utc_time(time.time()), "level": "INFO", "logger": "w", "message": "ok"}
                    ],
                },
            )
            assert log_write.status == 200
            log_read = await client.get(
                "/internal/v1/training/jobs/hot/logs",
                params={"attempt": "1", "incarnation": task_incarnation(created)},
                headers=headers(),
            )
            assert log_read.status == 200
            assert snapshot() == after_claim

    asyncio.run(run())


def test_a_pending_template_keeps_its_deadline_across_the_data_service(tmp_path):
    from reef.core.work.evaluation import EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND, template_item_id
    from reef.evaluation.service.task_templates import TemplatePendingError
    from reef.evaluation.service.template_worker import TaskTemplateWorker
    from tests.support.rollout_worker import OpenEndpoints, TemplateBuilds, e2b_rollout

    class Builder(TemplateBuilds):
        async def build_for_version(self, owner, scenario, task_name, task_directory, *, task_digest):
            await self(task_directory)

    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    builder = Builder(TemplatePendingError(1), None)

    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local):
            local.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
            with closing(remote(server, "evaluation")) as evaluation:
                worker = TaskTemplateWorker(evaluation, OpenEndpoints(tmp_path / "tasks"), builder, worker_id="w")
                assert await asyncio.to_thread(worker.run_once)
                pending = local.read(EVALUATIONS_QUEUE, item_id)
                assert pending.state == "queued" and "is pending" in pending.error
                later = pending.available_at
                taken = local.take(EVALUATIONS_QUEUE, "other", [TASK_TEMPLATE_KIND], now=later)
                assert taken.attempt_deadline == pending.metadata["attempt_deadline"]["at"]

    asyncio.run(run())


def test_evaluation_attempts_metadata_validates_across_data_service_transport(tmp_path):
    from reef.core.evaluation.policy import PolicyModel
    from reef.core.work.evaluation import (
        ATTEMPTS_METADATA,
        CAPACITY_WAIT_ERROR,
        EVALUATION_ROLLOUT_KIND,
        EVALUATIONS_QUEUE,
        RETRY_WAIT_METADATA,
        EvaluationRollout,
        RolloutAttempt,
        recorded_attempt_metadata,
        rollout_attempts,
    )

    rollout = EvaluationRollout(
        "demo", "eval-1", "art-1", "weights", 0, "task-a", 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
    )

    async def run():
        async with queue_server(tmp_path / "coordination") as (server, local):
            local.append(
                NewWork(EVALUATIONS_QUEUE, rollout.item_id(), "demo", EVALUATION_ROLLOUT_KIND, rollout.to_json())
            )
            with (
                closing(remote(server, "evaluation")) as evaluation,
                closing(remote(server, "control")) as control,
            ):
                first = await asyncio.to_thread(
                    evaluation.take, EVALUATIONS_QUEUE, "eval-1", [EVALUATION_ROLLOUT_KIND]
                )
                assert first is not None and first.attempt_count == 1
                assert first.started_at is not None and first.attempt_started_at == first.started_at
                from reef.core.work.queue import ATTEMPT_STARTED_AT

                with pytest.raises(ValueError):
                    await asyncio.to_thread(
                        evaluation.give_back,
                        EVALUATIONS_QUEUE,
                        first.id,
                        "eval-1",
                        error=CAPACITY_WAIT_ERROR,
                        deferred=True,
                        claim=first,
                        metadata={ATTEMPT_STARTED_AT: {"attempt": 1, "at": 1.0}},
                    )
                bad_attempts = {"2": RolloutAttempt("deferred", error="future attempt").to_json()}
                with pytest.raises(ValueError):
                    await asyncio.to_thread(
                        evaluation.give_back,
                        EVALUATIONS_QUEUE,
                        first.id,
                        "eval-1",
                        error=CAPACITY_WAIT_ERROR,
                        deferred=True,
                        claim=first,
                        final=True,
                        metadata={RETRY_WAIT_METADATA: True, ATTEMPTS_METADATA: bad_attempts},
                    )
                good_attempts = recorded_attempt_metadata(
                    first,
                    1,
                    RolloutAttempt(
                        "deferred",
                        error="waiting for sandbox capacity: full",
                        started_at=first.attempt_started_at,
                        ended_at=10.0,
                    ),
                )
                parked = await asyncio.to_thread(
                    evaluation.give_back,
                    EVALUATIONS_QUEUE,
                    first.id,
                    "eval-1",
                    error=CAPACITY_WAIT_ERROR,
                    deferred=True,
                    claim=first,
                    final=True,
                    metadata={RETRY_WAIT_METADATA: True, ATTEMPTS_METADATA: good_attempts},
                )
                assert parked.started_at is None
                assert rollout_attempts(parked)[1].error == "waiting for sandbox capacity: full"
                assert rollout_attempts(parked)[1].started_at == first.attempt_started_at
                retried = await asyncio.to_thread(
                    control.retry,
                    EVALUATIONS_QUEUE,
                    parked.id,
                    keep_deferrals=True,
                    metadata={RETRY_WAIT_METADATA: False},
                )
                assert retried is not None and rollout_attempts(retried)[1].outcome == "deferred"

    asyncio.run(run())


@pytest.mark.integration
def test_only_control_drops_the_payload_of_a_final_item_over_http(tmp_path):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, _), TestClient(server) as client:
            with closing(remote(server, "control")) as control:
                await asyncio.to_thread(control.append, job("a"))
                assert not await asyncio.to_thread(control.maintenance.drop_payload, "jobs", "a")
                await asyncio.to_thread(control.cancel, "jobs", "a", "Scenario stopped")
                path, body = "/internal/v1/maintenance/drop-payload", {"resource": "/training/jobs", "id": "a"}
                refused = await client.post(path, headers=headers("training", "drop"), json=body)
                assert refused.status == 403, await refused.text()
                unknown = await client.post(path, headers=headers(), json={**body, "resource": "/unknown"})
                assert unknown.status == 422, await unknown.text()
                assert await asyncio.to_thread(control.maintenance.drop_payload, "jobs", "a")
                item = await asyncio.to_thread(control.read, "jobs", "a")
                assert item is not None and item.payload == {} and item.error == "Scenario stopped"

    asyncio.run(run())
