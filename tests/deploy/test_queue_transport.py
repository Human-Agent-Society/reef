"""Explicit queue transport configuration and split-service resource ownership."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.artifact.artifact import Artifact
from reef.config.settings import ServiceSettings
from reef.control.api.app import get_dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.control.training_requests import TrainingRequestQueue
from reef.control.workers.served_models import ServedModelsPublisher
from reef.control.workers.serving import ServingWorker
from reef.core.http.data import task_response
from reef.core.training_request import TrainingRequest
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE, DataProgress, request_data_progress
from reef.data.client import RemoteWorkQueue
from reef.data.serving_client import RemoteServingRequests
from reef.data.transport import QueueTransportResources, configure_queue_transport, data_queue_settings
from reef.deploy.server import services
from reef.deploy.server import startup as server
from reef.execution.workers import SERVICE_NAMES, QueueWorker, ServiceWorkers
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.training.job_data import JobData
from reef.storage.coordination.store import CoordinationResource
from reef.storage.data.training_job import TrainingJob
from reef.train.component import JobCheckPendingError, JobDraft, JobParameterResolver
from reef.train.service.job_queue import JobQueueComponent
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from tests.support.coordination import memory_coordination
from tests.support.job_data import job_data_ref
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent
from tests.support.serving import serve_payload

CLIENT_ENV = {
    "REEF_QUEUE_URL": "https://data.example.test/reef",
    "REEF_QUEUE_DEPLOYMENT": "example-deployment",
    "REEF_QUEUE_TOKEN": "private-queue-token",
}


def service_settings(directory: Path) -> ServiceSettings:
    return ServiceSettings(
        agent_record_dir=str(directory / "records"),
        task_file_dir=str(directory / "tasks"),
        artifact_work_dir=str(directory / "work"),
        artifact_cache_dir=str(directory / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "queue-transport"},
        },
        tokens=("public-service-token",),
    )


@pytest.mark.parametrize("service", SERVICE_NAMES)
def test_unset_queue_environment_keeps_local_coordination(service: str) -> None:
    coordination = memory_coordination()
    original = coordination.work_queue
    try:
        configure_queue_transport(coordination, {}, components=frozenset({service}))
        assert coordination.work_queue is original
    finally:
        coordination.close()


@pytest.mark.parametrize(
    ("components", "environment", "message"),
    [
        (frozenset(SERVICE_NAMES), CLIENT_ENV, "one split service"),
        (frozenset({"data"}), CLIENT_ENV, "not queue client"),
        (frozenset({"evaluation"}), {"REEF_QUEUE_DEPLOYMENT": "example"}, "REEF_QUEUE_URL"),
        (frozenset({"evaluation"}), {"REEF_QUEUE_URL": "https://data.example.test"}, "REEF_QUEUE_DEPLOYMENT"),
        (frozenset({"evaluation"}), {**CLIENT_ENV, "REEF_QUEUE_TOKEN": ""}, "REEF_QUEUE_TOKEN"),
        (frozenset({"evaluation"}), {**CLIENT_ENV, "REEF_QUEUE_TOKEN": "secret\nheader"}, "REEF_QUEUE_TOKEN"),
        (frozenset({"evaluation"}), {**CLIENT_ENV, "REEF_QUEUE_DEPLOYMENT": "déployment"}, "REEF_QUEUE_DEPLOYMENT"),
        (frozenset({"evaluation"}), {**CLIENT_ENV, "REEF_QUEUE_TOKENS": "{}"}, "only valid"),
    ],
)
def test_invalid_queue_opt_in_never_falls_back(components, environment, message) -> None:
    coordination = memory_coordination()
    original = coordination.work_queue
    try:
        with pytest.raises(ValueError, match=message):
            configure_queue_transport(coordination, environment, components=components)
        assert coordination.work_queue is original
    finally:
        coordination.close()


@pytest.mark.parametrize(
    "url",
    [
        "file:///queue",
        "https://user:secret@data.test",
        "https://data.test?token=secret",
        "https://data.test/#queue",
        "http://data.test:0",
    ],
)
def test_queue_url_rejects_credentials_and_non_http_targets(url: str) -> None:
    coordination = memory_coordination()
    try:
        with pytest.raises(ValueError, match="REEF_QUEUE_URL"):
            configure_queue_transport(
                coordination, {**CLIENT_ENV, "REEF_QUEUE_URL": url}, components=frozenset({"evaluation"})
            )
    finally:
        coordination.close()


@pytest.mark.parametrize(
    "tokens",
    [
        "{}",
        "[]",
        '{"control":"first","control":"second"}',
        '{"unknown":"secret"}',
        '{"control":"same","training":"same"}',
        '{"control":"public-service-token"}',
        '{"control":null}',
        "not-json",
    ],
)
def test_data_queue_credentials_are_explicit_and_separate(tokens: str) -> None:
    with pytest.raises(ValueError):
        data_queue_settings(
            {"REEF_QUEUE_DEPLOYMENT": "example", "REEF_QUEUE_TOKENS": tokens},
            public_tokens=("public-service-token",),
        )
    assert data_queue_settings({}, public_tokens=()) is None


@pytest.mark.parametrize("role", ["contrl", "samples"])
def test_an_unknown_role_beside_a_known_one_stops_the_start_and_the_error_names_the_roles(role: str) -> None:
    tokens = {"control": "control-token", role: "other-token"}
    with pytest.raises(ValueError, match="unknown service role; the roles are control, inference, training") as error:
        data_queue_settings(
            {"REEF_QUEUE_DEPLOYMENT": "example", "REEF_QUEUE_TOKENS": json.dumps(tokens)}, public_tokens=()
        )
    assert "other-token" not in str(error.value)


@pytest.mark.parametrize("service", ["control", "evaluation", "harness"])
def test_dispatcher_captures_remote_queue_before_building_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: str
) -> None:
    # Worker transport behavior is covered by the HTTP integration tests. Here,
    # build real dispatchers without starting polling against an external host.
    monkeypatch.setattr(ServiceWorkers, "start", lambda self: None)
    dispatcher = server.build_dispatcher(
        replace(service_settings(tmp_path), work_max_attempts=7), environ=CLIENT_ENV, components=frozenset({service})
    )
    resources = dispatcher.coordination.database
    try:
        assert isinstance(dispatcher.coordination.work_queue, RemoteWorkQueue)
        assert isinstance(resources, QueueTransportResources)
        assert dispatcher.coordination.work_queue is resources.queue
        assert dispatcher.coordination.work_queue.http.base_url == "https://data.example.test/reef/internal/v1"
        assert (
            dispatcher.coordination.work_queue.http.client.headers["X-Reef-Deployment"]
            == CLIENT_ENV["REEF_QUEUE_DEPLOYMENT"]
        )
        assert dispatcher.coordination.work_queue.http.client.headers["Authorization"] == "Bearer private-queue-token"
        assert dispatcher.coordination.work_queue.default_attempts == 7
        assert dispatcher.coordination.work_queue.lock_queue is not None
        assert (
            dispatcher.coordination.work_queue.lease_seconds
            == dispatcher.coordination.work_queue.lock_queue.lease_seconds
        )
        assert (
            dispatcher.coordination.work_queue.max_attempts
            == dispatcher.coordination.work_queue.lock_queue.max_attempts
        )
        queue_workers = [worker for worker in dispatcher.workers.snapshot() if isinstance(worker, QueueWorker)]
        assert all(worker.queue is dispatcher.coordination.work_queue for worker in queue_workers)
        if service == "control":
            assert dispatcher.coordination.control_lease.current() is not None
        else:
            assert dispatcher.coordination.control_lease.current() is None
    finally:
        dispatcher.close()
    assert resources.closed
    assert resources.queue.http.client.is_closed


@pytest.mark.parametrize("service", ["inference", "training"])
def test_standalone_workers_receive_remote_queue_and_app_cleanup_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: str
) -> None:
    component = StubTrainingComponent()
    runtime = StubInferenceRuntime()
    live = LiveObjects(runtime=runtime, training=component)
    monkeypatch.setattr(services, "deployment_objects", lambda settings, environ, runs_training: live)
    workers: list[QueueWorker] = []
    monkeypatch.setattr(ServingWorker, "start", lambda worker: workers.append(worker))
    monkeypatch.setattr(TrainingJobWorker, "start", lambda worker: workers.append(worker))
    monkeypatch.setattr(TrainingCheckWorker, "start", lambda worker: workers.append(worker))
    coordination = memory_coordination()
    local_routes, local_lease = coordination.served_models, coordination.control_lease
    local_requests = coordination.serving_requests
    monkeypatch.setattr(services, "open_service_coordination", lambda settings: coordination)

    async def run() -> None:
        app = services.build_service_app(service, service_settings(tmp_path), environ=CLIENT_ENV)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/healthz")).status == 200
            assert workers and all(worker.queue is coordination.work_queue for worker in workers)
            assert isinstance(coordination.work_queue, RemoteWorkQueue)
            assert isinstance(coordination.serving_requests, RemoteServingRequests)
            assert coordination.served_models is local_routes
            assert coordination.serving_requests.queue is coordination.work_queue
            assert coordination.control_lease is local_lease
            if service == "inference":

                def unavailable(method, path, body):
                    raise OSError("Data is unavailable")

                def malformed(method, path, body):
                    return {}

                lease = local_lease.acquire("control")
                other = local_requests.request("other", serve_payload("private"), control_lease_number=lease.number)

                def wrong_scenario(method, path, body):
                    return {"current": task_response(other)}

                for request_json in (unavailable, malformed, wrong_scenario):
                    monkeypatch.setattr(coordination.work_queue.http, "request_json", request_json)
                    response = await client.get(
                        "/reef/scenarios/math/inference/status",
                        headers={"Authorization": "Bearer public-service-token"},
                    )
                    assert response.status == 503
                    assert (await response.json())["error"]["message"] == "Inference startup status is unavailable."

    asyncio.run(run())
    assert isinstance(coordination.database, QueueTransportResources)
    assert coordination.database.closed
    assert coordination.database.queue.http.client.is_closed


@pytest.mark.parametrize("enabled", [False, True])
def test_data_app_only_registers_internal_routes_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    monkeypatch.setattr(ServiceWorkers, "start", lambda self: None)
    environment = (
        {"REEF_QUEUE_DEPLOYMENT": "example", "REEF_QUEUE_TOKENS": json.dumps({"control": "queue-control"})}
        if enabled
        else {}
    )

    async def run() -> None:
        settings = replace(service_settings(tmp_path), console_origins=("https://console.example.test",))
        app = services.build_service_app("data", settings, environ=environment)
        dispatcher = get_dispatcher(app)
        assert not isinstance(dispatcher.coordination.work_queue, RemoteWorkQueue)
        internal_routes = [
            route
            for route in app.router.routes()
            if route.resource is not None and route.resource.canonical.startswith("/internal/v1/")
        ]
        assert bool(internal_routes) is enabled
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/healthz")).status == 200
            if enabled:
                internal = "/internal/v1/training/jobs/missing"
                queue_headers = {
                    "Authorization": "Bearer queue-control",
                    "X-Reef-Deployment": "example",
                    "Origin": "https://console.example.test",
                }
                assert (await client.get(internal, headers=queue_headers)).status == 404
                assert (await client.get("/reef/scenarios", headers=queue_headers)).status == 401
                assert (
                    await client.get(internal, headers={**queue_headers, "X-Reef-Deployment": "other"})
                ).status == 403
                public_headers = {**queue_headers, "Authorization": "Bearer public-service-token"}
                assert (await client.get(internal, headers=public_headers)).status == 401
                assert (await client.get("/reef/scenarios", headers=public_headers)).status == 200

    asyncio.run(run())


class PresetComponent(StubTrainingComponent, JobParameterResolver):
    """Replaces the preset of a job with its revision."""

    def resolved_parameters(self, job: TrainingJob) -> Mapping[str, JsonValue]:
        return {"revision": "a" if job.parameters == {"preset": "stable"} else "unknown"}


def test_split_control_and_training_exchange_work_through_the_data_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ServiceWorkers, "start", lambda self: None)
    monkeypatch.setattr(ServedModelsPublisher, "start", lambda self: None)
    component = PresetComponent(tmp_path / "checkpoints")
    checked = []
    monkeypatch.setattr(component, "check_remote_artifact", checked.append)
    live = LiveObjects(training=component)
    monkeypatch.setattr(services, "deployment_objects", lambda settings, environ, runs_training: live)
    backends = server.build_artifact_backend(service_settings(tmp_path / "artifacts"))
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.json").write_text("{}")
    backends("demo").register(Artifact.local(root), metadata={})
    monkeypatch.setattr(services, "build_artifact_backend", lambda settings: backends)
    requests: list[tuple[str, str]] = []

    async def record_request(request: web.Request, response: web.StreamResponse) -> None:
        requests.append((request.method, request.path))

    async def run() -> None:
        data_app = services.build_service_app(
            "data",
            service_settings(tmp_path / "data"),
            environ={
                "REEF_QUEUE_DEPLOYMENT": "example",
                "REEF_QUEUE_TOKENS": json.dumps({"control": "queue-control", "training": "queue-training"}),
            },
        )
        data = get_dispatcher(data_app)
        data_app.on_response_prepare.append(record_request)
        async with TestServer(data_app) as data_server:
            control = server.build_dispatcher(
                service_settings(tmp_path / "control"),
                environ={
                    "REEF_QUEUE_URL": str(data_server.make_url("")),
                    "REEF_QUEUE_DEPLOYMENT": "example",
                    "REEF_QUEUE_TOKEN": "queue-control",
                },
                components=frozenset({"control"}),
            )
            try:
                assert isinstance(control.coordination.work_queue, RemoteWorkQueue)
                requests_of_demo = TrainingRequestQueue(control.coordination.work_queue).of("demo")
                request = TrainingRequest("train", "", "", id="queued")
                await asyncio.to_thread(requests_of_demo.file, request)
                observed = await asyncio.to_thread(
                    control.coordination.work_queue.read, TRAINING_REQUESTS_QUEUE, "queued"
                )
                assert observed is not None and observed.scenario == "demo"
                assert data.coordination.work_queue.read(TRAINING_REQUESTS_QUEUE, "queued") == observed
                assert control.coordination.work_queue.lock_queue is not None
                # Separate database files make accidental local submission observable.
                assert control.coordination.work_queue.lock_queue.read(TRAINING_REQUESTS_QUEUE, "queued") is None
                assert not control.coordination.work_queue.lock_queue.items(TRAINING_REQUESTS_QUEUE)
                training = services.build_service_app(
                    "training",
                    service_settings(tmp_path / "training"),
                    environ={
                        "REEF_QUEUE_URL": str(data_server.make_url("")),
                        "REEF_QUEUE_DEPLOYMENT": "example",
                        "REEF_QUEUE_TOKEN": "queue-training",
                    },
                )
                async with TestServer(training):
                    # Use Control's real queue component and the training service's own worker thread.
                    producer = JobQueueComponent(component.facts, control.coordination.work_queue, answer_seconds=15)
                    await asyncio.to_thread(producer.check_remote_artifact, {"model": "test/model"})
                    assert checked == [{"model": "test/model"}]
                    (answer,) = data.coordination.work_queue.items(CHECKS_QUEUE)
                    assert answer.state == "finished" and answer.attempt_count == 1
                    # Control reports the progress of the data and asks about a draft through the Data Service too.
                    progress = DataProgress(1, 2, 1000.0)
                    await asyncio.to_thread(requests_of_demo.report_data, "queued", progress)
                    stored = data.coordination.work_queue.read(TRAINING_REQUESTS_QUEUE, "queued")
                    assert stored is not None and request_data_progress(stored) == progress
                    draft = JobDraft("assembled-job", "demo", {}, "trajectory")
                    deadline = asyncio.get_running_loop().time() + 15
                    modalities = None
                    while modalities is None:
                        assert asyncio.get_running_loop().time() < deadline, "Training did not check Control's draft"
                        with suppress(JobCheckPendingError):
                            modalities = await asyncio.to_thread(producer.check_draft, draft)
                        await asyncio.sleep(0.02)
                    assert modalities == component.facts.modalities
                    assert not control.coordination.work_queue.lock_queue.items(CHECKS_QUEUE)
                    job = TrainingJob(
                        "assembled-job",
                        component.facts.name,
                        component.base_start,
                        job_data_ref(JobData("training-data")),
                        {"preset": "stable"},
                        scenario="demo",
                    )
                    deadline = asyncio.get_running_loop().time() + 15
                    while data.coordination.work_queue.read(JOBS_QUEUE, job.job_id) is None:
                        assert asyncio.get_running_loop().time() < deadline, "Training did not admit Control's job"
                        with suppress(JobCheckPendingError):
                            await asyncio.to_thread(producer.submit, job)
                        await asyncio.sleep(0.02)
                    while (status := await asyncio.to_thread(producer.status, job.job_id)).state != "finished":
                        assert status.state != "failed", status.error
                        assert asyncio.get_running_loop().time() < deadline, "Training did not finish Control's job"
                        await asyncio.sleep(0.02)
                    assert component.submitted[0].job_id == job.job_id
                    assert component.submitted[0].parameters == {"revision": "a"}
                    assert len(status.checkpoints) == 1
                    assert not control.coordination.work_queue.lock_queue.items(JOBS_QUEUE)
                    assert ("POST", "/internal/v1/training/requests") in requests
                    assert ("POST", "/internal/v1/training/checks") in requests
                    assert ("POST", "/internal/v1/training/checks/claim") in requests
                    assert ("POST", "/internal/v1/training/jobs") in requests
                    assert ("POST", "/internal/v1/training/jobs/claim") in requests
                    assert ("POST", "/internal/v1/training/jobs/assembled-job/progress") in requests
                    assert ("POST", "/internal/v1/training/jobs/assembled-job/complete") in requests
                    assert all(not path.startswith("/internal/v1/queues") for _method, path in requests)
            finally:
                await asyncio.to_thread(control.close)

    asyncio.run(run())


def test_dispatcher_setup_failure_closes_both_queue_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coordination = memory_coordination()
    local_queue = coordination.work_queue
    monkeypatch.setattr(server, "open_service_coordination", lambda settings: coordination)

    def fail_objects(settings, environ, *, runs_training):
        assert isinstance(coordination.work_queue, RemoteWorkQueue)
        raise RuntimeError("deployment failed")

    monkeypatch.setattr(server, "deployment_objects", fail_objects)
    with pytest.raises(RuntimeError, match="deployment failed"):
        server.build_dispatcher(service_settings(tmp_path), environ=CLIENT_ENV, components=frozenset({"evaluation"}))
    assert isinstance(coordination.database, QueueTransportResources)
    assert coordination.database.closed
    assert coordination.database.queue.http.client.is_closed
    with pytest.raises(ReefError, match="closed"):
        local_queue.items("jobs")


class ClosingResource(CoordinationResource):
    """A resource whose close count shows whether HTTP close failure skipped SQL cleanup."""

    def __init__(self) -> None:
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


def test_failed_http_close_still_closes_the_local_database(monkeypatch: pytest.MonkeyPatch) -> None:
    database = ClosingResource()
    queue = RemoteWorkQueue("https://data.example.test", token="private", deployment="example")
    close_queue = queue.close

    def fail_close() -> None:
        close_queue()
        raise RuntimeError("client close failed")

    monkeypatch.setattr(queue, "close", fail_close)
    resources = QueueTransportResources(database, queue)
    with pytest.raises(RuntimeError, match="client close failed"):
        resources.close()
    resources.close()
    assert database.close_count == 1
