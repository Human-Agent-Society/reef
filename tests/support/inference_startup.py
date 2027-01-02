"""Shared runtimes and helpers for the ``test_startup*`` test modules."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.workers.serving import ServingWorker
from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    ScenarioModel,
)
from reef.inference.api.startup_status import RegisteredScenarios
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engine_groups import engine_group_name
from reef.inference.startup import StartupFailedError, StartupStoppedError, redeploying, report_startup, stopping
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.runtime_stubs import (
    StubInferenceRuntime,
    StubTrainingComponent,
    live_objects,
)

CHAT = {"model": "reef", "messages": [{"role": "user", "content": "hello"}]}


def full(number: int) -> str:
    """The name of the full-weight engine group ``number`` of the test model."""
    return engine_group_name("full", number, "test-model")


class PausedRuntime(StubInferenceRuntime):
    """A named engine whose activation waits for the test to release it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.fail_start = False
        self.opens = 0
        self.shutdowns = 0
        self.stops: list[ServedArtifact] = []
        self.binding_known = True

    def open(self) -> None:
        self.opens += 1

    def shutdown(self) -> None:
        self.shutdowns += 1

    def stop_serving(self, served) -> None:
        assert self.opens > 0
        self.stops.append(served)

    def activate_checkpoint(self, artifact, *, scenario=None):
        report_startup("prepare", "Deploying the engine")
        report_startup("start", "Waiting for a GPU", estimate_seconds=300.0)
        self.entered.set()
        if not self.release.wait(120):
            raise TimeoutError("the test did not release startup")
        if self.fail_start:
            raise ValueError("the selected model cannot load")
        result = super().activate_checkpoint(artifact, scenario=scenario)
        self.binding_known = True
        return result

    def served_artifact(self, artifact_id, scenario):
        if not self.binding_known:
            return None
        return super().served_artifact(artifact_id, scenario)

    def served_model_name(self, scenario: str) -> str:
        return "test-model"


class Answer(InferenceHandler):
    async def inference(self, artifact, path, payload):
        return {"choices": [{"message": {"content": "ready"}}]}


def start_services(tmp_path, live, *, backends=None, coordination=None):
    if backends is None:
        backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    if coordination is None:
        coordination = memory_coordination()
    control = assemble_dispatcher(
        backends,
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control",
    ).start()
    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    return control, worker


def inference_app_for(control, worker):
    return build_inference_app(
        control.coordination,
        control.storage,
        FixedEngineClients(Answer()),
        tokens=None,
        scenarios=RegisteredScenarios(worker.backends),
    )


@contextmanager
def startup_history(*, slots=None, lease_seconds=60.0):
    """Each generated history has its own queue, repository and worker threads."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = PausedRuntime() if slots is None else StoppableRuntime(slots)
        live = live_objects(StubTrainingComponent(root / "checkpoints", shares_scenarios=slots is not None), runtime)
        control, worker = start_services(root, live, coordination=memory_coordination(lease_seconds=lease_seconds))
        try:
            yield control, worker, runtime, inference_app_for(control, worker)
        finally:
            runtime.release.set()
            worker.stop()
            control.close()


def serve_math(control, worker, runtime):
    control.lifecycle.create_scenario("math")
    runtime.release.set()
    assert worker.run_once()
    return control.coordination.served_models.read(ScenarioModel("math"))


def standby_worker(control, worker, runtime):
    return ServingWorker(
        live_objects(StubTrainingComponent(worker.local_artifact_dir / "replacement"), runtime),
        worker.backends,
        control.coordination,
        worker_id="standby",
    )


class StoppableRuntime(PausedRuntime):
    """An engine whose start waits until the test releases it or the serving work must stop (RFC #1299)."""

    def __init__(self, slots: int = 1) -> None:
        super().__init__()
        self.slots = slots
        self.redeploys: list[bool] = []
        self.running = 0
        self.most_running = 0
        self.lock = threading.Lock()

    @property
    def serving_slots(self) -> int:
        return self.slots

    @property
    def shared_by_training_scenarios(self) -> bool:
        return True

    def activate_checkpoint(self, artifact, *, scenario=None):
        self.redeploys.append(redeploying())
        with self.lock:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        self.entered.set()
        try:
            while not self.release.wait(0.02):
                if stopping():
                    raise StartupStoppedError
        finally:
            with self.lock:
                self.running -= 1
        if self.fail_start:
            raise StartupFailedError("--language-model-only does not support this model")
        return StubInferenceRuntime.activate_checkpoint(self, artifact, scenario=scenario)


def stop_all_serving(control, worker, runtime):
    served = serve_math(control, worker, runtime)
    assert set(control.coordination.served_models.read_scenario("math").values()) == {served}
    assert control.lifecycle.registry.get_or_create("math").serving_artifact_id() == served.artifact_id
    assert control.serving.set_served("math", {}) == {"served": {}}
    return served.artifact_id, served


def deployment(tmp_path, runtime, backends=None):
    """Restart control and inference on durable SQLite coordination and the previous artifact store."""
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    coordination = open_coordination("sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None)
    return start_services(tmp_path, live, backends=backends, coordination=coordination)
