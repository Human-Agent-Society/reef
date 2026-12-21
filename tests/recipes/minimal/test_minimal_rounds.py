"""The minimal recipe runs end to end: real Harbor rounds in Docker against a Reef server with a stub trainer.

Round 0 reads the reports, registers the four runs that passed as a trajectory set and trains ``sft`` on it; the
next round proposes the trained artifact, and the recipe, which has no tests, serves it.

The test needs Docker, Harbor and ``uv``, and a container that reaches this host as ``REEF_HARBOR_E2E_HOST``
(``host.docker.internal`` by default, as Docker Desktop gives it). It runs only with ``REEF_HARBOR_E2E=1``: CI has no
such setup. The recipe image installs ``reef-client`` from the submodule, so the test does not need its release.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from aiohttp import web
from tests.support.records import inference, report
from tests.support.runtime_stubs import RecordedJob, StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.trajectory_uploads import UploadComponent, dispatcher_for

from reef.artifact.backend import DefaultStart
from reef.control.api.app import create_app
from reef.control.operations.recipe_rounds import scenario_rounds, scenario_runs
from reef.control.recipe import Recipe
from reef.control.recipe.round_loop import RoundLoop
from reef.control.recipe.round_worker import RoundTrialWorker
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE
from reef.deploy.recipe_cli import pack_recipe_directory
from reef.storage.data.training_job import TrainingJob

REPO_ROOT = Path(__file__).resolve().parents[3]
MINIMAL = REPO_ROOT / "recipes" / "minimal" / "recipe"
TOKEN = "service-token"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]}

pytestmark = pytest.mark.skipif(
    os.environ.get("REEF_HARBOR_E2E") != "1" or shutil.which("docker") is None or shutil.which("uv") is None,
    reason="runs real Harbor rounds in Docker: set REEF_HARBOR_E2E=1 on a host with Docker and uv",
)


class SavingComponent(UploadComponent):
    """An upload component whose jobs save one checkpoint, so that each finished job publishes an artifact."""

    def train(self, job: TrainingJob):
        super().train(job)
        return StubTrainingComponent.train(self, job)


class Served:
    """Reef's app on all interfaces of this host, in a thread of its own, so that a container reaches it."""

    def __init__(self, app: web.Application) -> None:
        with socket.socket() as probe:
            probe.bind(("0.0.0.0", 0))
            self.port = probe.getsockname()[1]
        self.loop = asyncio.new_event_loop()
        self.runner = web.AppRunner(app)
        started = threading.Event()

        def serve() -> None:
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.runner.setup())
            self.loop.run_until_complete(web.TCPSite(self.runner, "0.0.0.0", self.port).start())
            started.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        assert started.wait(30)

    def close(self) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(30)


def recipe_with_local_client(tmp_path: Path) -> Path:
    """A copy of the minimal recipe whose image installs reef-client from the submodule instead of PyPI."""
    recipe = tmp_path / "minimal"
    shutil.copytree(MINIMAL, recipe, ignore=shutil.ignore_patterns("__pycache__"))
    environment = recipe / "environment"
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(environment), str(REPO_ROOT / "third_party" / "reef-client")],
        check=True,
        capture_output=True,
    )
    (wheel,) = environment.glob("reef_client-*.whl")
    dockerfile = environment / "Dockerfile"
    original = dockerfile.read_text()
    assert 'RUN pip install --no-cache-dir "reef-client>=0.9"' in original
    dockerfile.write_text(
        original.replace(
            'RUN pip install --no-cache-dir "reef-client>=0.9"',
            f"COPY {wheel.name} /tmp/\nRUN pip install --no-cache-dir /tmp/{wheel.name}",
        )
    )
    return recipe


def call(record_id: str, question: str):
    return inference(record_id, scenario="s", messages=[{"role": "user", "content": question}], response=REPLY)


def wait_for(check, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.2)


@pytest.mark.integration
def test_minimal_trains_the_runs_that_passed_and_serves_the_new_version(tmp_path: Path) -> None:
    recipe = recipe_with_local_client(tmp_path)
    manifest = read_recipe_manifest(recipe)
    data = pack_recipe_directory(recipe)
    sources = DirectorySources(tmp_path / "sources")
    sources.put(source_digest(data), data)

    batches: list[RecordedJob] = []
    component = SavingComponent(batches, DefaultStart())
    component.checkpoint_root = tmp_path / "checkpoints"
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(component, runtime))
    # The test steps the rounds itself, with its own loop over the recipe's source.
    dispatcher.round_loop.stop()
    served = Served(create_app(dispatcher, tokens=TOKEN))
    host = os.environ.get("REEF_HARBOR_E2E_HOST", "host.docker.internal")
    worker = RoundTrialWorker(
        dispatcher.queue,
        sources=sources,
        tokens=(TOKEN,),
        recipe_api_url=f"http://{host}:{served.port}",
        harbor=shutil.which("harbor") or str(Path(sys.executable).parent / "harbor"),
        environment="docker",
        work_directory=tmp_path / "work",
        worker_id="worker",
        environ={},
    )
    loop = RoundLoop(dispatcher.registry, dispatcher.queue, sources, dispatcher)
    try:
        current = dispatcher.get_or_create_scenario("s")
        assert current is not None
        first = current.serving_artifact_id()
        # Four runs pass the client's check, and one fails it.
        for number in range(5):
            dispatcher.records.accept_record(call(f"i{number}", f"{number} + 2?"))
            dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", score=float(number < 4)))
        # Round 0 reads all five reports: its cursor is the last one.
        cursor = dispatcher.registry.require("s").records.last_sequence("s")
        target = next(row["component"] for row in current.artifacts() if row["active"])
        with dispatcher.registry.lock_for("s"):
            run = scenario_runs(dispatcher, "s").start(
                source_digest(data),
                target,
                manifest.config,
                actions=manifest.permissions.actions,
                objectives=manifest.permissions.objectives,
            )

        def run_trial() -> None:
            loop.step_scenario("s")
            item = dispatcher.queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
            assert item is not None
            result = worker.run_round("s", RECIPE_ROUND_KIND_CONTRACT.payload_of(item))
            assert result.error is None, result.error
            dispatcher.queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", result.to_json(), claim=item)
            loop.step_scenario("s")

        # Round 0 trains the four runs that passed, and proposes nothing yet.
        run_trial()
        rounds = scenario_rounds(dispatcher, "s", run.run_id)
        with dispatcher.registry.lock_for("s"):
            decided = rounds.current()
            assert (decided.round, decided.stage, decided.candidates) == (0, "decided", ())
            assert decided.resume is not None and decided.resume.done == "round-0-job"
        wait_for(lambda: len(batches) == 1, 60, "the training job")
        assert len(batches[0].samples) == 4
        # Round 1 opens once the job ended, proposes its artifact, and the recipe serves it.
        run_trial()
        with dispatcher.registry.lock_for("s"):
            decided = rounds.current()
            (summary,) = [item for item in rounds.summaries() if item.round == 1]
        assert decided.round == 1 and summary.outcome == "served" and summary.served_artifact is not None
        assert summary.served_artifact != first
        assert dispatcher.get_or_create_scenario("s").serving_artifact_id() == summary.served_artifact
        # Round 2 waits for four more reports after the last that round 0 read.
        with dispatcher.registry.lock_for("s"):
            assert decided.resume is not None
            resume = decided.resume
            assert (resume.new_records, resume.after_sequence, resume.request_type) == (4, cursor, "report")
    finally:
        served.close()
        dispatcher.close()
