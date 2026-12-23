"""A Reef app whose scenario ``s`` runs the TTT-Discover recipe, for the tests of how the examples' harnesses follow
the training.

The harnesses read ``GET /reef/status`` and the commits of the scenario. These tests read both from the app that
serves them, not from JSON that a test writes, so a key that the app renames fails them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.support.local_rounds import run_rounds
from tests.support.polling import wait_for_value, wait_until
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, TOKEN, SavingComponent
from tests.support.runtime_stubs import StubInferenceRuntime, live_objects
from tests.support.served_app import Served
from tests.support.trajectory_uploads import dispatcher_for

from recipes.tttd.examples.start_recipe import running_run, wait_for_first_round
from reef.artifact.backend import DefaultStart
from reef.artifact.base_root import MODEL_INPUT
from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.sources import DirectorySources
from reef.core.training_jobs import JobStatus
from reef.deploy.recipe_cli import ReefServer
from reef.storage.data.training_job import TrainingJob

SCENARIO = "s"
MODEL = "m"
#: The grid of one step: one group of three rollouts.
GRID = {"groups_per_step": 1, "rollouts_per_group": 3}


class HeldComponent(SavingComponent):
    """A stub trainer whose jobs run until the test ends them with ``finish`` or ``fail``."""

    def submit(self, job: TrainingJob) -> None:
        if job.job_id not in self.statuses:
            # The status comes first: running_job, on the test's thread, reads the status of each submitted job.
            self.statuses[job.job_id] = JobStatus(job.job_id, "running")
            self.submitted.append(job)

    def running_job(self) -> TrainingJob:
        """The job that runs now, once the training worker has it: control reports a job before that."""
        return wait_for_value(
            lambda: next((job for job in self.submitted if self.statuses[job.job_id].state == "running"), None)
        )

    def finish(self, checkpoint_metrics: Mapping[str, Any], metrics: Mapping[str, Any]) -> None:
        """End the running job, which saved one checkpoint: ``checkpoint_metrics`` are the checkpoint's metrics, and
        ``metrics`` the job's."""
        job = self.running_job()
        (checkpoint,) = self.train(job)
        saved = replace(checkpoint, metrics=checkpoint_metrics)
        self.statuses[job.job_id] = JobStatus(job.job_id, "finished", (saved,), metrics)

    def fail(self, error: str) -> None:
        """End the running job as failed."""
        job = self.running_job()
        self.statuses[job.job_id] = JobStatus(job.job_id, "failed", error=error)


class ServedTraining:
    """The app on a port of this host, at ``url``. ``component`` holds the training jobs. ``start_recipe``
    runs the recipe directory, whose rounds run as processes on this host."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.component = HeldComponent([], DefaultStart(inputs={MODEL_INPUT: MODEL}))
        self.component.checkpoint_root = tmp_path / "checkpoints"
        runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
        live = live_objects(self.component, runtime)
        sources = DirectorySources(tmp_path / "recipe-sources")
        # A run starts only with an address of Reef for its rounds. ``run_rounds`` gives them the real one.
        live = replace(live, recipe_sources=sources, recipe_api_url="http://reef.test")
        self.dispatcher = dispatcher_for(tmp_path, Recipe(), live=live)
        self.served = Served(create_app(self.dispatcher, tokens=TOKEN))
        self.url = f"http://127.0.0.1:{self.served.port}"
        run_rounds(self.dispatcher, self.url, tmp_path / "rounds", monkeypatch)

    def start_recipe(self) -> None:
        """Run the recipe as ``run.sh`` of the examples does, with the grid ``GRID``, and return once the scenario
        serves its first artifact, which another worker than that of the rounds serves."""
        server = ReefServer(self.url, TOKEN)
        run_id = running_run(server, SCENARIO, MODEL, GRID)
        wait_for_first_round(server, SCENARIO, run_id, timeout_s=60, poll_s=0.05)
        wait_until(lambda: server.call("GET", "/reef/status")["scenarios"][SCENARIO]["served_artifact_id"] is not None)

    def close(self) -> None:
        self.served.close()
        self.dispatcher.close()

    def report_step(self, step: int) -> None:
        """The three rollouts of ``step`` with their reports. The artifact that serves now sampled them."""
        served = self.dispatcher.lifecycle.registry.require(SCENARIO).serving_artifact_id()
        for rollout in range(GRID["rollouts_per_group"]):
            name = f"{step}-{rollout}"
            messages = [{"role": "user", "content": "Improve the bound."}]
            call = inference(f"i{name}", scenario=SCENARIO, messages=messages, response=REPLY)
            self.dispatcher.records.accept_record(replace(call, artifact_id=served))
            metadata = {"step": step, "group": 0, "rollout": rollout, **GRID}
            self.dispatcher.records.accept_record(
                report(f"r{name}", f"i{name}", scenario=SCENARIO, score=rollout / 10, metadata=metadata)
            )
