"""Where the evaluation workers that the server builds run their trials."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from tests.support.coordination import memory_coordination

from reef.config.settings import ServiceSettings
from reef.control.recipe.rounds.worker import RoundTrialWorker
from reef.control.scenario.live_objects import LiveObjects
from reef.deploy.server.startup import add_server_workers
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.workers import ServiceSet, ServiceWorkers


def test_the_trials_of_evaluations_and_rounds_run_under_the_deployments_state_directory(tmp_path: Path) -> None:
    workers = ServiceWorkers()
    dispatcher = SimpleNamespace(
        services=ServiceSet.of(frozenset({"evaluation"})),
        workers=workers,
        coordination=memory_coordination(),
        lifecycle=SimpleNamespace(candidates=Mock()),
    )
    settings = ServiceSettings(artifact_work_dir=str(tmp_path / "artifact-work"))
    add_server_workers(dispatcher, settings, LiveObjects(), {})  # type: ignore[arg-type]  # only what the workers read

    [evaluations] = [worker for worker in workers.workers if isinstance(worker, EvaluationRolloutWorker)]
    [rounds] = [worker for worker in workers.workers if isinstance(worker, RoundTrialWorker)]
    assert evaluations.work_directory == tmp_path / "artifact-work" / "evaluation-trials"
    assert rounds.work_directory == tmp_path / "artifact-work" / "recipe-rounds"
