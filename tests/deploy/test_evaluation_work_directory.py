"""Where the evaluation workers that the server builds run their trials, and in which sandboxes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tests.support.coordination import memory_coordination
from tests.support.round_machines import MACHINE_PROVIDER, MachineExecutor

from reef.config.settings import ServiceSettings
from reef.control.recipe.rounds.worker import RoundTrialWorker
from reef.control.scenario.live_objects import LiveObjects
from reef.deploy.server.startup import add_server_workers
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.sandbox.process import ProgramLaunchError, SandboxUnavailableError
from reef.execution.sandbox.remote import RemoteSession, deployment_owner
from reef.execution.sandbox.round_machine import HostTrials, MachineTrials
from reef.execution.workers import ServiceSet, ServiceWorkers


class BrokenExecutor(MachineExecutor):
    """A provider that starts no sandbox."""

    def open(self) -> RemoteSession:
        raise ProgramLaunchError("no quota")


BROKEN_PROVIDER = f"{__name__}:BrokenExecutor"


def evaluation_workers(settings: ServiceSettings) -> ServiceWorkers:
    """The workers that the server builds for a process that runs the evaluation service alone."""
    workers = ServiceWorkers()
    dispatcher = SimpleNamespace(
        services=ServiceSet.of(frozenset({"evaluation"})),
        workers=workers,
        coordination=memory_coordination(),
        lifecycle=SimpleNamespace(candidates=Mock()),
    )
    add_server_workers(dispatcher, settings, LiveObjects(), {})  # type: ignore[arg-type]  # only what the workers read
    return workers


def test_the_trials_of_evaluations_and_rounds_run_under_the_deployments_state_directory(tmp_path: Path) -> None:
    workers = evaluation_workers(ServiceSettings(artifact_work_dir=str(tmp_path / "artifact-work")))

    [evaluations] = [worker for worker in workers.workers if isinstance(worker, EvaluationRolloutWorker)]
    [rounds] = [worker for worker in workers.workers if isinstance(worker, RoundTrialWorker)]
    assert evaluations.work_directory == tmp_path / "artifact-work" / "evaluation-trials"
    assert rounds.work_directory == tmp_path / "artifact-work" / "recipe-rounds"
    assert isinstance(rounds.trials, HostTrials)
    assert (rounds.trials.harbor, rounds.trials.environment) == ("harbor", "docker")
    assert list(rounds.kinds) == ["recipe_round"]


def test_the_rounds_get_sandboxes_of_their_own_after_a_check_of_the_image(tmp_path: Path, monkeypatch) -> None:
    checked = []
    monkeypatch.setattr(MachineTrials, "check_image", lambda self: checked.append(self))
    settings = ServiceSettings(
        artifact_work_dir=str(tmp_path / "artifact-work"),
        recipe_round_sandbox={"provider": MACHINE_PROVIDER, "image": "docker-and-harbor"},
    )
    [rounds] = [worker for worker in evaluation_workers(settings).workers if isinstance(worker, RoundTrialWorker)]
    assert isinstance(rounds.trials, MachineTrials) and checked == [rounds.trials]
    assert list(rounds.kinds) == ["recipe_round_isolated", "recipe_round"]
    assert rounds.trials.executor.owner == deployment_owner(tmp_path / "artifact-work" / "recipe-rounds")


def test_an_image_without_docker_and_harbor_stops_the_start(tmp_path: Path) -> None:
    settings = ServiceSettings(
        artifact_work_dir=str(tmp_path / "artifact-work"),
        # This provider's sandboxes do not start.
        recipe_round_sandbox={"provider": BROKEN_PROVIDER, "image": "x"},
    )
    with pytest.raises(
        SandboxUnavailableError, match=r"the sandbox of sandbox\.recipe-rounds did not start: no quota"
    ):
        evaluation_workers(settings)
