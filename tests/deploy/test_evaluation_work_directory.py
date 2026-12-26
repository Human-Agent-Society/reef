"""Where the evaluation workers that the server builds run their trials, and in which sandboxes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

from tests.support.coordination import memory_coordination
from tests.support.round_machines import MACHINE_PROVIDER, MachineExecutor

from reef.assembly import build_round_worker
from reef.config.settings import ServiceSettings
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.rounds.worker import RoundTrialWorker
from reef.control.scenario.live_objects import LiveObjects
from reef.deploy.server.startup import add_server_workers
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.sandbox.process import ProgramLaunchError
from reef.execution.sandbox.remote import RemoteSession, deployment_owner
from reef.execution.sandbox.round_machine import HostTrials, MachineTrials
from reef.execution.workers import ServiceSet, ServiceWorkers


class BrokenExecutor(MachineExecutor):
    """A provider that starts no sandbox."""

    def open(self) -> RemoteSession:
        raise ProgramLaunchError("no quota")


BROKEN_PROVIDER = f"{__name__}:BrokenExecutor"


def evaluation_dispatcher(live: LiveObjects) -> Dispatcher:
    """What the builders of the workers read of a process that runs the evaluation service alone."""
    parts = SimpleNamespace(
        live=live,
        services=ServiceSet.of(frozenset({"evaluation"})),
        workers=ServiceWorkers(),
        coordination=memory_coordination(),
        lifecycle=SimpleNamespace(candidates=Mock()),
    )
    return cast(Dispatcher, parts)


def evaluation_workers(settings: ServiceSettings) -> ServiceWorkers:
    """The workers that the server builds for a process that runs the evaluation service alone."""
    live = LiveObjects()
    dispatcher = evaluation_dispatcher(live)
    add_server_workers(dispatcher, settings, live, {})
    return dispatcher.workers


def test_the_trials_of_evaluations_and_rounds_run_under_the_deployments_state_directory(tmp_path: Path) -> None:
    workers = evaluation_workers(ServiceSettings(artifact_work_dir=str(tmp_path / "artifact-work")))

    [evaluations] = [worker for worker in workers.workers if isinstance(worker, EvaluationRolloutWorker)]
    [rounds] = [worker for worker in workers.workers if isinstance(worker, RoundTrialWorker)]
    assert evaluations.work_directory == tmp_path / "artifact-work" / "evaluation-trials"
    assert rounds.work_directory == tmp_path / "artifact-work" / "recipe-rounds"
    assert isinstance(rounds.trials, HostTrials)
    assert (rounds.trials.harbor, rounds.trials.environment) == ("harbor", "docker")
    assert list(rounds.kinds) == ["recipe_round"]


def test_the_rounds_get_sandboxes_of_their_own(tmp_path: Path) -> None:
    settings = ServiceSettings(
        artifact_work_dir=str(tmp_path / "artifact-work"),
        recipe_round_sandbox={"provider": MACHINE_PROVIDER, "image": "docker-and-harbor"},
    )
    [rounds] = [worker for worker in evaluation_workers(settings).workers if isinstance(worker, RoundTrialWorker)]
    assert isinstance(rounds.trials, MachineTrials)
    assert list(rounds.kinds) == ["recipe_round_isolated", "recipe_round"]
    assert rounds.trials.executor.owner == deployment_owner(tmp_path / "artifact-work" / "recipe-rounds")


def test_a_provider_that_starts_no_sandbox_does_not_stop_the_evaluations(tmp_path: Path) -> None:
    settings = ServiceSettings(
        artifact_work_dir=str(tmp_path / "artifact-work"),
        # This provider's sandboxes do not start.
        recipe_round_sandbox={"provider": BROKEN_PROVIDER, "image": "x"},
    )
    workers = evaluation_workers(settings).workers
    assert any(isinstance(worker, EvaluationRolloutWorker) for worker in workers)
    assert any(isinstance(worker, RoundTrialWorker) for worker in workers)


def test_a_deployment_builds_its_own_round_worker_on_its_own_queue(tmp_path: Path) -> None:
    class DeploymentRounds(RoundTrialWorker):
        """A deployment's subclass, such as one that reports its running rounds."""

    settings = ServiceSettings(
        artifact_work_dir=str(tmp_path / "artifact-work"),
        tokens=("service",),
        served_url="http://inference",
        recipe_round_sandbox={"provider": MACHINE_PROVIDER, "image": "docker-and-harbor"},
    )
    sources = Mock()
    dispatcher = evaluation_dispatcher(LiveObjects(recipe_sources=sources, recipe_api_url="http://control"))
    queue = Mock()
    rounds = build_round_worker(DeploymentRounds, queue, dispatcher, settings, {})
    assert type(rounds) is DeploymentRounds
    assert rounds.queue is queue
    assert (rounds.sources, rounds.recipe_api_url, rounds.served_url) == (
        sources,
        "http://control",
        "http://inference",
    )
    assert rounds.serving is dispatcher.coordination.serving_requests
    assert rounds.tokens == ("service",)
    assert isinstance(rounds.trials, MachineTrials)
    assert rounds.work_directory == tmp_path / "artifact-work" / "recipe-rounds"
