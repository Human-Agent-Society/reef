"""Shared pieces of the harness service and backend tests: a dispatcher that trains a harness on requests alone, one
step, a stub model.

``harness_dispatcher`` is a dispatcher over an in-memory repository whose
scenarios run no recipe. ``create_harness_scenario`` makes one that starts from the
seed tree of the test, and each step starts from a training request
that gives the settings of its job: ``run_step`` drives one step of a scenario, which is one job
of its harness training component (``drive_job``). ``train_request`` is the body
of such a request for ``POST /reef/train``, and ``file_request`` files one.
``backend_step`` drives one step of a backend alone, through the phases the
job runs. ``catalog`` is the scenario's catalog rows, without the commits that
only follow a job.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import PI_SEED, HarnessJobs, head_of, objects_of

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import DirectorySource
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registration import ItemStart
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.scenario_artifacts import SNAPSHOT_ROW_KEYS
from reef.control.trainers.trainer import Trainer
from reef.core.evaluation.selection import CandidateEvaluationPlugin
from reef.core.snapshot import ItemIdentity
from reef.core.training_request import TrainingRequest
from reef.evaluation.harness.policy import ComparePolicy
from reef.harness.tree.tree import HarnessTree
from reef.inference.contracts import InferenceHandler
from reef.protocol.training.job_data import JobData
from reef.storage.scenario.store import ScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.types.results import TrainingCommit

#: The repository of each test directory, so that a dispatcher that a test opens again finds its snapshots, as a
#: restarted service finds its artifact store.
REPOSITORIES: dict[Path, ArtifactBackend] = {}


def harness_repository(tmp_path: Path) -> ArtifactBackend:
    """The in-memory repository under ``tmp_path``, the same one at each call."""
    if tmp_path not in REPOSITORIES:
        REPOSITORIES[tmp_path] = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    return REPOSITORIES[tmp_path]


def harness_dispatcher(
    tmp_path: Path,
    live: LiveObjects,
    *,
    hold_local_cycles: bool = False,
    repository: ArtifactBackend | None = None,
    storage: ScenarioStorage | None = None,
) -> Dispatcher:
    """A dispatcher over ``live`` whose scenarios run no recipe, with a durable commit history and a data store. The
    repository is ``harness_repository(tmp_path)`` unless ``repository`` is another, and the scenario storage is under
    ``tmp_path`` unless ``storage`` is another.

    A test that prepares and commits each step itself sets ``hold_local_cycles``, so no local cycle commits the
    same step a second time.
    """
    storage = SQLiteScenarioStorage(tmp_path / "agent-record") if storage is None else storage
    return assemble_dispatcher(
        harness_repository(tmp_path) if repository is None else repository,
        live=replace(live, data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        hold_local_cycles=hold_local_cycles,
        coordination=memory_coordination(),
    ).start()


def create_harness_scenario(
    dispatcher: Dispatcher,
    name: str,
    seed: HarnessTree = PI_SEED,
    *,
    activation: Mapping[str, object] | None = None,
) -> Scenario:
    """The scenario ``name`` of ``dispatcher``. A new one starts from the tree ``seed``, as from an artifact item,
    and has the activation rule ``activation``, the ``activation`` setting of ``POST /reef/scenarios/{name}/update``.
    """
    with tempfile.TemporaryDirectory(prefix="reef-harness-seed-") as directory:
        seed.write(Path(directory) / "seed")
        source = DirectorySource(Path(directory) / "seed", source_version="v1", link=False)
        # The empty tree is the start of a scenario that names none.
        start = ItemStart(ItemIdentity("seed"), "file:///seed", source) if seed.files else None
        scenario, created = dispatcher.lifecycle.create_scenario(name, start)
    if created and activation is not None:
        dispatcher.settings.set_evaluation_and_activation(name, artifact_evaluation=None, activation=activation)
    return scenario


def train_request(
    text: str, jobs: HarnessJobs | None = None, *, session: str = "3f1c2a9d0b7e", artifact_id: str = "rel-0"
) -> dict[str, Any]:
    """The body of a ``/reef/train`` request: the request ``text`` of ``session`` about the artifact ``artifact_id``,
    whose job runs with the settings of ``jobs``; without ``jobs``, the request gives no parameters."""
    body: dict[str, Any] = {"text": text, "session": session, "artifact_id": artifact_id}
    return body if jobs is None else {**body, "parameters": jobs.parameters}


def file_request(scenario: Scenario, jobs: HarnessJobs, request_id: str, *, samples: Sequence[str] = ()) -> None:
    """File the training request ``request_id`` of ``scenario``, whose job runs with the settings of ``jobs`` and reads
    the stored samples ``samples``. It wakes no trainer."""
    if scenario.training_requests is None:
        raise ValueError(f"scenario {scenario.name!r} takes no training requests")
    scenario.training_requests.file(
        TrainingRequest(
            text=f"step {request_id}",
            session="",
            artifact_id="",
            id=request_id,
            parameters=jobs.parameters,
            samples=tuple(samples),
        )
    )


def run_step(scenario: Scenario, jobs: HarnessJobs, request_id: str) -> TrainingCommit:
    """File the request ``request_id``, then commit its job; the step's result (``drive_job``)."""
    file_request(scenario, jobs, request_id)
    return drive_job(scenario)


def drive_job(scenario: Scenario, *, seconds: float = 30.0) -> TrainingCommit:
    """Commit one training job of ``scenario``'s trainer, from its submission to its end; the step's result.

    The step's result is the commit of the job's checkpoint when the step kept a tree, else the commit of the job's
    end. The training service of the dispatcher runs the job meanwhile. ``AssertionError`` when no job starts or
    the job does not end within ``seconds``.
    """
    deadline = time.monotonic() + seconds
    step: TrainingCommit | None = None
    while time.monotonic() < deadline:
        result = scenario.next_commit()
        if result is None:
            time.sleep(0.02)
            continue
        scenario.training_commits.commit(result)
        event = result.metrics["training_job"]["event"]
        if event == "checkpoint":
            step = result
        elif event != "submitted":
            return result if step is None else step
    raise AssertionError(f"scenario {scenario.name!r} ran no whole training job in {seconds}s")


def checkpoint_result(scenario: Scenario, *, seconds: float = 30.0) -> TrainingCommit:
    """Commit the submission of ``scenario``'s next job, then wait for the job's checkpoint; the result that publishes
    it, not committed yet.

    ``AssertionError`` when the job submits nothing, ends without a checkpoint, or saves none within ``seconds``.
    """
    submitted = scenario.next_commit()
    # The first calls only ask the training service to check the job.
    while submitted is None and scenario.trainer.job_check_waits:
        time.sleep(0.02)
        submitted = scenario.next_commit()
    if submitted is None or submitted.metrics["training_job"]["event"] != "submitted":
        raise AssertionError(f"scenario {scenario.name!r} submitted no job")
    scenario.training_commits.commit(submitted)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = scenario.next_commit()
        if result is None:
            time.sleep(0.02)
            continue
        if result.metrics["training_job"]["event"] != "checkpoint":
            raise AssertionError(f"the job of scenario {scenario.name!r} ended without a checkpoint")
        return result
    raise AssertionError(f"the job of scenario {scenario.name!r} saved no checkpoint in {seconds}s")


def job_backend(
    trainer: Trainer, component: str = "harness", *, dispatcher: Dispatcher | None = None
) -> HarnessBackend:
    """The backend that ``trainer``'s harness component runs the steps of ``component`` on. A trainer of
    ``dispatcher`` submits through the jobs queue, and the dispatcher's training worker runs the component."""
    harness: object = trainer.job_loop_required().component
    if dispatcher is not None:
        harness = next(built for built in dispatcher.job_components if isinstance(built, HarnessTrainingComponent))
    if not isinstance(harness, HarnessTrainingComponent):
        raise TypeError(f"trainer {trainer.scenario!r} submits no harness jobs")
    return harness.backend_for(trainer.scenario, component, objects_of(harness))


def catalog(scenario: Scenario) -> list[dict[str, Any]]:
    """The catalog rows of ``scenario``, newest first, as ``GET /reef/harness/artifacts`` lists them."""
    rows = []
    for row in scenario.artifact_catalog.harness_snapshot_rows():
        rows.append({key: value for key, value in row.items() if key not in SNAPSHOT_ROW_KEYS})
    return rows


#: Each backend's commit number: the number of steps that ``backend_step`` ran on it.
COMMIT_NUMBERS: WeakKeyDictionary[HarnessBackend, int] = WeakKeyDictionary()


def backend_step(
    backend: HarnessBackend,
    data: JobData,
    state: Mapping[str, Any],
    policy: CandidateEvaluationPlugin | None = None,
    *,
    commit_number: int | None = None,
) -> TrainingCommit:
    """One step of ``backend`` on its ``head_of`` head as a job runs it, decided by ``policy`` (a win-count
    comparison by default).

    The steps of one backend number 1, 2, ... as a scenario numbers its commits: a step that raised keeps its
    number for its retry. ``commit_number`` sets the commit number that the step follows instead, as a retry after a
    lost commit or a resumed scenario sees it. A failure aborts the step.
    """
    commit_number = COMMIT_NUMBERS.get(backend, 0) if commit_number is None else commit_number
    prepared = backend.prepare_job(data, state, commit_number, head=head_of(backend))
    if prepared.candidate is None:
        result = TrainingCommit(prepared.state, prepared.metrics)
    else:
        selection = ComparePolicy(backend) if policy is None else policy
        try:
            decision = selection.decide(prepared.candidate, selection.evaluate(prepared.candidate))
            result = backend.settle_job(prepared, decision)
        except BaseException:
            backend.abort_job(prepared)
            raise
    COMMIT_NUMBERS[backend] = commit_number + 1
    return result


async def wait_for_rows(scenario: Scenario, count: int, seconds: float = 30.0) -> list[dict[str, Any]]:
    """Return the catalog once it holds ``count`` rows and the current training job has finished committing."""
    for _ in range(int(seconds / 0.05)):
        rows = catalog(scenario)
        if len(rows) >= count and not scenario.trainer.job_running and not scenario.trainer.has_pending_commit:
            return rows
        await asyncio.sleep(0.05)
    raise AssertionError(f"the catalog did not reach {count} rows in {seconds}s: {catalog(scenario)}")


class EchoInference(InferenceHandler):
    """An upstream that answers every call with one assistant message."""

    async def inference(self, artifact: Any, path: str, payload: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


__all__ = [
    "EchoInference",
    "backend_step",
    "catalog",
    "checkpoint_result",
    "create_harness_scenario",
    "drive_job",
    "file_request",
    "harness_dispatcher",
    "harness_repository",
    "job_backend",
    "run_step",
    "train_request",
    "wait_for_rows",
]
