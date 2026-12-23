"""Shared pieces of the harness service and backend tests: a seeded dispatcher, one step, a stub model.

``harness_dispatcher`` is a dispatcher over an in-memory repository, so a
new scenario's root snapshot is the recipe's seed tree (``default_start``).
``seed_root`` is that root for a trainer that a test builds outside a
scenario.
``run_step`` drives one step of a scenario, which is one job of its harness
training component (``drive_job``); ``backend_step`` drives one step of a
backend alone, through the phases the job runs. ``catalog`` is the
scenario's catalog rows, without the commits that only follow a job.
``train_request`` is the body of a ``/reef/train`` request.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

from tests.support.component_trainers import advance_job
from tests.support.harness_jobs import head_of, objects_of
from tests.support.samples import data_storage
from tests.support.samples_service import make_samples

from reef.artifact.artifact import Artifact
from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.scenario_artifacts import SNAPSHOT_ROW_KEYS
from reef.control.trainers.trainer import Trainer
from reef.core.evaluation.selection import CandidateEvaluationPlugin
from reef.core.snapshot import RootSource
from reef.evaluation.harness.policy import ComparePolicy
from reef.inference.contracts import InferenceHandler
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobData
from reef.storage.sql.coordination.store import memory_coordination
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.manager import TrainingManager
from reef.train.types.results import TrainingCommit

#: The repository of each test directory, so that a dispatcher that a test opens again finds its snapshots, as a
#: restarted service finds its artifact store.
REPOSITORIES: dict[Path, ArtifactBackend] = {}


def harness_repository(tmp_path: Path) -> ArtifactBackend:
    """The in-memory repository under ``tmp_path``, the same one at each call; a new scenario's root snapshot holds
    the recipe's seed tree."""
    if tmp_path not in REPOSITORIES:
        REPOSITORIES[tmp_path] = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    return REPOSITORIES[tmp_path]


def seed_root(recipe: HarnessEvolutionRecipe) -> ScenarioRoot:
    """The root snapshot of a scenario created from ``recipe``'s default start, as a local tree in the temporary
    directory, under the seed tree's checksum."""
    directory = Path(tempfile.gettempdir()) / "reef-test-seed-roots" / recipe.seed.checksum()
    if not directory.is_dir():
        recipe.seed.write(directory)
    return ScenarioRoot(Artifact.local(directory), RootSource("default", inputs=recipe.default_start().inputs))


@dataclass(frozen=True)
class ModeRecipes(RecipeLoader):
    """Gives each scenario that mounts no recipe ``recipe``, and loads a mounted recipe as ``recipe`` in the mounted
    ``config.training_mode`` (``auto`` when the config names none).

    Values: ``recipe`` is any recipe object. Purpose: a test passes it to ``harness_dispatcher`` to change a
    scenario's training mode with a mount, the one way to change it.
    """

    recipe: Recipe

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        return replace(self.recipe, training_mode=recipe.get("config", {}).get("training_mode", "auto"))

    def unmounted(self) -> Recipe:
        return self.recipe


def mode_mount(training_mode: str) -> dict[str, Any]:
    """A recipe setting that ``ModeRecipes`` loads in ``training_mode``."""
    return {
        "implementation": "reef.control.recipe.harness:HarnessEvolutionRecipe",
        "config": {"training_mode": training_mode},
    }


def train_request(text: str, *, session: str = "3f1c2a9d0b7e", artifact_id: str = "rel-0") -> dict[str, str]:
    """The body of a ``/reef/train`` request: the request ``text`` of ``session`` about the artifact ``artifact_id``."""
    return {"text": text, "session": session, "artifact_id": artifact_id}


def harness_dispatcher(
    tmp_path: Path,
    recipe: Recipe,
    live: LiveObjects,
    *,
    hold_local_cycles: bool = False,
    training_manager: TrainingManager | None = None,
) -> Dispatcher:
    """A dispatcher over ``recipe`` and its ``live`` objects, with a seeded repository, a durable commit history
    and a data store. A scenario mounts ``recipe`` in another training mode with ``mode_mount`` (``ModeRecipes``).

    A test that prepares and commits each step itself sets ``hold_local_cycles``, so no local cycle commits the
    same step a second time. ``training_manager`` decides what the scenarios in ``auto`` mode train.
    """
    storage = data_storage(tmp_path / "agent-record")
    return assemble_dispatcher(
        harness_repository(tmp_path),
        live=replace(live, data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        record_storage=storage.inner,
        hold_local_cycles=hold_local_cycles,
        coordination=memory_coordination(),
        training_manager=training_manager,
        recipes=ModeRecipes(recipe),
    ).start()


def report_records(scenario: str, suffix: str, *, prompt: str = "q", score: float = 0.0) -> tuple[AgentRecord, ...]:
    """One inference record ``i<suffix>`` and the scored report ``r<suffix>`` on it: one trace sample."""
    return (
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.INFERENCE,
            payload={"messages": [{"role": "user", "content": prompt}]},
            agent_record_id=f"i{suffix}",
        ),
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.REPORT,
            payload={"score": score, "references": [f"i{suffix}"]},
            agent_record_id=f"r{suffix}",
        ),
    )


def report_once(scenario: Scenario, suffix: str, *, prompt: str = "q", score: float = 0.0) -> None:
    """One trace sample through the record store and the samples service, without waking the trainer: enough for
    one step."""
    for record in report_records(scenario.name, suffix, prompt=prompt, score=score):
        scenario.records.append_result(record)
    make_samples(scenario)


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


def drive_trainer_job(trainer: Trainer, *, seconds: float = 30.0) -> TrainingCommit | None:
    """Commit one job of ``trainer``, built alone from a harness recipe, from its submission to its end; the step's
    result as ``drive_job`` gives it, or None when the trainer has no job to submit.

    The trainer's harness component runs its jobs in this process. ``AssertionError`` when the job does not end
    within ``seconds``.
    """
    trainer.job_loop_required().component.start_jobs()
    deadline = time.monotonic() + seconds
    step: TrainingCommit | None = None
    submitted = False
    while time.monotonic() < deadline:
        result = advance_job(trainer.jobs)
        if result is None:
            if not submitted:
                return None
            time.sleep(0.02)
            continue
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(result))
        event = result.metrics["training_job"]["event"]
        if event == "submitted":
            submitted = True
        elif event == "checkpoint":
            step = result
        else:
            return result if step is None else step
    raise AssertionError(f"the job of trainer {trainer.scenario!r} did not end in {seconds}s")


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


def run_step(scenario: Scenario, suffix: str) -> TrainingCommit:
    """One report, then the job of the step it wakes, committed; the step's result (``drive_job``)."""
    report_once(scenario, suffix)
    return drive_job(scenario)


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
    "drive_job",
    "drive_trainer_job",
    "harness_dispatcher",
    "harness_repository",
    "job_backend",
    "report_once",
    "report_records",
    "run_step",
    "wait_for_rows",
]
