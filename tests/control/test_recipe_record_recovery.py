"""A restarted scenario goes on with the records that its recipe read before: no pair of a call and its report trains
twice, and a call that waits for its report is read again. These tests end with the recipe classes."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import wait_until
from tests.support.records import report, token_inference
from tests.support.runtime_stubs import StubTrainingComponent, live_objects
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.stages import PipelineSpec
from reef.core.training_jobs import SavedCheckpoint
from reef.core.trajectory.atif import source_record_id
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitRecord
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage


class SourceRecordingComponent(StubTrainingComponent):
    """A training component that records the source records of each batch it trained."""

    def __init__(self, checkpoint_root: Path | None = None) -> None:
        super().__init__(checkpoint_root)
        self.trained_data: list[list[str]] = []

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        self.trained_data.append([source_record_id(sample) for sample in job.data.read().samples])
        return super().train(job)


def build_training_dispatcher(
    component,
    tmp_path,
    backend_factory,
    *,
    agent_record_dir=None,
    hold_local_cycles=False,
):
    return assemble_dispatcher(
        backend_factory,
        live=live_objects(component),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(agent_record_dir),
        hold_local_cycles=hold_local_cycles,
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()


def served_artifact_id(dispatcher: Dispatcher, scenario: str = "math") -> str:
    """The artifact that serves the scenario now: fresh inference records name it, so they pass the staleness
    check."""
    return dispatcher.lifecycle.registry.get_or_create(scenario).serving_artifact_id()


def scenario_database(agent_record_dir, scenario: str = "math"):
    key = hashlib.sha256(scenario.encode("utf-8")).hexdigest()
    return agent_record_dir / f"{key}.sqlite3"


def committed_records(agent_record_dir, scenario: str = "math") -> tuple[CommitRecord, ...]:
    with SQLiteScenarioDatabase(scenario_database(agent_record_dir, scenario)) as records:
        return records.commit_history().records()


def repository_factory(tmp_path):
    """The in-memory repository factory over an empty test base."""
    return InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")


def wait_for_commit(dispatcher: Dispatcher, commit_number: int, *, scenario: str = "math") -> None:
    wait_until(
        lambda: dispatcher.lifecycle.registry.get_or_create(scenario).commit_number >= commit_number,
        message="async training did not commit",
    )


def wait_for_jobs(dispatcher: Dispatcher, count: int, *, scenario: str = "math") -> None:
    """Wait until the scenario's trainer committed the end of ``count`` training jobs."""
    wait_until(
        lambda: dispatcher.lifecycle.registry.get_or_create(scenario).trainer.state["finished_jobs"] >= count,
        message="the training job did not finish",
    )


def train_pair(dispatcher: Dispatcher, index: int, artifact_id: str | None = None) -> None:
    """Send inference ``i<index>`` (answered by ``artifact_id``, else by the served artifact) and its report
    ``r<index>``, then wait until ``index`` training jobs ended."""
    answered = served_artifact_id(dispatcher) if artifact_id is None else artifact_id
    dispatcher.records.accept_record(token_inference(f"i{index}", artifact_id=answered))
    dispatcher.records.accept_record(report(f"r{index}", f"i{index}"))
    wait_for_jobs(dispatcher, index)


class ProtectAllSamples(ThresholdSamples):
    """Pairs like SFT but never releases a row: no record is releasable."""

    def releasable_record_ids(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class ProtectAllRecipe(TestPolicyRecipe):
    """The test policy recipe over ``ProtectAllSamples``."""

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(ProtectAllSamples, ThresholdJobData)


@pytest.mark.unit
def test_recovery_resumes_record_progress_without_retraining(dispatcher_stack, tmp_path) -> None:
    """Consumed rows must never be trained twice, even when they survive compaction.

    The protect-all stage keeps every row physically present, and recovery
    reads from sequence 0, so it must skip the consumed pair that the history
    names, or the pair would train again.
    """
    agent_record_dir = tmp_path / "agent-record"
    backend_factory = repository_factory(tmp_path)

    def build(component):
        return dispatcher_stack.enter_context(
            assemble_dispatcher(
                backend_factory,
                live=live_objects(component),
                local_artifact_dir=tmp_path / "staged",
                scenario_storage=SQLiteScenarioStorage(agent_record_dir),
                coordination=memory_coordination(),
                recipes=FixedRecipe(ProtectAllRecipe()),
            ).start()
        )

    first_component = SourceRecordingComponent(tmp_path / "first")
    first = build(first_component)
    train_pair(first, 1)
    assert first_component.trained_data == [["i1"]]
    # Nothing was compacted: the consumed pair is still visible to training reads.
    assert first.lifecycle.registry.get_or_create("math").records.read("math", "i1") is not None
    first.close()

    second_component = SourceRecordingComponent(tmp_path / "second")
    second = build(second_component)
    recovered = second.lifecycle.registry.get_or_create("math")

    train_pair(second, 2)
    # The only newly trained batch is the genuinely new pair; i1 never retrains.
    assert second_component.trained_data == [["i2"]]
    wait_for_commit(second, 6)
    assert recovered.commit_number == 6
    second.close()


@pytest.mark.unit
def test_recovery_replays_retained_rows_behind_the_watermark(dispatcher_stack, tmp_path) -> None:
    """Issue #344: the consumption cursor passes rows whose batches have not trained.

    The drain that readies the first batch also consumes the next batch's
    inference, so the committed high-water mark covers it while retention
    keeps it stored. Recovery must feed that row back to the rebuilt
    processor; otherwise the second report waits forever on a reference that
    can never be pushed again and training stalls silently. The consumed
    first pair, compacted and so absent from replay, still never trains twice.
    """
    agent_record_dir = tmp_path / "agent-record"
    backend_factory = repository_factory(tmp_path)
    # The components save no checkpoint, so the root snapshot serves both inferences and neither is stale.
    first_component = SourceRecordingComponent()
    first = build_training_dispatcher(first_component, tmp_path, backend_factory, agent_record_dir=agent_record_dir)
    base_artifact_id = served_artifact_id(first)
    first.records.accept_record(token_inference("i1", artifact_id=base_artifact_id))
    first.records.accept_record(token_inference("i2", artifact_id=base_artifact_id))
    first.records.accept_record(report("r1", "i1"))
    wait_for_jobs(first, 1)
    assert first_component.trained_data == [["i1"]]
    # The second inference sits below the committed watermark yet survives
    # compaction: it is protected, and only processor memory knew about it.
    assert committed_records(agent_record_dir)[-1].high_water_sequence == 3
    assert first.lifecycle.registry.get_or_create("math").records.read("math", "i2") is not None
    first.close()

    second_component = SourceRecordingComponent()
    second = dispatcher_stack.enter_context(
        build_training_dispatcher(second_component, tmp_path, backend_factory, agent_record_dir=agent_record_dir)
    )
    second.lifecycle.registry.get_or_create("math")
    assert served_artifact_id(second) == base_artifact_id

    second.records.accept_record(report("r2", "i2"))
    wait_for_jobs(second, 2)
    # The replayed inference pairs with the late report; i1 never retrains.
    assert second_component.trained_data == [["i2"]]
