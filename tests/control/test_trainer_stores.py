"""How control decides the ``TrainerStores`` of a scenario that an older Reef stored without them."""

from __future__ import annotations

import pytest
from tests.support.records import memory_records

from reef.artifact.components import ComponentSpec, ScenarioComponents
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.factory_recovery import decided_trainer_stores
from reef.control.trainers import builder
from reef.control.trainers.builder import TrainerSpec
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import SnapshotRef
from reef.core.trainer_stores import TrainerStores
from reef.samples.base import NoSamples
from reef.storage.scenario.commits import CommitRecord
from reef.train.jobs.base import NoJobData


def commit(
    number: int,
    component: str | None = None,
    backend: str | None = None,
    *,
    operation: str = "training",
    tree: str = "",
) -> CommitRecord:
    """A commit that names ``component``, whose job ran on ``backend`` and which binds the harness artifact
    ``tree``."""
    metrics = None if backend is None else {"training_job": {"job_id": f"job-{number}", "backend": backend}}
    if operation == "import":
        metrics = {"source": {"uri": "file:///tree", "version": ""}}
    return CommitRecord(
        scenario="s",
        commit_number=number,
        snapshot=SnapshotRef(f"snapshot:{number}", "base"),
        checkpoint=operation != "train_from",
        algorithm_state={} if operation == "training" else None,
        high_water_sequence=number if operation == "training" else 0,
        high_water_offset=number if operation == "training" else 0,
        operation=operation,
        components={"weights": "w0", "harness": tree} if operation == "import" else None,
        selection=ArtifactSelection({"weights": "w0", "harness": tree}) if tree else None,
        component=component,
        metrics=metrics,
    )


BOTH = ("weights", "harness")


@pytest.mark.parametrize(
    ("records", "trained", "named", "expected"),
    [
        # The history tells the owner, whichever trainers the scenario has now.
        ([commit(1, backend="harness")], BOTH, False, TrainerStores("harness")),
        ([commit(1, backend="harness")], ("weights",), False, TrainerStores("harness")),
        ([commit(1, backend="slime")], ("harness",), False, TrainerStores("weights")),
        ([commit(1, backend="slime"), commit(2, "harness", "harness")], ("harness",), False, TrainerStores("weights")),
        # A start of an imported tree, before the first job, tells it too.
        (
            [
                commit(1, "harness", operation="import", tree="h1"),
                commit(2, operation="train_from", tree="h1"),
            ],
            BOTH,
            False,
            TrainerStores("harness"),
        ),
        # The trainers of a composite recipe named each commit: each goes on with its name as the key.
        ([commit(1, "weights", "slime")], BOTH, False, TrainerStores("weights", "weights")),
        ([commit(1, "harness", "harness")], ("harness",), False, TrainerStores("harness", "harness")),
        # Its other trainer trained nothing: a first commit of a lone harness trainer names none.
        ([commit(1, "weights", "slime")], ("harness",), False, TrainerStores("harness")),
        # Nothing trained yet: the trainers of now tell it.
        ([], BOTH, False, TrainerStores("weights")),
        ([], ("harness",), False, TrainerStores("harness")),
        ([], BOTH, True, TrainerStores("weights", "weights")),
    ],
)
def test_the_owner_is_what_the_history_tells_else_the_trainers(records, trained, named, expected) -> None:
    assert decided_trainer_stores(records, trained, named=named, unnamed_data=False) == (expected, True)


@pytest.mark.parametrize("trained", [("harness",), ("weights",), BOTH])
def test_data_of_an_unknown_trainer_gets_no_owner(trained) -> None:
    unknown = (TrainerStores(None), False)
    assert decided_trainer_stores([], trained, named=False, unnamed_data=True) == unknown
    # A skipped request, or a commit of a trainer that has its own name, does not tell whose the unnamed data is.
    assert decided_trainer_stores([commit(1)], trained, named=False, unnamed_data=False) == unknown
    named = [commit(1, "harness", "harness")]
    assert decided_trainer_stores(named, trained, named=False, unnamed_data=True) == unknown
    # A job without a component tells it.
    told = [commit(1, backend="slime")]
    assert decided_trainer_stores(told, trained, named=False, unnamed_data=True) == (TrainerStores("weights"), True)


def test_a_process_that_trains_nothing_is_not_certain() -> None:
    assert decided_trainer_stores([], (), named=False, unnamed_data=False) == (TrainerStores("weights"), False)


def test_a_job_state_keeps_the_component_that_it_names() -> None:
    named = JobLoopState("tree", component="harness")
    assert JobLoopState.from_dict(named.to_dict()) == named
    # The state of the owner has the keys that each release reads.
    assert set(JobLoopState("tree").to_dict()) == {"start", "jobs", "finished_jobs", "last_job"}


def test_a_trainer_has_no_key_of_another_component() -> None:
    trainer = Trainer.build("s", memory_records("s"), pipeline_factory=TrainingPipeline)
    try:
        assert [ComponentTrainer("harness", trainer, key).key for key in ("", "harness")] == ["", "harness"]
        with pytest.raises(ValueError, match="must be empty or that name"):
            ComponentTrainer("harness", trainer, "weights")
    finally:
        trainer.close()


@pytest.mark.parametrize("failing", ["build_trainer", "send_samples"])
def test_a_trainer_that_fails_to_build_closes_the_others(monkeypatch, failing: str) -> None:
    built: list[Trainer] = []
    closed: list[Trainer] = []
    build, close = builder.build_trainer, Trainer.close

    def build_one(*args, **kwargs) -> Trainer:
        if failing == "build_trainer" and len(built) == 2:
            raise RuntimeError("no third trainer")
        built.append(build(*args, **kwargs))
        return built[-1]

    def send_samples(spec, trainer, *args) -> None:
        if failing == "send_samples" and len(built) == 2:
            raise RuntimeError("no third trainer")

    def close_one(trainer: Trainer) -> None:
        closed.append(trainer)
        close(trainer)
        if trainer is built[0]:
            raise OSError("the store is gone")

    monkeypatch.setattr(builder, "build_trainer", build_one)
    monkeypatch.setattr(builder, "send_samples", send_samples)
    monkeypatch.setattr(Trainer, "close", close_one)
    stages = PipelineSettings.from_setting(None, spec=PipelineSpec(NoSamples, NoJobData), environ={})
    names = ("weights", "harness", "other")
    specs = builder.ComponentTrainerSpecs({name: TrainerSpec(name=name, stages=stages) for name in names})
    # The error of the build is raised, also when a close fails.
    with pytest.raises(RuntimeError, match="no third trainer"):
        builder.build_trainers(
            specs,
            "s",
            memory_records("s"),
            components=ScenarioComponents({name: ComponentSpec() for name in names}),
            algorithm_states={},
        )
    assert len(built) == 2 and closed == built
