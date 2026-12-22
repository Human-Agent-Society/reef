"""Apply and recover the starting checkpoint of a component trainer."""

from reef.artifact.artifact import Artifact
from reef.control.scenario.commit_artifacts import CommitArtifacts
from reef.control.trainers.trainer import ComponentTrainer


def training_start(trainer: ComponentTrainer, snapshot: Artifact, *, single: bool) -> str:
    """Validate the component files and return the backend start without changing the trainer.

    Flat snapshots have no component key. Only the files required by this backend are fetched.
    A request can use the returned start for one job without changing subsequent jobs.
    """
    data = trainer.trainer.data
    return data.import_start(snapshot.component_files(None if single else trainer.component, data.start_files))


def resume_training_starts(artifacts: CommitArtifacts) -> None:
    """Replay the last start per trainer if no later training commit already includes it.

    The scenario lock serializes recovery with publication. The committed snapshot identifies the
    start across retries. Uncommitted imports and activation-only records never change it.
    """
    commits = artifacts.commits
    with commits.lock:
        records = commits.snapshot_queries.records()
        for trainer in artifacts.trainers:
            name = artifacts.component_on_record(trainer.component)
            for record in reversed(records):
                if artifacts.own_record(record, name):
                    break
                if record.operation not in ("train_from", "sync") or not artifacts.starts_trainer(
                    record, trainer.component
                ):
                    continue
                snapshot = commits.repository.snapshot(record.snapshot)
                trainer.trainer.data.start_from(
                    training_start(trainer, snapshot, single=artifacts.binding.components.single)
                )
                break
