"""Apply and recover the starting checkpoint of a component trainer."""

from reef.artifact.artifact import Artifact
from reef.control.scenario.commit_artifacts import CommitArtifacts
from reef.control.trainers.trainer import ComponentTrainer


def training_start(trainer: ComponentTrainer, snapshot: Artifact, *, single: bool) -> str:
    """Validate the component files and return the backend start without changing the trainer.

    Flat snapshots have no component key. Only the files required by this backend are fetched.
    A request can use the returned start for one job without changing subsequent jobs.
    """
    files = snapshot.component_files(None if single else trainer.component, trainer.trainer.start_files)
    return trainer.trainer.import_start(files)


def resume_training_starts(artifacts: CommitArtifacts) -> None:
    """Replay the last start per trainer if no later training commit already includes it.

    The scenario lock serializes recovery with publication. The committed snapshot identifies the
    start across retries. Uncommitted imports and activation-only records never change it.
    """
    commits = artifacts.commits
    with commits.lock:
        records = commits.snapshot_queries.records()
        for trainer in artifacts.trainers:
            record = artifacts.start_record(records, trainer.component)
            if record is None or record.operation == "training":
                continue
            own = artifacts.own_records(records, trainer.component)
            if own and own[-1].commit_number > record.commit_number:
                continue
            snapshot = commits.repository.snapshot(record.snapshot)
            trainer.trainer.start_from(training_start(trainer, snapshot, single=artifacts.binding.components.single))
