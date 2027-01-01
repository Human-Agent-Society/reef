"""A trainer reads the request and the newest artifact of each of its jobs from its commit records."""

from itertools import combinations

import pytest

from reef.control.trainers.trainer_types import CommittedJob, committed_jobs
from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import SnapshotRef
from reef.storage.scenario.commits import CommitRecord

STEP = {"algorithm_state": {}, "high_water_sequence": 0, "high_water_offset": 0, "scenario": "s"}


def commit(number: int, job_id: str | None, artifact_id: str | None = None, **fields: object) -> CommitRecord:
    """The training commit ``number`` of the job ``job_id``, which published ``artifact_id`` when it is not None."""
    if artifact_id is None:
        return CommitRecord(
            commit_number=number,
            snapshot=SnapshotRef("a0", None),
            checkpoint=False,
            training_job_id=job_id,
            **STEP,
            **fields,
        )
    return CommitRecord(
        commit_number=number,
        snapshot=SnapshotRef(artifact_id, None),
        checkpoint=True,
        selection=ArtifactSelection({"model": artifact_id}),
        training_job_id=job_id,
        **STEP,
        **fields,
    )


@pytest.mark.property
def test_the_commits_of_a_job_give_its_request_and_the_artifact_of_its_last_checkpoint() -> None:
    # Interleave another job at every pair of positions, preserving each job's own order.
    for background in combinations(range(2, 8), 2):
        records = [commit(1, None)]
        checkpoints = iter((None, "a1", "a2", None))
        first = True
        for number in range(2, 8):
            if number in background:
                records.append(commit(number, "job-2"))
            else:
                request = {"training_request": {"id": "request-1", "text": "round 1"}} if first else {}
                records.append(commit(number, "job-1", next(checkpoints), metrics=request))
                first = False
        persisted = [CommitRecord.from_dict(record.to_dict()) for record in records]
        assert committed_jobs(persisted) == {
            "job-1": CommittedJob("request-1", "a2"),
            "job-2": CommittedJob(None, None),
        }
    assert committed_jobs([]) == {}
