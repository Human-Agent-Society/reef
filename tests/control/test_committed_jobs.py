"""A trainer reads the request and the newest artifact of each of its jobs from its commit records."""

import pytest

from reef.control.trainers.trainer_types import CommittedJob, committed_jobs
from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import SnapshotRef
from reef.samples.generated_tasks.training import task_sample_prefix
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import consumed_sample_id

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


@pytest.mark.unit
def test_the_commits_of_a_job_give_its_request_and_the_artifact_of_its_last_checkpoint() -> None:
    records = [
        commit(1, None),
        commit(2, "job-1", metrics={"training_request": {"id": "request-1", "text": "round 1"}}),
        commit(3, "job-2"),
        commit(4, "job-1", "a1"),
        commit(5, "job-1", "a2"),
        commit(6, "job-1"),
        commit(7, "job-2"),
    ]
    assert committed_jobs(records) == {
        "job-1": CommittedJob("request-1", "a2"),
        "job-2": CommittedJob(None, None),
    }
    assert committed_jobs([]) == {}


def job_commits(job_id: str, number: int, request_id: str | None, error: str | None) -> list[CommitRecord]:
    """The submission, the checkpoint and the end of ``job_id``, as commits ``number`` to ``number + 2``."""
    request = {} if request_id is None else {"training_request": {"id": request_id}}
    ended = {"event": "finished"} if error is None else {"event": "failed", "error": error}
    task = consumed_sample_id(task_sample_prefix("s", "") + f"task-{job_id}@1")
    return [
        commit(number, job_id, metrics=request, consumed_ids=frozenset({task, "record"})),
        commit(number + 1, job_id, f"a{number}", metrics={"training_job": {"event": "checkpoint"}}),
        commit(number + 2, job_id, metrics={"training_job": ended}),
    ]


@pytest.mark.unit
def test_the_commits_of_a_job_read_in_parts_say_the_same_as_the_whole_history() -> None:
    history = [*job_commits("job-1", 1, "request-1", None), *job_commits("job-2", 4, None, "out of memory")]
    whole = committed_jobs(history)
    assert whole == {
        "job-1": CommittedJob("request-1", "a1", "finished", None, frozenset({"task-job-1"})),
        "job-2": CommittedJob(None, "a4", "failed", "out of memory", frozenset({"task-job-2"})),
    }
    for split in range(len(history) + 1):
        earlier = committed_jobs(history[:split])
        kept = dict(earlier)
        assert committed_jobs(history[split:], earlier) == whole
        assert earlier == kept, "the call changes no earlier result"
