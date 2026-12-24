"""The job loop: plan, submission, checkpoint publications and job ends, against a fake training component."""

from __future__ import annotations

import json
import math
import tracemalloc
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.component_trainers import advance_job
from tests.support.records import memory_records
from tests.support.request_training import queue_trainer_request, request_trainer
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.samples import open_sample_store
from tests.support.samples_service import make_samples
from tests.support.task_service_stubs import task_for
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

from reef.artifact.artifact import Artifact
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import Trainer
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobData, JobOutcome
from reef.samples.base import SampleStage
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportStage
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import ScenarioRoot, TrainingComponent
from reef.train.jobs.base import Jobs
from reef.train.jobs.sft import SFTJobData


class FakeFacts(LocalFacts):
    """The facts of ``FakeComponent``: ``concurrent_jobs`` is ``concurrent``."""

    name = "fake"

    def __init__(self, concurrent: bool) -> None:
        self.concurrent_jobs = concurrent


class FakeComponent(TrainingComponent):
    """Records each job; a test sets what ``status`` reports."""

    def __init__(self, *, runs_concurrent_jobs: bool = False) -> None:
        super().__init__(FakeFacts(runs_concurrent_jobs))
        self.jobs: list[TrainingJob] = []
        self.statuses: dict[str, JobStatus] = {}
        self.cancelled: list[str] = []
        self.imported: list[Path] = []

    def root_start(self, root: ScenarioRoot) -> str:
        return "fake:base"

    def import_start(self, artifact_dir: Path) -> str:
        self.imported.append(artifact_dir)
        return f"fake:{artifact_dir.name}"

    def submit(self, job: TrainingJob) -> None:
        self.jobs.append(job)
        self.statuses.setdefault(job.job_id, JobStatus(job.job_id, "running"))

    def status(self, job_id: str) -> JobStatus:
        return self.statuses[job_id]

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)


def batch(name: str = "b") -> JobData:
    return JobData(name, (policy_trajectory(f"s-{name}", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1"),))


FINISHED = JobOutcome("j0", "fake", "finished")


@pytest.fixture
def component():
    return FakeComponent()


#: The parameters that the tests submit with each job, as a recipe's stage gives them.
PARAMETERS = {"objective": "sft"}


def loop_with(component, *, scenario="math"):
    return JobLoop(component, scenario=scenario)


@pytest.mark.unit
def test_last_job_is_set_exactly_when_a_job_has_ended():
    assert JobLoopState("/s", (), 1, FINISHED).last_job == FINISHED
    for finished_jobs, last_job in ((1, None), (0, FINISHED)):
        with pytest.raises(ValueError, match="exactly when no job has ended"):
            JobLoopState("fake:base", finished_jobs=finished_jobs, last_job=last_job)
    with pytest.raises(TypeError, match="JobOutcome"):
        JobLoopState("/s", finished_jobs=1, last_job=FINISHED.to_dict())  # type: ignore[arg-type]


@pytest.mark.unit
def test_a_job_outcome_has_an_error_exactly_when_the_job_failed():
    failed = JobOutcome("j", "fake", "failed", error="boom")
    assert JobOutcome.from_dict(failed.to_dict()) == failed
    assert FINISHED.to_dict() == {"job_id": "j0", "backend": "fake", "event": "finished", "metrics": {}}
    with pytest.raises(ValueError, match="exactly when the job failed"):
        JobOutcome("j", "fake", "failed")
    with pytest.raises(ValueError, match="exactly when the job failed"):
        JobOutcome("j", "fake", "finished", error="boom")
    with pytest.raises(ValueError, match="finished or failed"):
        JobOutcome("j", "fake", "running")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        JobOutcome("j", "fake", "finished", {"loss": math.nan})
    with pytest.raises(ValueError, match="keys"):
        JobOutcome.from_dict({**FINISHED.to_dict(), "extra": 1})


@pytest.mark.unit
def test_a_ready_batch_is_one_submitted_job_whose_commit_consumes_it(component):
    loop = loop_with(component)
    submitted = loop.submit(JobLoopState("fake:base"), batch(), PARAMETERS)
    result = submitted.result
    [job] = component.jobs
    assert (job.backend, job.start, job.parameters) == ("fake", "fake:base", {"objective": "sft"})
    assert result.artifact is None and result.training_job_id == job.job_id
    assert result.metrics["training_job"] == {"job_id": job.job_id, "backend": "fake", "event": "submitted"}
    assert JobLoopState.from_dict(result.state).jobs == (RunningJob(job.job_id, "fake:base"),)
    # The same rows are the same job, whatever the batch's number; another scenario's are another job.
    assert (
        loop.submit(
            JobLoopState("fake:base"), JobData("renumbered", batch().samples), PARAMETERS
        ).result.training_job_id
        == job.job_id
    )
    other_scenario = loop_with(component, scenario="code").submit(JobLoopState("fake:base"), batch(), PARAMETERS)
    assert other_scenario.result.training_job_id != job.job_id
    # The next job of the same trainer is another job, even with the same data from the same start.
    later = loop.submit(JobLoopState("fake:base", finished_jobs=1, last_job=FINISHED), batch(), PARAMETERS)
    assert later.result.training_job_id != job.job_id


@pytest.mark.unit
def test_a_request_names_one_job_whatever_changes_between_two_submissions(component):
    loop = loop_with(component)
    state = JobLoopState("fake:base")

    def job_id(request_id: str, state: JobLoopState, name: str = "one", parameters=PARAMETERS) -> str:
        request = TrainingRequest("prefer tests", "session-1", "artifact-1", id=request_id)
        return loop.job_id(state, state.start, replace(batch(name), request=request), parameters)

    first = job_id("r1", state)
    assert first == job_id("r1", JobLoopState("fake:base", finished_jobs=1, last_job=FINISHED))
    assert first == job_id("r1", JobLoopState("fake:other"), "two", {"learning_rate": 0.5})
    assert first != job_id("r2", state)
    beside = JobLoop(component, scenario=loop.scenario, scenario_component="harness")
    request = TrainingRequest("prefer tests", "session-1", "artifact-1", id="r1")
    assert first != beside.job_id(state, "fake:base", replace(batch(), request=request), PARAMETERS)


@pytest.mark.unit
def test_naming_a_job_hashes_the_key_of_its_rows_and_holds_no_row(component):
    """A request can name tens of thousands of trajectories, whose content is gigabytes, and the control process
    names the job. So the identity hashes the rows' key, and no string of the rows is ever built."""
    loop = loop_with(component)
    rows = tuple(
        policy_trajectory(f"s-{index}", tuple(range(4000)), (1,) * 3999, (-0.1,) * 3999, 1.0, artifact_id="v1")
        for index in range(16)
    )
    data = JobData("math:request:r1", rows)
    row_bytes = len(json.dumps(JobData("one", rows[:1]).to_dict()["samples"][0], separators=(",", ":")))

    tracemalloc.start()
    try:
        loop.job_id(JobLoopState("fake:base"), "fake:base", data, PARAMETERS)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # The peak is one row, as a str and as its UTF-8. A string of all the rows takes 16 rows or more. The limit is
    # between the two, because the trace also counts what other threads allocate.
    assert peak < 10 * row_bytes
    # The key stands for the rows: equal rows keep one ID, and dropping one gives another.
    one_id, same_id, other_id = (
        loop.job_id(JobLoopState("fake:base"), "fake:base", named, PARAMETERS)
        for named in (JobData("r1", rows[:2]), JobData("r2", rows[:2]), JobData("r1", rows[:1]))
    )
    assert one_id == same_id != other_id


@pytest.mark.unit
def test_every_job_names_its_scenario_component_and_the_job_that_the_trainer_committed_last(component):
    loop = JobLoop(component, scenario="math", scenario_component="weights")
    loop.submit(JobLoopState("fake:base"), batch(), PARAMETERS)
    ended = JobOutcome("job-0", "fake", "finished")
    loop.submit(JobLoopState("fake:base", finished_jobs=1, last_job=ended), batch(), PARAMETERS)
    assert [(job.component, job.previous_job_id) for job in component.jobs] == [
        ("weights", None),
        ("weights", "job-0"),
    ]


@pytest.mark.unit
def test_a_component_without_concurrent_jobs_runs_one_job_at_a_time(component):
    loop = loop_with(component)
    running = JobLoopState("fake:base", (RunningJob("job-1", "fake:other", train_from="a1"),))
    for named in ({}, {"start": "fake:other", "train_from": "a2"}):
        with pytest.raises(ValueError, match="one such job at a time"):
            loop.submit(running, batch(), PARAMETERS, **named)
    assert component.jobs == []
    # Without a running job there is no news.
    assert loop.poll(JobLoopState("fake:base")) is None
    with pytest.raises(ValueError, match="has not ended"):
        loop.end(running, running.jobs[0], JobStatus("job-1", "running"))


@pytest.mark.unit
def test_jobs_with_their_own_start_run_beside_the_one_job_that_continues_the_training_start():
    component = FakeComponent(runs_concurrent_jobs=True)
    loop = loop_with(component)
    state = JobLoopState("fake:base")
    submissions = (
        (batch("one"), {"start": "fake:a1", "train_from": "a1"}),
        (batch("two"), {"start": "fake:a2", "train_from": "a2"}),
        (batch("three"), {}),
    )
    for data, named in submissions:
        state = JobLoopState.from_dict(loop.submit(state, data, PARAMETERS, **named).result.state)
    first, second, continuing = component.jobs
    # Each job has its own start, and no submission moved the training start.
    assert state == JobLoopState(
        "fake:base",
        (
            RunningJob(first.job_id, "fake:a1", train_from="a1"),
            RunningJob(second.job_id, "fake:a2", train_from="a2"),
            RunningJob(continuing.job_id, "fake:base"),
        ),
    )
    assert [(job.start, job.train_from_artifact_id) for job in component.jobs] == [
        ("fake:a1", "a1"),
        ("fake:a2", "a2"),
        ("fake:base", None),
    ]
    assert state.continuing_job == state.jobs[2]
    # A job that continues the training start begins where the one before ended, so a second one waits.
    assert not loop.accepts_job(state, continues=True) and loop.accepts_job(state, continues=False)
    with pytest.raises(ValueError, match="one such job at a time"):
        loop.submit(state, batch("next"), PARAMETERS)
    assert len(component.jobs) == 3
    # A job names its start and the artifact of that start together.
    for named in ({"start": "fake:a3"}, {"train_from": "a3"}):
        with pytest.raises(ValueError, match="together, or neither"):
            loop.submit(JobLoopState("fake:base"), batch(), PARAMETERS, **named)


@pytest.mark.unit
def test_a_candidate_keeps_its_isolation_across_restarts_and_every_checkpoint(component, tmp_path):
    loop = loop_with(component)
    request = TrainingRequest("trial", "", "", id="trial", train_from="a1", isolated=True)
    data = JobData("trial", batch().samples, request=request)
    state = JobLoopState("fake:base")
    with pytest.raises(ValueError, match="isolated"):
        loop.submit(state, data, PARAMETERS)
    with pytest.raises(ValueError, match="isolated"):
        loop.submit(state, data, PARAMETERS, start="fake:a2", train_from="a2")
    assert not component.jobs

    submitted = loop.submit(state, data, PARAMETERS, start="fake:a1", train_from="a1")
    state = JobLoopState.from_dict(submitted.result.state)
    for step in (1, 2):
        [running] = state.jobs
        assert running.isolated
        saved = SavedCheckpoint(step, str(tmp_path / str(step)), None, content=f"trial:{step}")
        checkpoint = loop.publish(state, running, saved).result
        assert checkpoint.train_from == "a1" and checkpoint.isolated
        state = JobLoopState.from_dict(checkpoint.state)
    ended = loop.end(state, state.jobs[0], JobStatus(state.jobs[0].job_id, "finished"))
    state = JobLoopState.from_dict(ended.result.state)
    loop.submit(state, batch("next"), PARAMETERS)
    assert [job.start for job in component.jobs] == ["fake:a1", "fake:base"]


@pytest.mark.unit
def test_a_checkpoint_moves_the_training_start_only_for_the_job_that_continues_it(tmp_path):
    component = FakeComponent(runs_concurrent_jobs=True)
    loop = loop_with(component)
    named, continuing = RunningJob("named", "fake:a1", train_from="a1"), RunningJob("continuing", "fake:base")
    state = JobLoopState("fake:base", (named, continuing))
    saved = SavedCheckpoint(1, str(tmp_path / "1"), None, content="named:1")

    published = loop.publish(state, named, saved).result
    # The commit names the start of the job, so its artifact does not become the training start.
    assert published.train_from == "a1"
    assert JobLoopState.from_dict(published.state) == JobLoopState(
        "fake:base", (RunningJob("named", "fake:a1", 1, "a1"), continuing)
    )
    published = loop.publish(state, continuing, saved).result
    assert published.train_from is None
    assert JobLoopState.from_dict(published.state) == JobLoopState(
        saved.path, (named, RunningJob("continuing", "fake:base", 1))
    )


@pytest.mark.unit
def test_poll_reports_the_first_job_with_news_and_an_end_removes_only_that_job(component, tmp_path):
    loop = loop_with(component)
    jobs = tuple(RunningJob(f"job-{number}", "fake:other", train_from=f"a{number}") for number in (1, 2, 3))
    state = JobLoopState("fake:base", jobs)
    for job in jobs:
        component.statuses[job.job_id] = JobStatus(job.job_id, "running")
    assert loop.poll(state) is None
    saved = SavedCheckpoint(1, str(tmp_path / "1"), None, content="job-3:1")
    component.statuses["job-2"] = JobStatus("job-2", "finished")
    component.statuses["job-3"] = JobStatus("job-3", "running", (saved,))
    ended = loop.poll(state).result
    assert ended.training_job_id == "job-2" and ended.metrics["training_job"]["event"] == "finished"
    state = JobLoopState.from_dict(ended.state)
    assert (state.jobs, state.finished_jobs, state.last_job.job_id) == ((jobs[0], jobs[2]), 1, "job-2")
    # The next poll reaches the news of the job after it.
    published = loop.poll(state).result
    assert published.training_job_id == "job-3" and published.metrics["training_job"]["event"] == "checkpoint"


@pytest.mark.unit
def test_a_new_start_cancels_only_the_job_that_continues_the_start_and_cancel_cancels_every_job(component):
    loop = loop_with(component)
    named, continuing = RunningJob("named", "fake:a1", train_from="a1"), RunningJob("continuing", "fake:base")
    state = JobLoopState("fake:base", (named, continuing), 1, FINISHED)
    moved = loop.started_from(state, "fake:new")
    cancelled = replace(continuing, cancelled=True)
    assert moved == JobLoopState("fake:new", (named, cancelled), 1, FINISHED)
    assert moved.continuing_job is None and JobLoopState.from_dict(moved.to_dict()) == moved
    assert component.cancelled == ["continuing"]
    loop.cancel(state)
    assert component.cancelled == ["continuing", "named", "continuing"]


@pytest.mark.unit
def test_a_job_that_continues_the_start_waits_for_the_end_of_a_cancelled_one():
    loop = loop_with(FakeComponent(runs_concurrent_jobs=True))
    state = loop.started_from(JobLoopState("fake:base", (RunningJob("old", "fake:base"),)), "fake:new")
    # The cancelled job still runs: a job with its own start goes, one that continues the start waits.
    assert loop.accepts_job(state, continues=False) and not loop.accepts_job(state, continues=True)
    assert loop.accepts_job(JobLoopState("fake:new"), continues=True)


@pytest.mark.unit
def test_a_cancelled_job_publishes_no_checkpoint_and_its_end_is_committed_as_failed(component, tmp_path):
    loop = loop_with(component)
    state = loop.started_from(JobLoopState("fake:base", (RunningJob("old", "fake:base"),)), "fake:new")
    saved = SavedCheckpoint(1, str(tmp_path / "1"), None, content="old:1")
    component.statuses["old"] = JobStatus("old", "running", (saved,))
    assert loop.poll(state) is None
    component.statuses["old"] = JobStatus("old", "finished", (saved,))
    ended = loop.poll(state).result
    event = ended.metrics["training_job"]
    assert ended.training_job_id == "old" and event["event"] == "failed" and "start changed" in event["error"]
    assert JobLoopState.from_dict(ended.state).jobs == ()


@pytest.mark.unit
def test_each_saved_checkpoint_is_published_and_the_next_job_continues_from_it(component, tmp_path):
    loop = loop_with(component)
    state = JobLoopState.from_dict(loop.submit(JobLoopState("fake:base"), batch(), PARAMETERS).result.state)
    job_id = state.jobs[0].job_id
    assert loop.poll(state) is None
    first = SavedCheckpoint(1, str(tmp_path / "1"), None, {"loss": 0.5}, content="stored:1")
    component.statuses[job_id] = JobStatus(job_id, "running", (first,))
    publication = loop.poll(state)
    published = publication.result
    # The commit names the stored content: control holds no file of the checkpoint.
    assert published.artifact is not None
    assert (published.artifact.content, published.artifact.local_path) == ("stored:1", None)
    # The commit carries the training metrics and the checkpoint's place in its job, and no selection.
    assert published.metrics == {
        "loss": 0.5,
        "training_job": {"job_id": job_id, "backend": "fake", "event": "checkpoint", "step": 1},
    }
    state = JobLoopState.from_dict(published.state)
    assert state.start == first.path and state.jobs == (RunningJob(job_id, "fake:base", 1),)
    # Nothing new: the job runs on.
    assert loop.poll(state) is None
    component.statuses[job_id] = JobStatus(job_id, "finished", (first,), metrics={"optimizer_steps": 2})
    end = loop.poll(state)
    ended = end.result
    state = JobLoopState.from_dict(ended.state)
    assert state.jobs == () and state.finished_jobs == 1 and state.start == first.path
    assert state.last_job == JobOutcome(job_id, "fake", "finished", {"optimizer_steps": 2})
    assert ended.metrics["training_job"]["event"] == "finished" and ended.metrics["optimizer_steps"] == 2
    loop.submit(state, batch("next"), PARAMETERS)
    assert component.jobs[-1].start == first.path


@pytest.mark.unit
def test_a_failed_or_unknown_job_ends_and_keeps_the_start(component):
    loop = loop_with(component)
    state = JobLoopState("/start", (RunningJob("lost", "/start"),))
    ended = JobLoopState.from_dict(loop.poll(state).result.state)
    assert ended.jobs == () and ended.start == "/start"
    assert ended.last_job.event == "failed" and "no such job" in ended.last_job.error


@pytest.mark.unit
def test_the_committed_state_round_trips_and_checks_its_values():
    state = JobLoopState("/s", (RunningJob("j", "/other", 2, "a1"), RunningJob("k", "/s")), 3, FINISHED)
    assert state.to_dict()["jobs"] == [
        {"job_id": "j", "start": "/other", "checkpoints_handled": 2, "train_from": "a1"},
        {"job_id": "k", "start": "/s", "checkpoints_handled": 0, "train_from": None},
    ]
    assert JobLoopState.from_dict(state.to_dict()) == state
    # A state that cannot be read is refused, not taken for an untrained scenario.
    for unreadable in ({}, {"start": "/s"}, {**state.to_dict(), "evaluations": []}, {**state.to_dict(), "job": None}):
        with pytest.raises(ValueError, match="keys"):
            JobLoopState.from_dict(unreadable)
    with pytest.raises(ValueError, match="jobs each have the keys"):
        JobLoopState.from_dict({**state.to_dict(), "jobs": [{"job_id": "j"}]})
    assert JobLoopState.from_dict(JobLoopState(None).to_dict()) == JobLoopState(None)
    with pytest.raises(ValueError, match="continuing job"):
        JobLoopState(None, (RunningJob("j", "/s"),))
    for start in ("", 0):
        with pytest.raises(ValueError, match="start"):
            JobLoopState(start=start)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="RunningJob"):
        JobLoopState("/s", jobs=[RunningJob("j", "/s")])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="distinct job IDs"):
        JobLoopState("/s", (RunningJob("j", "/s"), RunningJob("j", "/other", train_from="a1")))
    with pytest.raises(ValueError, match="at most one job"):
        JobLoopState("/s", (RunningJob("j", "/s"), RunningJob("k", "/s")))
    with pytest.raises(ValueError, match="checkpoints_handled"):
        RunningJob("j", "/s", -1)
    with pytest.raises(ValueError, match="job_id"):
        RunningJob("", "/s")
    with pytest.raises(ValueError, match="start"):
        RunningJob("j", "")
    with pytest.raises(ValueError, match="train_from"):
        RunningJob("j", "/s", train_from="")


@pytest.mark.unit
def test_a_state_from_before_concurrent_jobs_reads_as_one_job_that_continues_the_start():
    older = {"start": "/s", "job": {"job_id": "j", "checkpoints_handled": 2}, "finished_jobs": 1}
    older["last_job"] = FINISHED.to_dict()
    assert JobLoopState.from_dict(older) == JobLoopState("/s", (RunningJob("j", "/s", 2),), 1, FINISHED)
    assert JobLoopState.from_dict({**older, "job": None}) == JobLoopState("/s", (), 1, FINISHED)
    with pytest.raises(ValueError, match="job_id and checkpoints_handled"):
        JobLoopState.from_dict({**older, "job": {"job_id": "j"}})


@pytest.mark.unit
def test_a_checkpoint_publication_refuses_a_training_metric_that_it_would_overwrite(component, tmp_path):
    loop = loop_with(component)
    state = JobLoopState.from_dict(loop.submit(JobLoopState("fake:base"), batch(), PARAMETERS).result.state)
    reserved = SavedCheckpoint(1, str(tmp_path / "1"), None, {"training_job": 1}, content="stored:1")
    with pytest.raises(ValueError, match="training metrics name 'training_job'"):
        loop.publish(state, state.jobs[0], reserved)


def job_trainer(state: JobLoopState, component: TrainingComponent) -> Trainer:
    """A trainer in the committed ``state``, whose queued request names one trajectory."""
    trainer = request_trainer("math", component, open_sample_store(None, "math")[1], state=state.to_dict())
    queue_trainer_request(trainer, "t1")
    return trainer


@pytest.mark.unit
def test_start_from_an_imported_artifact_cancels_the_continuing_job_and_keeps_a_job_with_its_own_start(component):
    named = RunningJob("job-2", "fake:a1", train_from="a1")
    trainer = job_trainer(JobLoopState("/start", (RunningJob("job-1", "/start"), named), 1, FINISHED), component)
    trainer.data.start_from(trainer.data.import_start(Artifact.local(Path("/snapshots/old"))))
    assert component.imported == [Path("/snapshots/old")]
    assert component.cancelled == ["job-1"]
    # The job with its own start runs on, and the jobs that ended stay counted. The cancelled job stays until its
    # end is committed.
    cancelled = RunningJob("job-1", "/start", cancelled=True)
    assert JobLoopState.from_dict(trainer.state) == JobLoopState("fake:old", (cancelled, named), 1, FINISHED)
    assert trainer.job_running


@pytest.mark.unit
def test_an_import_is_refused_without_a_change_when_the_trainer_cannot_start(component, monkeypatch):
    running = JobLoopState("/start", (RunningJob("job-1", "/start"),))
    trainer = job_trainer(running, component)

    def refuse(artifact_dir):
        raise ValueError("these weights cannot train")

    monkeypatch.setattr(component, "import_start", refuse)
    with pytest.raises(TrainingStartRefusedError, match="these weights cannot train"):
        trainer.data.start_from(trainer.data.import_start(Artifact.local(Path("/snapshots/old"))))
    assert component.cancelled == []
    assert JobLoopState.from_dict(trainer.state) == running
    # A trainer that trains nothing has no start to set.
    observer = Trainer.build(
        "math",
        memory_records("math"),
        pipeline_factory=lambda context, stores: TrainingPipeline(context, stores=stores),
    )
    with pytest.raises(TrainingStartRefusedError, match="trains nothing"):
        observer.data.import_start(Artifact.local(Path("/snapshots/old")))


@pytest.mark.unit
def test_start_from_is_refused_while_a_commit_is_pending(component):
    running = JobLoopState("fake:base", (RunningJob("job-2", "fake:base"),))
    pending = job_trainer(running, component)
    component.statuses["job-2"] = JobStatus("job-2", "finished")
    assert not pending.has_pending_commit
    assert advance_job(pending.jobs) is not None
    assert pending.has_pending_commit
    with pytest.raises(CommitPendingError, match="waits for its commit"):
        pending.data.start_from("fake:old")
    assert component.cancelled == [] and JobLoopState.from_dict(pending.state) == running


@pytest.mark.unit
def test_a_poll_result_is_dropped_when_a_new_start_was_set_while_the_poll_ran(tmp_path):
    saved = SavedCheckpoint(0, str(tmp_path / "0"), None, content="stored:0")

    class StartDuringStatus(FakeComponent):
        trainer: Trainer

        def status(self, job_id: str) -> JobStatus:
            # A new training start lands while the trainer waits on the component.
            self.trainer.data.start_from("fake:old")
            return JobStatus(job_id, "running", (saved,))

    component = StartDuringStatus()
    trainer = job_trainer(JobLoopState("/start", (RunningJob("job-1", "/start"),)), component)
    component.trainer = trainer
    assert advance_job(trainer.jobs) is None
    assert not trainer.has_pending_commit and component.cancelled == ["job-1"]
    assert JobLoopState.from_dict(trainer.state) == JobLoopState(
        "fake:old", (RunningJob("job-1", "/start", cancelled=True),)
    )


@pytest.mark.unit
def test_a_restarted_trainer_polls_its_running_job_before_it_reserves_a_batch(component, tmp_path):
    trainer = job_trainer(JobLoopState("fake:base", (RunningJob("job-1", "fake:base"),)), component)
    component.statuses["job-1"] = JobStatus("job-1", "running")
    assert trainer.job_running
    assert advance_job(trainer.jobs) is None
    assert trainer.pending_job_data is None and component.jobs == []
    saved = SavedCheckpoint(0, str(tmp_path / "0"), None, content="stored:0")
    component.statuses["job-1"] = JobStatus("job-1", "running", (saved,))
    published = advance_job(trainer.jobs)
    assert published is not None and published.metrics["training_job"]["event"] == "checkpoint"
    assert trainer.pending_job_data is None
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(published))
    assert JobLoopState.from_dict(trainer.state) == JobLoopState(saved.path, (RunningJob("job-1", "fake:base", 1),))


@pytest.mark.unit
def test_a_running_job_the_component_does_not_know_ends_failed_and_keeps_the_start(component):
    trainer = job_trainer(JobLoopState("/start", (RunningJob("lost", "/start"),)), component)
    ended = advance_job(trainer.jobs)
    assert ended is not None and ended.metrics["training_job"]["event"] == "failed"
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))
    state = JobLoopState.from_dict(trainer.state)
    assert (state.jobs, state.start, state.finished_jobs) == ((), "/start", 1)
    # With the job ended, the queued request becomes the next job, from the kept start.
    assert advance_job(trainer.jobs) is not None
    [job] = component.jobs
    assert job.start == "/start"


def train_record(record_id: str, parameters: dict, sample_id: str) -> TrainingRequest:
    payload = {
        "text": "train",
        "session": "s-1",
        "artifact_id": "r-1",
        "parameters": parameters,
        "samples": [sample_id],
    }
    return TrainingRequest.from_json(payload, request_id=record_id)


@pytest.mark.unit
def test_an_sft_job_and_then_an_rl_job_each_take_the_parameters_of_their_request(component, tmp_path):
    session, samples = open_sample_store(tmp_path / "records", "math")
    trajectory = policy_trajectory("t1", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")
    task = write_harbor_task(task_for("task-a", "record-1", 9000), tmp_path)
    samples.data.create(
        samples.owner,
        [
            NewItem("t1", trajectory.trajectory, {"kind": "trajectory", "scenarios": {"math": "train"}}),
            NewItem("task-a", task, {"kind": "task", "scenarios": {"math": "train"}}),
        ],
    )
    trainer = Trainer.build(
        "math",
        session.records,
        pipeline_factory=lambda context, stores: TrainingPipeline(
            context, stores=stores, jobs=SFTJobData(context, None, None)
        ),
        # The job's tasks are in the task file store of the samples' data store, so the job loop reads them there.
        job_loop=JobLoop(component, scenario="math", data_store=samples.data),
        training_mode="manual",
        samples=samples.for_trainer(""),
        # The recipe gives trajectory jobs SFT; task jobs take their parameters from their training request.
        job_parameters={"trajectory": {"objective": "sft", "learning_rate": 1e-5}},
        root=STUB_ROOT,
    )
    pipeline = trainer.pipeline

    def train(record: TrainingRequest) -> dict:
        pipeline.queue_requests([record])
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        job = component.jobs[-1]
        component.statuses[job.job_id] = JobStatus(job.job_id, "finished")
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        return dict(job.parameters)

    assert train(train_record("sft", {"learning_rate": 2e-5}, "t1")) == {"objective": "sft", "learning_rate": 2e-5}
    rl = {"objective": "provided:Objective", "rollout": {"rollouts_per_task": 4}}
    assert train(train_record("rl", rl, "task-a")) == rl
    assert [type(sample).__name__ for job in component.jobs for sample in job.data.read().samples] == [
        "TrajectorySample",
        "TaskSample",
    ]


@pytest.mark.unit
def test_the_job_loop_refuses_a_value_that_is_no_training_component() -> None:
    with pytest.raises(TypeError, match="component must be a TrainingComponent"):
        JobLoop("sft", scenario="s")  # type: ignore[arg-type]


@pytest.mark.unit
def test_a_job_loop_closes_only_the_data_store_that_it_made(component):
    made = loop_with(component)
    made.close()
    with pytest.raises(ReefError, match="closed"):
        made.data_store.read("acme", "item")
    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as given:
        JobLoop(component, scenario="math", data_store=given).close()
        assert given.read("acme", "item") is None


# Automatic training: these tests end with the ``auto`` training mode.


def scored_records() -> ItemRecordStore:
    """A record store with one inference and its report: one ready batch for the threshold pipeline."""
    records = memory_records("math")
    records.append(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.INFERENCE,
            payload={"tokens": [1, 2], "loss_mask": [0, 1], "rollout_log_probs": [-0.2]},
            agent_record_id="i1",
        )
    )
    records.append(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"score": 1.0, "references": ["i1"]},
            agent_record_id="r1",
            references=("i1",),
        )
    )
    return records


class EndedJobs(ThresholdSamples):
    """Threshold samples whose stage keeps each job outcome the pipeline gives it, in order (``outcomes``)."""

    def __init__(self, context: PipelineContext) -> None:
        super().__init__(context)
        self.outcomes: list[JobOutcome] = []

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return EndedJobsStage(self, context)


class EndedJobsStage(ReportStage):
    samples: EndedJobs

    def job_ended(self, outcome: JobOutcome) -> None:
        self.samples.outcomes.append(outcome)


@pytest.mark.unit
def test_the_pipeline_learns_a_jobs_outcome_exactly_when_the_commit_of_its_end_settles(component, tmp_path):
    stages: list[EndedJobs] = []

    def pipeline(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        stages.append(EndedJobs(context))
        return TrainingPipeline(
            context,
            stores=stores,
            samples=stages[-1],
            jobs=ThresholdJobData(context, None, 1),
        )

    trainer = Trainer.build(
        "math", scored_records(), pipeline_factory=pipeline, job_loop=loop_with(component), root=STUB_ROOT
    )
    [ended] = stages
    make_samples(trainer)
    submitted = advance_job(trainer.jobs)
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(submitted))
    [job] = component.jobs
    saved = SavedCheckpoint(0, str(tmp_path / "0"), None, content="stored:0")
    component.statuses[job.job_id] = JobStatus(job.job_id, "running", (saved,))
    published = advance_job(trainer.jobs)
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(published))
    assert ended.outcomes == [], "neither the submission nor a checkpoint publication ends the job"

    metrics = {"rollout_rewards": {"task-a": [1.0, 0.0]}}
    component.statuses[job.job_id] = JobStatus(job.job_id, "finished", (saved,), metrics)
    finished = advance_job(trainer.jobs)
    prepared = trainer.jobs.prepare_commit(finished)
    assert ended.outcomes == [], "the end is not durable before its commit settles"
    trainer.jobs.settle_commit(prepared)
    assert ended.outcomes == [], "the samples service reads the end, not the commit"
    make_samples(trainer)
    assert ended.outcomes == [JobOutcome(job.job_id, "fake", "finished", metrics)]
    trainer.jobs.settle_commit(prepared)
    make_samples(trainer)
    assert len(ended.outcomes) == 1, "a settled commit is not applied again"

    # A restart can fall between the end's commit and the stage taking it: the next trainer gives it again.
    restarted = Trainer.build(
        "math",
        scored_records(),
        pipeline_factory=pipeline,
        job_loop=loop_with(component),
        algorithm_state=trainer.algorithm_state_dict(),
    )
    assert stages[-1].outcomes == [], "a control process that makes no samples never feeds the stage"
    make_samples(restarted)
    assert stages[-1].outcomes == ended.outcomes


class TrajectoryAndTaskJobData(Jobs):
    """Takes uploaded trajectories and imported train tasks, as the SFT stage does."""

    accepts_trajectories = True
    accepts_imported_tasks = True

    def make_job_data(self, samples, data_id):
        return JobData(data_id, samples)


def test_a_task_in_a_train_benchmark_and_an_eval_benchmark_trains_once(component, tmp_path):
    session, samples = open_sample_store(tmp_path / "records", "math")
    task = write_harbor_task(task_for("task-a", "record-1", 9000), tmp_path)
    data, owner = samples.data, samples.owner
    data.create(owner, [NewItem("task-a", task, {"kind": "task", "benchmarks": ["suite", "more", "held"]})])
    # The scenario uses the task three times: twice to train, and then once to evaluate.
    for benchmark, split in (("suite", "train"), ("more", "train"), ("held", "eval")):
        data.holds.hold(owner, "math", "benchmark", benchmark, split)
    trainer = Trainer.build(
        "math",
        session.records,
        pipeline_factory=lambda context, stores: TrainingPipeline(
            context, stores=stores, jobs=TrajectoryAndTaskJobData(context, None, 1)
        ),
        job_loop=JobLoop(component, scenario="math", data_store=data),
        samples=samples.for_trainer(""),
        job_parameters={"task": {"objective": "provided:Objective"}},
        root=STUB_ROOT,
    )
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
    (job,) = component.jobs
    # The later eval use does not take the task from the trainer, and the job holds the task once.
    assert [sample.metadata["task"]["name"] for sample in job.data.read().samples] == ["task-a"]
    component.statuses[job.job_id] = JobStatus(job.job_id, "finished")
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
    # A new train use of the trained task starts no second job.
    data.update(owner, ["task-a"], {"benchmarks": ["suite", "more", "held", "again"]})
    data.holds.hold(owner, "math", "benchmark", "again", "train")
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
    assert len(component.jobs) == 1
