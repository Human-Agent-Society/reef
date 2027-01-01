"""The job loop: plan, submission, checkpoint publications and job ends, against a fake training component."""

from __future__ import annotations

import json
import math
import tracemalloc
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.component_trainers import advance_job
from tests.support.harbor_tasks import task_for
from tests.support.job_data import submit_data
from tests.support.records import memory_records
from tests.support.request_training import queue_trainer_request, request_trainer
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.samples import open_sample_store
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

from reef.artifact.artifact import Artifact
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.trainers.request_job_data import RequestInputs
from reef.control.trainers.trainer import Trainer
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.protocol.base import ReefError
from reef.protocol.training.job_data import JobData, JobOutcome
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import job_data_key
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.samples import consumed_sample_id
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import ScenarioRoot, TrainingComponent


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
    """The data of the request ``name``."""
    rows = (policy_trajectory(f"s-{name}", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1"),)
    return JobData(name, rows, request=TrainingRequest("fit", "", "", id=name))


FINISHED = JobOutcome("j0", "fake", "finished")


@pytest.fixture
def component():
    return FakeComponent()


#: The parameters that the tests submit with each job.
PARAMETERS = {"objective": "sft"}


def loop_with(component, *, scenario="math"):
    return JobLoop(component, scenario=scenario)


@pytest.mark.property
def test_last_job_is_set_exactly_when_a_job_has_ended():
    for finished_jobs in range(5):
        last = FINISHED if finished_jobs else None
        state = JobLoopState("/s", (), finished_jobs, last)
        assert JobLoopState.from_dict(state.to_dict()).last_job == last
    for finished_jobs, last_job in ((1, None), (0, FINISHED)):
        with pytest.raises(ValueError, match="exactly when no job has ended"):
            JobLoopState("fake:base", finished_jobs=finished_jobs, last_job=last_job)
    with pytest.raises(TypeError, match="JobOutcome"):
        JobLoopState("/s", finished_jobs=1, last_job=FINISHED.to_dict())  # type: ignore[arg-type]


@pytest.mark.property
def test_a_job_outcome_has_an_error_exactly_when_the_job_failed():
    for event in ("finished", "failed"):
        for error in (None, "boom", "stopped"):
            if (event == "failed") != (error is not None):
                with pytest.raises(ValueError, match="exactly when the job failed"):
                    JobOutcome("j", "fake", event, error=error)
            else:
                result = JobOutcome("j", "fake", event, error=error)
                assert JobOutcome.from_dict(result.to_dict()) == result
    assert FINISHED.to_dict() == {"job_id": "j0", "backend": "fake", "event": "finished", "metrics": {}}
    with pytest.raises(ValueError, match="finished or failed"):
        JobOutcome("j", "fake", "running")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        JobOutcome("j", "fake", "finished", {"loss": math.nan})
    with pytest.raises(ValueError, match="keys"):
        JobOutcome.from_dict({**FINISHED.to_dict(), "extra": 1})


@pytest.mark.unit
def test_a_ready_batch_is_one_submitted_job_whose_commit_consumes_it(component):
    loop = loop_with(component)
    data = replace(batch(), request=TrainingRequest("fit", "", "", id="b", samples=("s-b",)))
    submitted = submit_data(loop, JobLoopState("fake:base"), data, PARAMETERS)
    assert submitted.consumed_ids == {"b", consumed_sample_id("s-b")}
    result = submitted.result
    [job] = component.jobs
    # The trainer retains the request. The component receives only the rows and the request ID.
    assert job.request_id == "b" and job.data.read() == replace(data, request=None)
    assert (job.backend, job.start, job.parameters) == ("fake", "fake:base", {"objective": "sft"})
    assert result.artifact is None and result.training_job_id == job.job_id
    assert result.metrics["training_job"] == {"job_id": job.job_id, "backend": "fake", "event": "submitted"}
    assert JobLoopState.from_dict(result.state).jobs == (RunningJob(job.job_id, "fake:base"),)
    # Another scenario's request is another job.
    other_scenario = submit_data(loop_with(component, scenario="code"), JobLoopState("fake:base"), data, PARAMETERS)
    assert other_scenario.result.training_job_id != job.job_id
    assert len(component.jobs) == 2


@pytest.mark.unit
@settings(max_examples=12, deadline=None)
@given(
    request_id=st.text("a/:-_é01", min_size=1, max_size=12),
    start=st.integers(1, 2**32),
    rate=st.floats(1e-7, 1.0),
)
@example(request_id="r1", start=1, rate=0.5)
def test_a_request_names_one_job_whatever_changes_between_two_submissions(request_id, start, rate):
    component = FakeComponent()
    request = TrainingRequest("fit", "", "", id=request_id)
    before = replace(batch("one"), request=request)
    after = replace(batch("two"), request=request)
    later = JobLoopState(f"fake:{start}", finished_jobs=1, last_job=FINISHED)
    with closing(loop_with(component)) as loop:
        first = submit_data(loop, JobLoopState("fake:base"), before, PARAMETERS)
        retried = submit_data(loop, later, after, {"learning_rate": rate})
        assert first.result.training_job_id == retried.result.training_job_id == loop.job_id(request)
        other_request = loop.job_id(replace(request, id=request_id + ":2"))
        beside = JobLoop(component, scenario=loop.scenario, scenario_component="harness", data_store=loop.data_store)
        assert len({loop.job_id(request), other_request, beside.job_id(request)}) == 3


@pytest.mark.unit
def test_the_key_of_job_data_holds_no_row():
    """A request can name tens of thousands of trajectories, whose content is gigabytes, and the control process
    computes the key of the rows. So no string of all the rows is ever built."""
    rows = tuple(
        policy_trajectory(f"s-{index}", tuple(range(4000)), (1,) * 3999, (-0.1,) * 3999, 1.0, artifact_id="v1")
        for index in range(16)
    )
    data = JobData("math:request:r1", rows)
    row_bytes = len(json.dumps(JobData("one", rows[:1]).to_dict()["samples"][0], separators=(",", ":")))

    tracemalloc.start()
    try:
        job_data_key(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # The peak is one row, as a str and as its UTF-8. A string of all the rows takes 16 rows or more. The limit is
    # between the two, because the trace also counts what other threads allocate.
    assert peak < 10 * row_bytes
    # The key stands for the rows: equal rows keep one key, and dropping one gives another.
    one, same, other = (
        job_data_key(named) for named in (JobData("r1", rows[:2]), JobData("r2", rows[:2]), JobData("r1", rows[:1]))
    )
    assert one == same != other


@pytest.mark.unit
@settings(max_examples=10, deadline=None)
@given(failed=st.lists(st.booleans(), min_size=2, max_size=5))
@example(failed=[False, True, False])
def test_every_job_names_its_scenario_component_and_the_job_that_the_trainer_committed_last(failed):
    component = FakeComponent()
    state = JobLoopState("fake:base")
    with closing(JobLoop(component, scenario="math", scenario_component="weights")) as loop:
        for index, fails in enumerate(failed):
            submitted = submit_data(loop, state, batch(str(index)), PARAMETERS)
            running = JobLoopState.from_dict(submitted.result.state)
            job_id = submitted.result.training_job_id
            status = JobStatus(job_id, "failed", error="stopped") if fails else JobStatus(job_id, "finished")
            component.statuses[job_id] = status
            ended = loop.poll(running)
            assert not ended.consumed_ids
            state = JobLoopState.from_dict(ended.result.state)
            assert state.finished_jobs == index + 1 and state.last_job.event == status.state
    assert len(component.jobs) == len(failed)
    assert {job.component for job in component.jobs} == {"weights"}
    assert [job.previous_job_id for job in component.jobs] == [None, *(job.job_id for job in component.jobs[:-1])]


@pytest.mark.unit
def test_a_component_without_concurrent_jobs_runs_one_job_at_a_time(component):
    loop = loop_with(component)
    running = JobLoopState("fake:base", (RunningJob("job-1", "fake:other", train_from="a1"),))
    for named in ({}, {"start": "fake:other", "train_from": "a2"}):
        with pytest.raises(ValueError, match="one such job at a time"):
            submit_data(loop, running, batch(), PARAMETERS, **named)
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
        state = JobLoopState.from_dict(submit_data(loop, state, data, PARAMETERS, **named).result.state)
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
        submit_data(loop, state, batch("next"), PARAMETERS)
    assert len(component.jobs) == 3
    # A job names its start and the artifact of that start together.
    for named in ({"start": "fake:a3"}, {"train_from": "a3"}):
        with pytest.raises(ValueError, match="together, or neither"):
            submit_data(loop, JobLoopState("fake:base"), batch(), PARAMETERS, **named)


@pytest.mark.unit
def test_a_candidate_keeps_its_isolation_across_restarts_and_every_checkpoint(component, tmp_path):
    loop = loop_with(component)
    request = TrainingRequest("trial", "", "", id="trial", train_from="a1", isolated=True)
    data = JobData("trial", batch().samples, request=request)
    state = JobLoopState("fake:base")
    with pytest.raises(ValueError, match="isolated"):
        submit_data(loop, state, data, PARAMETERS)
    with pytest.raises(ValueError, match="isolated"):
        submit_data(loop, state, data, PARAMETERS, start="fake:a2", train_from="a2")
    assert not component.jobs

    submitted = submit_data(loop, state, data, PARAMETERS, start="fake:a1", train_from="a1")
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
    submit_data(loop, state, batch("next"), PARAMETERS)
    assert [job.start for job in component.jobs] == ["fake:a1", "fake:base"]


@pytest.mark.unit
@settings(max_examples=20, deadline=None)
@given(order=st.lists(st.sampled_from(["named", "continuing"]), min_size=1, max_size=12))
@example(order=["named", "continuing", "named", "continuing"])
def test_a_checkpoint_moves_the_training_start_only_for_the_job_that_continues_it(order):
    component = FakeComponent(runs_concurrent_jobs=True)
    named, continuing = RunningJob("named", "fake:a1", train_from="a1"), RunningJob("continuing", "fake:base")
    state = JobLoopState("fake:base", (named, continuing))
    saved = {"named": [], "continuing": []}
    with closing(loop_with(component)) as loop:
        component.statuses = {key: JobStatus(key, "running") for key in saved}
        for step, key in enumerate(order, 1):
            checkpoint = SavedCheckpoint(step, f"/{key}/{step}", None, content=f"{key}:{step}")
            saved[key].append(checkpoint)
            component.statuses[key] = JobStatus(key, "running", tuple(saved[key]))
            published = loop.poll(state).result
            assert published.training_job_id == key and published.artifact.content == checkpoint.content
            assert published.train_from == ("a1" if key == "named" else None)
            state = JobLoopState.from_dict(published.state)
            assert state == JobLoopState(
                saved["continuing"][-1].path if saved["continuing"] else "fake:base",
                (
                    replace(
                        named,
                        checkpoints_handled=len(saved["named"]),
                        checkpoint_steps=tuple(c.step for c in saved["named"]),
                    ),
                    replace(
                        continuing,
                        checkpoints_handled=len(saved["continuing"]),
                        checkpoint_steps=tuple(c.step for c in saved["continuing"]),
                    ),
                ),
            )
            assert loop.poll(state) is None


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
    # The state changes first; the stop at the component is a call of its own. A job that a new start marked
    # cancelled is stopped again, so a stop that failed is retried; the job with its own start runs on.
    assert component.cancelled == []
    loop.stop_continuing(state)
    loop.stop_continuing(moved)
    assert component.cancelled == ["continuing", "continuing"]
    loop.cancel(state)
    assert component.cancelled == ["continuing", "continuing", "named", "continuing"]


@pytest.mark.unit
def test_a_job_that_continues_the_start_waits_for_the_end_of_a_cancelled_one():
    component = FakeComponent(runs_concurrent_jobs=True)
    loop = loop_with(component)
    state = loop.started_from(JobLoopState("fake:base", (RunningJob("old", "fake:base"),)), "fake:new")
    assert loop.accepts_job(state, continues=False) and not loop.accepts_job(state, continues=True)
    with pytest.raises(ValueError, match="one such job at a time"):
        submit_data(loop, state, batch("next"), PARAMETERS)
    named = submit_data(loop, state, batch("named"), PARAMETERS, start="fake:a1", train_from="a1")
    component.statuses["old"] = JobStatus("old", "finished")
    ended = loop.poll(JobLoopState.from_dict(named.result.state))
    state = JobLoopState.from_dict(ended.result.state)
    assert loop.accepts_job(state, continues=True)
    submit_data(loop, state, batch("next"), PARAMETERS)
    assert [job.start for job in component.jobs] == ["fake:a1", "fake:new"]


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
    state = JobLoopState.from_dict(submit_data(loop, JobLoopState("fake:base"), batch(), PARAMETERS).result.state)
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
    assert state.start == first.path and state.jobs == (RunningJob(job_id, "fake:base", 1, checkpoint_steps=(1,)),)
    # Nothing new: the job runs on.
    assert loop.poll(state) is None
    component.statuses[job_id] = JobStatus(job_id, "finished", (first,), metrics={"optimizer_steps": 2})
    end = loop.poll(state)
    ended = end.result
    state = JobLoopState.from_dict(ended.state)
    assert state.jobs == () and state.finished_jobs == 1 and state.start == first.path
    assert state.last_job == JobOutcome(job_id, "fake", "finished", {"optimizer_steps": 2})
    assert ended.metrics["training_job"]["event"] == "finished" and ended.metrics["optimizer_steps"] == 2
    submit_data(loop, state, batch("next"), PARAMETERS)
    assert component.jobs[-1].start == first.path


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(order=st.lists(st.integers(0, 20), min_size=1, max_size=15))
@example(order=[8, 4, 8, 0, 6, 12, 4])
def test_restarting_between_discoveries_commits_each_distinct_step_once(order):
    component = FakeComponent()
    state = JobLoopState("base", (RunningJob("job", "base"),))
    saved = {}
    with closing(loop_with(component)) as loop:
        for step in order:
            repeated = step in saved
            saved[step] = SavedCheckpoint(step, f"start-{step}", None, content=f"content-{step}")
            component.statuses["job"] = JobStatus("job", "running", tuple(saved[s] for s in sorted(saved)))
            update = loop.poll(state, late_parent=lambda job_id, step: "previous")
            if repeated:
                assert update is None
            else:
                assert update.result.artifact.content == saved[step].content
                state = JobLoopState.from_dict(json.loads(json.dumps(update.result.state)))
            assert state.jobs[0].checkpoint_steps == tuple(sorted(saved))
            assert state.start == saved[max(saved)].path
            assert loop.poll(state) is None


@pytest.mark.property
def test_the_committed_state_round_trips_and_checks_its_values():
    state = JobLoopState("/s", (RunningJob("j", "/other", 2, "a1"), RunningJob("k", "/s")), 3, FINISHED)
    assert state.to_dict()["jobs"] == [
        {"job_id": "j", "start": "/other", "checkpoints_handled": 2, "train_from": "a1"},
        {"job_id": "k", "start": "/s", "checkpoints_handled": 0, "train_from": None},
    ]
    assert JobLoopState.from_dict(state.to_dict()) == state
    for count in range(1, 6):
        jobs = tuple(RunningJob(f"j{i}", f"/{i}", i, f"a{i}") for i in range(count))
        saved = JobLoopState("/s", jobs, 3, FINISHED)
        encoded = saved.to_dict()
        assert JobLoopState.from_dict(encoded) == saved
        for position in range(count):
            malformed = saved.to_dict()
            malformed["jobs"][position]["checkpoints_handled"] = -1
            with pytest.raises(ValueError, match="checkpoints_handled"):
                JobLoopState.from_dict(malformed)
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


@pytest.mark.property
@pytest.mark.parametrize("steps", [[True, 2], [-1, 2], [2, 2], [2, 1], [1], [], "12"])
def test_checkpoint_steps_are_exact_and_count_only_jobs_require_recovery(component, steps):
    legacy = JobLoopState("base", (RunningJob("job", "origin", 2),))
    with closing(loop_with(component)) as loop, pytest.raises(ValueError, match=r"recover.*job"):
        loop.poll(legacy)
    malformed = legacy.to_dict()
    malformed["jobs"][0]["checkpoint_steps"] = steps
    with pytest.raises(ValueError, match="checkpoint_steps"):
        JobLoopState.from_dict(malformed)


@pytest.mark.unit
def test_a_state_from_before_concurrent_jobs_reads_as_one_job_that_continues_the_start():
    older = {"start": "/s", "job": {"job_id": "j", "checkpoints_handled": 2}, "finished_jobs": 1}
    older["last_job"] = FINISHED.to_dict()
    for count in range(6):
        older["job"]["checkpoints_handled"] = count
        restored = JobLoopState.from_dict(older)
        assert restored == JobLoopState("/s", (RunningJob("j", "/s", count),), 1, FINISHED)
        assert JobLoopState.from_dict(restored.to_dict()) == restored
    assert JobLoopState.from_dict({**older, "job": None}) == JobLoopState("/s", (), 1, FINISHED)
    with pytest.raises(ValueError, match="job_id and checkpoints_handled"):
        JobLoopState.from_dict({**older, "job": {"job_id": "j"}})


@pytest.mark.unit
def test_a_checkpoint_publication_refuses_a_training_metric_that_it_would_overwrite(component, tmp_path):
    loop = loop_with(component)
    state = JobLoopState.from_dict(submit_data(loop, JobLoopState("fake:base"), batch(), PARAMETERS).result.state)
    reserved = SavedCheckpoint(1, str(tmp_path / "1"), None, {"training_job": 1}, content="stored:1")
    key = state.jobs[0].job_id
    component.statuses[key] = JobStatus(key, "finished", (reserved,))
    with pytest.raises(ValueError, match="training metrics name 'training_job'"):
        loop.poll(state)
    # A bad checkpoint cannot be silently skipped in favor of the job end.
    corrected = replace(reserved, metrics={"loss": 0.3})
    component.statuses[key] = JobStatus(key, "finished", (corrected,))
    published = loop.poll(state).result
    assert published.metrics["loss"] == 0.3 and published.metrics["training_job"]["event"] == "checkpoint"
    end = loop.poll(JobLoopState.from_dict(published.state))
    assert end.result.metrics["training_job"]["event"] == "finished"


def job_trainer(state: JobLoopState, component: TrainingComponent) -> Trainer:
    """A trainer in the committed ``state``, whose queued request names one trajectory."""
    trainer = request_trainer("math", component, open_sample_store(None, "math")[1], state=state.to_dict())
    queue_trainer_request(trainer, "t1")
    return trainer


@pytest.mark.unit
def test_start_from_an_imported_artifact_cancels_the_continuing_job_and_keeps_a_job_with_its_own_start(component):
    named = RunningJob("job-2", "fake:a1", train_from="a1")
    trainer = job_trainer(JobLoopState("/start", (RunningJob("job-1", "/start"), named), 1, FINISHED), component)
    trainer.start_from(trainer.import_start(Artifact.local(Path("/snapshots/old"))))
    assert component.imported == [Path("/snapshots/old")]
    assert component.cancelled == ["job-1"]
    # The job with its own start runs on, and the jobs that ended stay counted. The cancelled job stays until its
    # end is committed.
    cancelled = RunningJob("job-1", "/start", cancelled=True)
    assert JobLoopState.from_dict(trainer.state) == JobLoopState("fake:old", (cancelled, named), 1, FINISHED)
    assert trainer.job_running


@pytest.mark.unit
def test_a_start_whose_stop_fails_changes_no_trainer_and_one_with_a_record_stops_the_job_at_its_retry(component):
    running = JobLoopState("/start", (RunningJob("job-1", "/start"),))
    refusals = ["the queue did not take the cancel"]

    def cancel(job_id: str) -> None:
        if refusals:
            raise RuntimeError(refusals.pop())
        component.cancelled.append(job_id)

    component.cancel = cancel
    # A sync and a replay at a restart: the component refuses the stop, and the trainer keeps its start and its job.
    trainer = job_trainer(running, component)
    with pytest.raises(RuntimeError, match="did not take the cancel"):
        trainer.start_from("fake:old")
    assert JobLoopState.from_dict(trainer.state) == running and component.cancelled == []
    # A train_from: the trainer takes the start that its record names, and a retry stops the job.
    refusals.append("the queue did not take the cancel")
    with pytest.raises(RuntimeError, match="did not take the cancel"), trainer.starting_from("fake:old"):
        pass
    recorded = JobLoopState("fake:old", (RunningJob("job-1", "/start", cancelled=True),))
    assert JobLoopState.from_dict(trainer.state) == recorded
    assert not component.cancelled
    with trainer.starting_from("fake:old"):
        pass
    assert JobLoopState.from_dict(trainer.state) == recorded
    assert component.cancelled == ["job-1"]


@pytest.mark.unit
def test_an_import_is_refused_without_a_change_when_the_trainer_cannot_start(component, monkeypatch):
    running = JobLoopState("/start", (RunningJob("job-1", "/start"),))
    trainer = job_trainer(running, component)

    def refuse(artifact_dir):
        raise ValueError("these weights cannot train")

    monkeypatch.setattr(component, "import_start", refuse)
    with pytest.raises(TrainingStartRefusedError, match="these weights cannot train"):
        trainer.start_from(trainer.import_start(Artifact.local(Path("/snapshots/old"))))
    assert component.cancelled == []
    assert JobLoopState.from_dict(trainer.state) == running
    # A trainer that trains nothing has no start to set.
    observer = Trainer.build("math", memory_records("math"))
    with pytest.raises(TrainingStartRefusedError, match="trains nothing"):
        observer.import_start(Artifact.local(Path("/snapshots/old")))


@pytest.mark.unit
def test_start_from_is_refused_while_a_commit_is_pending(component):
    running = JobLoopState("fake:base", (RunningJob("job-2", "fake:base"),))
    pending = job_trainer(running, component)
    component.statuses["job-2"] = JobStatus("job-2", "finished")
    assert not pending.has_pending_commit
    ended = advance_job(pending.jobs)
    assert ended is not None and pending.has_pending_commit
    with pytest.raises(CommitPendingError, match="waits for its commit"):
        pending.start_from("fake:old")
    assert component.cancelled == [] and JobLoopState.from_dict(pending.state) == running
    pending.jobs.settle_commit(pending.jobs.prepare_commit(ended))
    pending.start_from("fake:old")
    assert JobLoopState.from_dict(pending.state) == JobLoopState(
        "fake:old", (), 1, JobOutcome("job-2", "fake", "finished")
    )
    assert not component.cancelled


@pytest.mark.unit
def test_a_poll_result_is_dropped_when_a_new_start_was_set_while_the_poll_ran(tmp_path):
    saved = SavedCheckpoint(0, str(tmp_path / "0"), None, content="stored:0")

    class StartDuringStatus(FakeComponent):
        trainer: Trainer

        def status(self, job_id: str) -> JobStatus:
            # A new training start lands while the trainer waits on the component.
            self.trainer.start_from("fake:old")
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
    assert trainer.job_running and trainer.needs_polling()
    assert advance_job(trainer.jobs) is None
    assert trainer.pending_request is None and component.jobs == []
    saved = SavedCheckpoint(0, str(tmp_path / "0"), None, content="stored:0")
    component.statuses["job-1"] = JobStatus("job-1", "running", (saved,))
    published = advance_job(trainer.jobs)
    assert published is not None and published.metrics["training_job"]["event"] == "checkpoint"
    assert trainer.pending_request is None
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(published))
    assert JobLoopState.from_dict(trainer.state) == JobLoopState(
        saved.path, (RunningJob("job-1", "fake:base", 1, checkpoint_steps=(0,)),)
    )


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
        # The job's tasks are in the task file store of the samples' data store, so the job loop reads them there.
        job_loop=JobLoop(component, scenario="math", data_store=samples.data),
        samples=samples.for_trainer(""),
        inputs=RequestInputs(imported_tasks=True),
        root=STUB_ROOT,
    )

    def train(record: TrainingRequest) -> dict:
        trainer.queue_requests([record])
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        job = component.jobs[-1]
        component.statuses[job.job_id] = JobStatus(job.job_id, "finished")
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        return dict(job.parameters)

    sft = {"objective": "sft", "learning_rate": 2e-5}
    assert train(train_record("sft", sft, "t1")) == sft
    rl = {"objective": "provided:Objective", "rollout": {"rollouts_per_task": 4}}
    assert train(train_record("rl", rl, "task-a")) == rl
    assert [type(sample).__name__ for job in component.jobs for sample in job.data.read().samples] == [
        "TrajectorySample",
        "TaskSample",
    ]


@pytest.mark.unit
def test_a_job_loop_closes_only_the_data_store_that_it_made(component):
    made = loop_with(component)
    made.close()
    with pytest.raises(ReefError, match="closed"):
        made.data_store.read("acme", "item")
    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as given:
        JobLoop(component, scenario="math", data_store=given).close()
        assert given.read("acme", "item") is None


@pytest.mark.unit
def test_a_task_in_two_train_benchmarks_and_an_eval_benchmark_is_one_row_of_a_job(component, tmp_path):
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
        job_loop=JobLoop(component, scenario="math", data_store=data),
        samples=samples.for_trainer(""),
        inputs=RequestInputs(imported_tasks=True),
        root=STUB_ROOT,
    )
    trainer.queue_requests([train_record("rl", {"objective": "provided:Objective"}, "task-a")])
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
    (job,) = component.jobs
    # The later eval use does not take the task from the trainer, and the job holds the task once.
    assert [sample.metadata["task"]["name"] for sample in job.data.read().samples] == ["task-a"]
