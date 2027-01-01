"""The job loop: plan, submission, checkpoint publications and job ends, against a fake training component."""

from __future__ import annotations

import json
import math
import tracemalloc
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.control.scenario.factory_recovery import recovered_checkpoint_state
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.trainers.request_job_data import RequestInputs
from reef.control.trainers.trainer import Trainer
from reef.core.errors import CommitPendingError, TrainingStartRefusedError
from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.protocol.base import ReefError
from reef.protocol.training.job_data import JobData, JobOutcome
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import job_data_key
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitHistoryError, CommitRecord
from reef.storage.scenario.samples import consumed_sample_id
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import ScenarioRoot, TrainingComponent
from tests.support.component_trainers import advance_job
from tests.support.harbor_tasks import task_for
from tests.support.job_data import submit_data
from tests.support.records import memory_records
from tests.support.request_training import queue_trainer_request, request_trainer
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.samples import open_sample_store
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory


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


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    request_id=st.text("a/:-_é01", min_size=1, max_size=12),
    start=st.integers(1, 2**32),
    rate=st.floats(1e-7, 1.0),
)
@example(request_id="r1", start=1, rate=0.5)
def test_request_identity_consumption_and_storage_lifetime_survive_replay(request_id, start, rate):
    component = FakeComponent()
    request = TrainingRequest("fit", "", "", id=request_id, samples=("s-one",))
    before = replace(batch("one"), request=request)
    after = replace(batch("two"), request=request)
    later = JobLoopState(f"fake:{start}", finished_jobs=1, last_job=FINISHED)
    with closing(loop_with(component)) as loop:
        first = submit_data(loop, JobLoopState("fake:base"), before, PARAMETERS)
        (job,) = component.jobs
        assert first.consumed_ids == {request_id, consumed_sample_id("s-one")}
        assert job.request_id == request_id and job.data.read() == replace(before, request=None)
        assert (job.backend, job.start, job.parameters) == ("fake", "fake:base", PARAMETERS)
        result = first.result
        assert result.artifact is None and result.training_job_id == job.job_id
        assert result.metrics["training_job"] == {"job_id": job.job_id, "backend": "fake", "event": "submitted"}
        assert JobLoopState.from_dict(result.state).jobs == (RunningJob(job.job_id, "fake:base"),)
        retried = submit_data(loop, later, after, {"learning_rate": rate})
        assert first.result.training_job_id == retried.result.training_job_id == loop.job_id(request)
        other_request = loop.job_id(replace(request, id=request_id + ":2"))
        beside = JobLoop(component, scenario=loop.scenario, scenario_component="harness", data_store=loop.data_store)
        assert len({loop.job_id(request), other_request, beside.job_id(request)}) == 3
        beside.close()
        assert job.data.read() == replace(before, request=None)
        with closing(loop_with(component, scenario="code")) as other:
            another = submit_data(other, JobLoopState("fake:base"), before, PARAMETERS)
            assert another.result.training_job_id != job.job_id
        assert len(component.jobs) == 3
    with pytest.raises(ReefError, match="closed"):
        loop.data_store.read("acme", "item")


@pytest.mark.integration
def test_content_keys_bound_peak_memory_and_round_trip_the_ordered_rows():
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
    reversed_rows = replace(data, samples=rows[::-1])
    assert job_data_key(data) != job_data_key(reversed_rows)
    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as store:
        for source in (data, reversed_rows):
            reference = store.job_directories.write(source)
            assert reference.read().samples == source.samples
            assert reference.key == job_data_key(source)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(failed=st.lists(st.booleans(), min_size=2, max_size=5))
@example(failed=[False, True, False])
def test_serial_jobs_release_capacity_only_after_terminal_commits(failed):
    component = FakeComponent()
    state = JobLoopState("fake:base")
    with closing(JobLoop(component, scenario="math", scenario_component="weights")) as loop:
        assert loop.poll(state) is None
        for index, fails in enumerate(failed):
            # An explicitly selected start still occupies the only slot of a serial backend.
            source = {"start": "fake:other", "train_from": "a1"} if index % 2 else {}
            submitted = submit_data(loop, state, batch(str(index)), PARAMETERS, **source)
            running = JobLoopState.from_dict(submitted.result.state)
            job_id = submitted.result.training_job_id
            assert loop.poll(running) is None
            for named in ({}, {"start": "fake:other", "train_from": "a2"}):
                with pytest.raises(ValueError, match="one such job at a time"):
                    submit_data(loop, running, batch("blocked"), PARAMETERS, **named)
            assert len(component.jobs) == index + 1
            with pytest.raises(ValueError, match="has not ended"):
                loop.end(running, running.jobs[0], JobStatus(job_id, "running"))
            status = JobStatus(job_id, "failed", error="stopped") if fails else JobStatus(job_id, "finished")
            component.statuses[job_id] = status
            ended = loop.poll(running)
            assert not ended.consumed_ids
            state = JobLoopState.from_dict(ended.result.state)
            assert not state.jobs and state.last_job.job_id == job_id
            assert state.finished_jobs == index + 1 and state.last_job.event == status.state
    assert len(component.jobs) == len(failed)
    assert {job.component for job in component.jobs} == {"weights"}
    assert [job.previous_job_id for job in component.jobs] == [None, *(job.job_id for job in component.jobs[:-1])]


@pytest.mark.integration
def test_named_jobs_keep_distinct_starts_and_poll_in_submission_order():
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
    jobs = state.jobs
    assert loop.poll(state) is None
    saved = SavedCheckpoint(1, "/third/1", None, content="third:1")
    component.statuses[second.job_id] = JobStatus(second.job_id, "finished")
    component.statuses[continuing.job_id] = JobStatus(continuing.job_id, "running", (saved,))
    ended = loop.poll(state).result
    assert ended.training_job_id == second.job_id and ended.metrics["training_job"]["event"] == "finished"
    state = JobLoopState.from_dict(ended.state)
    assert (state.jobs, state.finished_jobs, state.last_job.job_id) == ((jobs[0], jobs[2]), 1, second.job_id)
    published = loop.poll(state).result
    assert (
        published.training_job_id == continuing.job_id and published.metrics["training_job"]["event"] == "checkpoint"
    )
    after = JobLoopState.from_dict(published.state)
    assert (
        after.jobs == (jobs[0], replace(jobs[2], checkpoints_handled=1, checkpoint_steps=(1,)))
        and after.start == saved.path
    )
    assert loop.poll(after) is None
    loop.close()


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.lists(st.sampled_from(["named", "continuing"]), min_size=1, max_size=12), st.booleans())
@example(["named", "continuing", "named", "continuing"], False)
@example(["named", "named"], True)
def test_interleaved_checkpoint_replay_preserves_isolation_and_moves_only_the_continuing_start(order, isolated):
    component = FakeComponent(runs_concurrent_jobs=True)
    data = JobData(
        "trial",
        batch().samples,
        request=TrainingRequest("trial", "", "", id="trial", train_from="a1", isolated=isolated),
    )
    state = JobLoopState("fake:base")
    with closing(loop_with(component)) as loop:
        if isolated:
            for named in ({}, {"start": "fake:a2", "train_from": "a2"}):
                with pytest.raises(ValueError, match="isolated"):
                    submit_data(loop, state, data, PARAMETERS, **named)
            assert not component.jobs
        submitted = submit_data(loop, state, data, PARAMETERS, start="fake:a1", train_from="a1")
        state = JobLoopState.from_dict(submitted.result.state)
        state = JobLoopState.from_dict(submit_data(loop, state, batch(), PARAMETERS).result.state)
        named, continuing = state.jobs
        assert named.isolated == isolated and not continuing.isolated
        jobs = {"named": named, "continuing": continuing}
        saved = {"named": [], "continuing": []}
        for step, key in enumerate(order, 1):
            job = jobs[key]
            checkpoint = SavedCheckpoint(step, f"/{key}/{step}", None, content=f"{key}:{step}")
            saved[key].append(checkpoint)
            component.statuses[job.job_id] = JobStatus(job.job_id, "running", tuple(saved[key]))
            published = loop.poll(JobLoopState.from_dict(json.loads(json.dumps(state.to_dict())))).result
            assert published.training_job_id == job.job_id and published.artifact.content == checkpoint.content
            assert published.train_from == job.train_from and published.isolated == job.isolated
            state = JobLoopState.from_dict(published.state)
            expected = saved["continuing"][-1].path if saved["continuing"] else "fake:base"
            assert state == JobLoopState(
                expected,
                tuple(
                    replace(
                        job,
                        checkpoints_handled=len(saved[key]),
                        checkpoint_steps=tuple(c.step for c in saved[key]),
                    )
                    for key, job in jobs.items()
                ),
            )
            assert loop.poll(state) is None
        for key, job in jobs.items():
            component.statuses[job.job_id] = JobStatus(job.job_id, "finished", tuple(saved[key]))
            state = JobLoopState.from_dict(loop.poll(state).result.state)
        assert not state.jobs and state.start == expected and state.finished_jobs == 2
        submit_data(loop, state, batch("next"), PARAMETERS)
        assert [job.start for job in component.jobs] == ["fake:a1", "fake:base", expected]


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 5), st.integers(1, 4))
@example(1, 1)
def test_moving_the_start_discards_cancelled_checkpoints_but_named_jobs_can_continue(count, waiting):
    component = FakeComponent(runs_concurrent_jobs=True)
    with closing(loop_with(component)) as loop:
        named = tuple(RunningJob(f"named-{n}", "fake:a1", train_from="a1") for n in range(count))
        old = RunningJob("old", "fake:base")
        state = JobLoopState("fake:base", (*named, old), 1, FINISHED)
        moved = loop.started_from(state, "fake:new")
        assert moved == JobLoopState("fake:new", (*named, replace(old, cancelled=True)), 1, FINISHED)
        assert moved.continuing_job is None and JobLoopState.from_dict(moved.to_dict()) == moved
        assert component.cancelled == []
        loop.stop_continuing(state)
        loop.stop_continuing(moved)
        assert component.cancelled == ["old", "old"]
        assert loop.accepts_job(moved, continues=False) and not loop.accepts_job(moved, continues=True)
        with pytest.raises(ValueError, match="one such job at a time"):
            submit_data(loop, moved, batch("next"), PARAMETERS)
        for job in named:
            component.statuses[job.job_id] = JobStatus(job.job_id, "running")
        saved = tuple(SavedCheckpoint(i, f"/old/{i}", None, content=f"old:{i}") for i in range(1, waiting + 1))
        component.statuses["old"] = JobStatus("old", "running", saved)
        assert loop.poll(moved) is None
        side = submit_data(loop, moved, batch("beside"), PARAMETERS, start="fake:a1", train_from="a1")
        component.statuses["old"] = JobStatus("old", "finished", saved)
        ended = loop.poll(JobLoopState.from_dict(side.result.state)).result
        event = ended.metrics["training_job"]
        assert ended.training_job_id == "old" and event["event"] == "failed" and "start changed" in event["error"]
        after = JobLoopState.from_dict(ended.state)
        assert after.jobs[:-1] == named and after.jobs[-1].job_id == component.jobs[0].job_id
        assert loop.accepts_job(after, continues=True)
        submit_data(loop, after, batch("next"), PARAMETERS)
        assert [job.start for job in component.jobs] == ["fake:a1", "fake:new"]
        loop.cancel(state)
        assert component.cancelled == ["old", "old", *(job.job_id for job in named), "old"]


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 5), st.integers(0, 4))
@example(1, 0)
@example(4, 2)
def test_invalid_checkpoint_blocks_later_rows_until_correction_and_recovery(count, invalid):
    component = FakeComponent()
    with closing(loop_with(component)) as loop:
        running = submit_data(loop, JobLoopState("fake:base"), batch(), PARAMETERS)
        state = JobLoopState.from_dict(running.result.state)
        (job,) = state.jobs
        assert loop.poll(state) is None
        saved = tuple(
            SavedCheckpoint(i, f"/{i}", None, {"loss": 0.5 / i}, content=f"stored:{i}") for i in range(1, count + 1)
        )
        metrics = {"optimizer_steps": count * 2}
        for index, checkpoint in enumerate(saved):
            prefix = saved[:index]
            if index == invalid % count:
                broken = replace(checkpoint, metrics={"training_job": 1})
                component.statuses[job.job_id] = JobStatus(
                    job.job_id, "finished", (*prefix, broken, *saved[index + 1 :])
                )
                with pytest.raises(ValueError, match="training metrics name 'training_job'"):
                    loop.poll(state)
                # A retry must see the very same broken checkpoint.
                with pytest.raises(ValueError, match="training metrics name 'training_job'"):
                    loop.poll(JobLoopState.from_dict(state.to_dict()))
            # A completed job must still publish every corrected checkpoint before its end.
            component.statuses[job.job_id] = (
                JobStatus(job.job_id, "running", (*prefix, checkpoint))
                if index < invalid % count
                else JobStatus(job.job_id, "finished", saved, metrics=metrics)
            )
            published = loop.poll(state).result
            assert (published.artifact.content, published.artifact.local_path) == (checkpoint.content, None)
            assert published.metrics == {
                "loss": 0.5 / (index + 1),
                "training_job": {"job_id": job.job_id, "backend": "fake", "event": "checkpoint", "step": index + 1},
            }
            state = JobLoopState.from_dict(published.state)
            assert state.start == checkpoint.path and state.jobs == (
                replace(job, checkpoints_handled=index + 1, checkpoint_steps=tuple(range(1, index + 2))),
            )
            if index < invalid % count:
                assert loop.poll(state) is None
        ended = loop.poll(state).result
        state = JobLoopState.from_dict(ended.state)
        assert state == JobLoopState(saved[-1].path, (), 1, JobOutcome(job.job_id, "fake", "finished", metrics))
        assert ended.metrics["training_job"]["event"] == "finished" and ended.metrics["optimizer_steps"] == count * 2
        submit_data(loop, state, batch("next"), PARAMETERS)
        assert component.jobs[-1].start == saved[-1].path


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
            update = loop.poll(state, late_parent=lambda job_id, step: f"{job_id}:before:{step}")
            if repeated:
                assert update is None
            else:
                assert update is not None and update.result.artifact is not None
                assert update.result.artifact.content == saved[step].content
                late = step < max(saved)
                assert update.result.isolated == late
                assert update.result.train_from == (f"job:before:{step}" if late else None)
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
@settings(max_examples=8, deadline=None)
@given(st.lists(st.integers(3, 1000), max_size=6, unique=True).map(sorted))
@example([])
@example([4, 8, 16])
def test_checkpoint_steps_are_exact_and_count_only_jobs_require_recovery(steps, later):
    # Later valid checkpoints cannot repair a corrupt or incomplete prefix.
    known = [1, 2, *later]
    legacy = JobLoopState("base", (RunningJob("job", "origin", len(known)),))
    encoded = legacy.to_dict()
    encoded["jobs"][0]["checkpoint_steps"] = [*steps, *later] if isinstance(steps, list) else steps
    with pytest.raises(ValueError, match="checkpoint_steps"):
        JobLoopState.from_dict(encoded)

    saved = tuple(SavedCheckpoint(step, f"/{step}", None, content=f"stored:{step}") for step in known)
    component = FakeComponent()
    component.statuses["job"] = JobStatus("job", "running", saved)
    with closing(loop_with(component)) as loop:
        with pytest.raises(ValueError, match=r"recover.*job"):
            loop.poll(legacy)
        with pytest.raises(ValueError, match=r"recover.*job"):
            loop.publish(legacy, legacy.jobs[0], saved[0])
        encoded["jobs"][0]["checkpoint_steps"] = known
        recovered = JobLoopState.from_dict(encoded)
        assert loop.poll(recovered) is None
        for checkpoint in saved:
            with pytest.raises(ValueError, match="already published"):
                loop.publish(recovered, recovered.jobs[0], checkpoint)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.integers(0, 1000), min_size=5, max_size=8, unique=True))
@example([8, 4, 0, 6, 12])
def test_a_state_from_before_concurrent_jobs_reads_as_one_job_that_continues_the_start(steps):
    records = []
    older = {"start": "/s", "job": None, "finished_jobs": 1, "last_job": FINISHED.to_dict()}
    assert JobLoopState.from_dict(older) == JobLoopState("/s", (), 1, FINISHED)
    with pytest.raises(ValueError, match="job_id and checkpoints_handled"):
        JobLoopState.from_dict({**older, "job": {"job_id": "j"}})

    # Recover each prefix from the durable events. Discovery order need not follow step order.
    for count in range(len(steps) + 1):
        state = {**older, "job": {"job_id": "j", "checkpoints_handled": count}}
        restored = JobLoopState.from_dict(state)
        assert restored == JobLoopState("/s", (RunningJob("j", "/s", count),), 1, FINISHED)
        assert JobLoopState.from_dict(restored.to_dict()) == restored
        if count:
            with pytest.raises(CommitHistoryError, match="cannot recover checkpoint steps"):
                recovered_checkpoint_state(state, records)
            step = steps[count - 1]
            records.append(
                CommitRecord(
                    scenario="math",
                    commit_number=count,
                    snapshot=SnapshotRef(f"step-{step}", "base"),
                    checkpoint=True,
                    algorithm_state=state,
                    high_water_sequence=count,
                    high_water_offset=count,
                    training_job_id="j",
                    metrics={"training_job": {"job_id": "j", "event": "checkpoint", "step": step}},
                )
            )
        recovered = recovered_checkpoint_state(state, records)
        assert recovered is not None
        job = RunningJob("j", "/s", count, checkpoint_steps=tuple(sorted(steps[:count])))
        assert JobLoopState.from_dict(recovered) == JobLoopState("/s", (job,), 1, FINISHED)
        assert recovered_checkpoint_state(recovered, ()) == recovered


def job_trainer(state: JobLoopState, component: TrainingComponent) -> Trainer:
    """A trainer in the committed ``state``, whose queued request names one trajectory."""
    trainer = request_trainer("math", component, open_sample_store(None, "math")[1], state=state.to_dict())
    queue_trainer_request(trainer, "t1")
    return trainer


@pytest.mark.integration
def test_import_and_cancel_failures_follow_the_commit_boundary_and_preserve_named_jobs(component, monkeypatch):
    from unittest.mock import Mock

    continuing = RunningJob("job-1", "/start")
    named = RunningJob("job-2", "fake:a1", train_from="a1")
    running = JobLoopState("/start", (continuing, named), 1, FINISHED)
    trainer = job_trainer(running, component)
    artifact = Artifact.local(Path("/snapshots/old"))
    with monkeypatch.context() as patch:
        patch.setattr(component, "import_start", Mock(side_effect=ValueError("these weights cannot train")))
        with pytest.raises(TrainingStartRefusedError, match="these weights cannot train"):
            trainer.start_from(trainer.import_start(artifact))
    assert not component.cancelled and JobLoopState.from_dict(trainer.state) == running
    observer = Trainer.build("math", memory_records("math"))
    with pytest.raises(TrainingStartRefusedError, match="trains nothing"):
        observer.import_start(artifact)

    imported = trainer.import_start(artifact)
    assert component.imported == [Path("/snapshots/old")]
    with pytest.raises(OSError, match="record failed"), trainer.starting_from(imported):
        raise OSError("record failed")
    assert not component.cancelled and JobLoopState.from_dict(trainer.state) == running
    recorded = JobLoopState("fake:old", (replace(continuing, cancelled=True), named), 1, FINISHED)
    with monkeypatch.context() as patch:
        patch.setattr(component, "cancel", Mock(side_effect=RuntimeError("stop failed")))
        with pytest.raises(RuntimeError, match="stop failed"):
            trainer.start_from(imported)
        assert JobLoopState.from_dict(trainer.state) == running
        with pytest.raises(RuntimeError, match="stop failed"), trainer.starting_from(imported):
            pass
        assert JobLoopState.from_dict(trainer.state) == recorded
    assert not component.cancelled
    with trainer.starting_from(imported):
        pass
    assert component.cancelled == ["job-1"] and trainer.job_running
    assert JobLoopState.from_dict(trainer.state) == recorded
    # Recovery that starts from the last committed state must produce exactly the same cancellation.
    recovered = job_trainer(running, component)
    recovered.start_from(imported)
    assert JobLoopState.from_dict(recovered.state) == recorded
    assert component.cancelled == ["job-1", "job-1"]


@pytest.mark.integration
def test_restart_boundaries_never_consume_the_waiting_batch_or_publish_a_stale_result(tmp_path):
    class RacingComponent(FakeComponent):
        def status(self, job_id):
            if self.change_start:
                self.change_start = False
                self.trainer.start_from("fake:old")
            return super().status(job_id)

    saved = SavedCheckpoint(0, str(tmp_path / "0"), None, content="stored:0")
    for status in ("unknown", "running", "finished", "replaced"):
        component = RacingComponent()
        running = JobLoopState("fake:base", (RunningJob("job-1", "fake:base"),))
        trainer = component.trainer = job_trainer(running, component)
        component.change_start = status == "replaced"
        assert trainer.job_running and trainer.needs_polling() and not trainer.has_pending_commit
        if status in ("running", "replaced"):
            component.statuses["job-1"] = JobStatus("job-1", "running")
            if status == "running":
                assert advance_job(trainer.jobs) is None
            component.statuses["job-1"] = JobStatus("job-1", "running", (saved,))
            published = advance_job(trainer.jobs)
            if status == "replaced":
                assert published is None and not trainer.has_pending_commit and component.cancelled == ["job-1"]
                running = JobLoopState("fake:old", (RunningJob("job-1", "fake:base", cancelled=True),))
            else:
                assert published is not None and published.metrics["training_job"]["event"] == "checkpoint"
                trainer.jobs.settle_commit(trainer.jobs.prepare_commit(published))
                running = JobLoopState(saved.path, (RunningJob("job-1", "fake:base", 1, checkpoint_steps=(0,)),))
            assert JobLoopState.from_dict(trainer.state) == running
        assert trainer.pending_request is None and not component.jobs
        if status != "unknown":
            component.statuses["job-1"] = JobStatus("job-1", "finished", () if status == "finished" else (saved,))
        cancelled = list(component.cancelled)
        ended = advance_job(trainer.jobs)
        outcome = "failed" if status in ("unknown", "replaced") else "finished"
        assert ended is not None and trainer.has_pending_commit and ended.metrics["training_job"]["event"] == outcome
        with pytest.raises(CommitPendingError, match="waits for its commit"):
            trainer.start_from("fake:new")
        with pytest.raises(CommitPendingError, match="waits for its commit"), trainer.starting_from("fake:new"):
            pytest.fail("a pending commit cannot be overridden")
        assert component.cancelled == cancelled and JobLoopState.from_dict(trainer.state) == running
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))
        state = JobLoopState.from_dict(trainer.state)
        assert (state.jobs, state.start, state.finished_jobs) == ((), running.start, 1)
        if status == "finished":
            trainer.start_from("fake:new")
            assert JobLoopState.from_dict(trainer.state) == JobLoopState(
                "fake:new", (), 1, JobOutcome("job-1", "fake", "finished")
            )
            assert not component.cancelled
        assert advance_job(trainer.jobs) is not None
        [job] = component.jobs
        assert job.start == ("fake:new" if status == "finished" else running.start)


def train_record(record_id: str, parameters: dict, sample_id: str) -> TrainingRequest:
    payload = {
        "text": "train",
        "session": "s-1",
        "artifact_id": "r-1",
        "parameters": parameters,
        "samples": [sample_id],
    }
    return TrainingRequest.from_json(payload, request_id=record_id)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 12), st.floats(1e-7, 1.0))
@example(4, 2e-5)
def test_request_parameters_and_shared_benchmark_membership_reach_exactly_one_job_row(repeats, rate):
    with TemporaryDirectory() as tmp:
        check_training_inputs(FakeComponent(), Path(tmp), repeats, rate)


def check_training_inputs(component, tmp_path, repeats, rate):
    session, samples = open_sample_store(tmp_path / "records", "math")
    trajectory = policy_trajectory("t1", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")
    task = write_harbor_task(task_for("task-a", "record-1", 9000), tmp_path)
    samples.data.create(
        samples.owner,
        [
            NewItem("t1", trajectory.trajectory, {"kind": "trajectory", "scenarios": {"math": "train"}}),
            NewItem("task-a", task, {"kind": "task", "benchmarks": ["suite", "more", "held"]}),
        ],
    )
    for benchmark, split in (("suite", "train"), ("more", "train"), ("held", "eval")):
        samples.data.holds.hold(samples.owner, "math", "benchmark", benchmark, split)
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

    sft = {"objective": "sft", "learning_rate": rate}
    assert train(train_record("sft", sft, "t1")) == sft
    rl = {"objective": "provided:Objective", "rollout": {"rollouts_per_task": repeats}}
    assert train(train_record("rl", rl, "task-a")) == rl
    assert [type(sample).__name__ for job in component.jobs for sample in job.data.read().samples] == [
        "TrajectorySample",
        "TaskSample",
    ]
    first, second = component.jobs
    assert second.previous_job_id == first.job_id
    assert [sample.metadata["task"]["name"] for sample in second.data.read().samples] == ["task-a"]
    trainer.job_loop_required().close()
    assert samples.data.read(samples.owner, "task-a") is not None
    session.close()
