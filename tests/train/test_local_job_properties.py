"""Durable local jobs under storage outages, takeover, restart and changes of mount."""

import os
import shutil
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.storage.data.job_data import JobDataReader
from reef.storage.durable_files import read_json, write_json
from reef.train import local_jobs
from reef.train.component import JobFailedWithMetricsError
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE, RESULT_FILE, JobPublicationError
from reef.train.software import training_software
from tests.support.local_jobs import WAIT_SECONDS, GatedComponent, close_during_run, on_host, training_job, wait_ended
from tests.support.polling import wait_until


@pytest.fixture(scope="module")
def sample_job():
    return training_job("a")


class IndexedMetrics(GatedComponent):
    """Make even two successful runs distinguishable in the result log."""

    def run(self, job, directory):
        if job.parameters.get("indexed_failure"):
            self.runs.append(job.job_id)
            raise JobFailedWithMetricsError("training failed", {"job": job.job_id})
        super().run(job, directory)
        return {"job": job.job_id}


# Fixes: b31259916, a5123884d
@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(
    cases=st.lists(
        st.tuples(st.integers(0, 3), st.sampled_from(["success", "fail", "fail_with_metrics", "indexed_failure"])),
        min_size=1,
        max_size=4,
    ),
    concurrent=st.booleans(),
)
@example(cases=[(2, "indexed_failure"), (1, "success"), (0, "success")], concurrent=False)
@example(cases=[(2, "success"), (0, "indexed_failure")], concurrent=True)
@example(cases=[(0, "fail"), (0, "fail_with_metrics"), (1, "fail_with_metrics")], concurrent=False)
def test_every_result_attempt_and_restart_retain_the_runs_own_metrics_and_checkpoint_prefix(
    sample_job, cases, concurrent
):
    submissions = [
        replace(sample_job, job_id=f"job-{i}", parameters={outcome: True}) for i, (_, outcome) in enumerate(cases)
    ]
    delays = {job.job_id: count for job, (count, _) in zip(submissions, cases, strict=True)}
    attempts = {name: [] for name in delays}

    def unreliable_write(path, value):
        name = path.parent.name
        if path.name == RESULT_FILE:
            attempts[name].append(dict(value))
            if len(attempts[name]) <= delays[name]:
                raise OSError("storage unavailable")
        write_json(path, value)

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        patch.setattr(local_jobs, "RETRY_SECONDS", 0.001)
        patch.setattr(local_jobs, "write_json", unreliable_write)
        with closing(IndexedMetrics(root, concurrent=concurrent)) as worker:
            worker.start_jobs()
            for job in submissions:
                worker.submit(job)
                worker.submit(job)
            wait_until(lambda: all(worker.status(name).state != "running" for name in delays))
        assert sorted(worker.runs) == list(delays)
        if not concurrent:
            assert worker.runs == list(delays)
        assert not worker.unwritten_results and not worker.active_jobs
        with closing(IndexedMetrics(root)) as restarted:
            restarted.start_jobs()
            for job, (count, outcome) in zip(submissions, cases, strict=True):
                name = job.job_id
                restarted.submit(job)
                restarted.cancel(name)
                errors = {
                    "fail": "RuntimeError: boom",
                    "fail_with_metrics": "JobFailedWithMetricsError: refused",
                    "indexed_failure": "JobFailedWithMetricsError: training failed",
                }
                metrics = {"fail": {}, "fail_with_metrics": {"rollout_rewards": {"add": [1.0]}}}.get(
                    outcome, {"job": name}
                )
                metrics = {"trained_steps": int(outcome == "success"), **metrics}
                expected = {"state": "finished" if outcome == "success" else "failed", "metrics": metrics}
                if outcome in errors:
                    expected["error"] = errors[outcome]
                assert attempts[name] == [expected] * (count + 1)
                assert read_json(root / name / RESULT_FILE) == expected
                path = str(root / name / "step-1")
                checkpoints = (SavedCheckpoint(1, path, path, {"loss": 1.0}),) if outcome == "success" else ()
                assert (
                    restarted.status(name)
                    == worker.status(name)
                    == JobStatus(name, checkpoints=checkpoints, **expected)
                )
            assert not restarted.queue
        assert restarted.runs == []


class StepsThenEnd(GatedComponent):
    """Saves a checkpoint at each of ``steps``, then ends as ``ending`` says."""

    def __init__(self, root, steps, ending):
        super().__init__(root)
        self.steps = steps
        self.ending = ending

    def run(self, job, directory):
        self.runs.append(job.job_id)
        for step in self.steps:
            self.save_checkpoint(directory, SavedCheckpoint(step, str(directory), str(directory)))
        if self.ending == "raise":
            raise RuntimeError("the service went away")
        if self.ending == "raise_with_count":
            raise JobFailedWithMetricsError("refused", {"trained_steps": 99})
        return {"trained_steps": 99} if self.ending == "return_count" else {}


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    steps=st.sets(st.integers(1, 50), max_size=4).map(sorted),
    ending=st.sampled_from(["return", "raise", "return_count", "raise_with_count"]),
    read_failures=st.integers(0, 2),
)
@example(steps=[], ending="raise", read_failures=0)
@example(steps=[], ending="return", read_failures=0)
@example(steps=[4, 8], ending="raise", read_failures=2)
def test_every_ended_job_reports_its_trained_steps_however_it_ends(sample_job, steps, ending, read_failures):
    """The count of the run wins over the checkpoints', and a failed read of them neither loses nor repeats the run."""
    with TemporaryDirectory() as temporary, pytest.MonkeyPatch.context() as patch:
        with closing(StepsThenEnd(Path(temporary), steps, ending)) as worker:
            failures = [OSError("storage unavailable")] * read_failures
            progress = worker.progress_metrics

            def unreliable_progress(directory):
                if failures:
                    raise failures.pop()
                return progress(directory)

            patch.setattr(local_jobs, "RETRY_SECONDS", 0.001)
            patch.setattr(worker, "progress_metrics", unreliable_progress)
            worker.start_jobs()
            worker.submit(sample_job)
            wait_ended(worker, "a")
            status = worker.status("a")
        assert status.state == ("failed" if ending.startswith("raise") else "finished")
        last = steps[-1] if steps else 0
        assert status.metrics == {"trained_steps": 99 if ending.endswith("count") else last}
        assert worker.runs == ["a"] and not failures


class CorruptsItsList(GatedComponent):
    """A job with ``{"corrupt": true}`` leaves a checkpoint list that no reader takes, then ends."""

    def run(self, job, directory):
        if job.parameters.get("corrupt"):
            (directory / CHECKPOINTS_FILE).write_text(self.content, encoding="utf-8")
            if job.parameters.get("fail"):
                raise RuntimeError("boom")
            return {"loss": 1.0}
        return super().run(job, directory)


@pytest.mark.parametrize("content", ["{", "[]", "{}", '{"checkpoints": [{}]}'])
@pytest.mark.parametrize("fail", [False, True])
def test_a_corrupt_checkpoint_list_keeps_the_result_and_the_next_job_still_runs(tmp_path, content, fail):
    with closing(CorruptsItsList(tmp_path)) as worker:
        worker.content = content
        worker.start_jobs()
        worker.submit(training_job("a", corrupt=True, fail=fail))
        worker.submit(training_job("b"))
        wait_ended(worker, "b")
        result = read_json(tmp_path / "a" / RESULT_FILE)
        assert result["metrics"] == ({} if fail else {"loss": 1.0})
        assert result["state"] == ("failed" if fail else "finished")
        assert worker.status("b").metrics["trained_steps"] == 1


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    count=st.integers(1, 4),
    repeats=st.integers(1, 4),
    concurrent=st.booleans(),
    cancelled=st.sets(st.integers(0, 3)),
)
@example(count=1, repeats=1, concurrent=False, cancelled=set())
@example(count=4, repeats=4, concurrent=True, cancelled={0, 2})
def test_opt_in_takeover_runs_only_the_claimed_survivors_after_duplicates_and_cancellation(
    sample_job, count, repeats, concurrent, cancelled
):
    jobs = [replace(sample_job, job_id=f"job-{i}") for i in range(count)]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        with closing(GatedComponent(root)) as first:
            for job in jobs:
                first.submit(job)
        with closing(GatedComponent(root, concurrent=concurrent)) as current:
            current.submit(replace(sample_job, job_id="b"))
            current.start_jobs(resume_existing=False)
            wait_ended(current, "b")
            current.submit(replace(sample_job, job_id="c"))
            wait_ended(current, "c")
            assert current.runs == ["b", "c"]
            assert all(current.status(job.job_id).state == "running" for job in jobs)
            live = []
            # Hold the queue across each burst so cancellation always precedes dispatch.
            with current.jobs_lock:
                for i, job in enumerate(jobs):
                    for _ in range(repeats):
                        current.submit(job)
                    if i in cancelled:
                        current.cancel(job.job_id)
                    else:
                        live.append(job.job_id)
                assert list(current.queue) == live
                assert set(current.adopted_submissions) == set(live)
            for job in jobs:
                wait_ended(current, job.job_id)
                current.submit(job)
        assert sorted(current.runs[2:]) == live
        if not concurrent:
            assert current.runs[2:] == live
        assert not current.adopted_submissions and not current.active_jobs and not current.queue
        for job in jobs:
            status = current.status(job.job_id)
            if job.job_id in live:
                assert status.state == "finished" and len(status.checkpoints) == 1
            else:
                assert status == JobStatus(job.job_id, "failed", error="cancelled")


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    adoptions=st.lists(st.integers(0, 3), min_size=2, max_size=5),
    order=st.lists(st.integers(0, 5), min_size=5, max_size=5),
)
@example(adoptions=[1, 0], order=[0, 1, 2, 3, 4])
@example(adoptions=[2, 0], order=[0, 1, 2, 3, 4])
@example(adoptions=[2, 0, 1], order=[0, 1, 2, 3, 4])
@example(adoptions=[0, 1, 0], order=[1, 2, 0, 3, 4])
@example(adoptions=[2, 1, 1], order=[1, 1, 1, 1, 1])
def test_repeated_interrupted_adoptions_keep_the_first_submission_order_and_resume_each_prefix(
    sample_job, adoptions, order
):
    jobs = [replace(sample_job, job_id=chr(ord("a") + i)) for i in range(len(adoptions))]
    timestamps = {job.job_id: 1_000_000_000 + order[i] * 10 for i, job in enumerate(jobs)}
    expected = sorted(timestamps, key=lambda name: (timestamps[name], name))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        with closing(GatedComponent(root)) as original:
            scope = original.run_scope
            for job in jobs:
                original.submit(job)
                stamp = timestamps[job.job_id]
                os.utime(root / job.job_id / JOB_FILE, (stamp, stamp))
            original.submit(replace(sample_job, job_id="done"))
            write_json(root / "done" / RESULT_FILE, {"state": "finished", "metrics": {}})

        # Each adoption really starts and saves one more step, leaving the job unfinished for the next mount.
        for job, hops in zip(jobs, adoptions, strict=True):
            name = job.job_id
            for hop in range(1, hops + 1):
                with closing(GatedComponent(root, checkpoint_count=4, gated=True)) as worker:
                    worker.start_jobs(resume_existing=False)
                    submitted = on_host(job, root / f"host-{hop}")
                    worker.submit(submitted)
                    try:
                        assert worker.started.wait(WAIT_SECONDS)
                        assert worker.run_scope == scope
                        record = read_json(root / name / JOB_FILE)
                        assert record["submitted_at_ns"] == timestamps[name] * 1_000_000_000
                        assert record["start"] == submitted.start
                        assert (root / name / JOB_FILE).stat().st_mtime > max(timestamps.values())
                    finally:
                        close_during_run(worker, name)
                    assert not (root / name / RESULT_FILE).exists()
                    assert worker.resumed_from == {name: hop - 1}
                    assert len(worker.status(name).checkpoints) == hop

        steps = max(adoptions) + 1
        with closing(GatedComponent(root, checkpoint_count=steps)) as restarted:
            restarted.start_jobs(resume_existing=True)
            for name in expected:
                wait_ended(restarted, name)
            assert restarted.runs == expected
            assert restarted.resumed_from == dict(zip(timestamps, adoptions, strict=True))
            assert restarted.status("done") == JobStatus("done", "finished")
            for name in expected:
                assert restarted.status(name).state == "finished"
                assert [c.step for c in restarted.status(name).checkpoints] == list(range(1, steps + 1))


class FailingReader(JobDataReader):
    def job_directory(self, uri):
        raise OSError("storage unavailable")

    def job_task_paths(self, directory):
        return ()


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(
    faults=st.lists(st.sampled_from(["read", "verify", "write"]), max_size=6),
    concurrent=st.booleans(),
    tasks=st.integers(0, 4),
)
@example(faults=[], concurrent=False, tasks=1)
@example(faults=["read"], concurrent=False, tasks=1)
@example(faults=["write"], concurrent=False, tasks=1)
@example(faults=["write"], concurrent=True, tasks=1)
@example(faults=["write", "verify", "read", "write"], concurrent=True, tasks=3)
def test_only_paths_change_during_adoption_even_after_reader_and_publication_failures(
    sample_job, faults, concurrent, tasks
):
    """Each failure must leave an active retry holding this host's paths and the prior host's file intact."""
    with TemporaryDirectory() as temporary, pytest.MonkeyPatch.context() as patch:
        root = Path(temporary)
        job = replace(
            sample_job,
            request_id="req-1",
            component="policy",
            previous_job_id="prev-0",
            train_from_artifact_id="art-0",
            model="org/model",
        )
        directory = root / job.job_id
        with closing(GatedComponent(root)) as original:
            original.submit(on_host(job, root / "host-a"))
        job_path = directory / JOB_FILE
        before = read_json(job_path)
        stamp = job_path.stat().st_mtime_ns
        with closing(GatedComponent(root, concurrent=concurrent)) as worker:
            worker.start_jobs(resume_existing=False)
            with pytest.raises(OSError, match="storage unavailable"):
                worker.submit(replace(job, data=replace(job.data, reader=FailingReader())))
            assert not worker.runs and not worker.queue and not worker.adopted_submissions
            assert not (directory / RESULT_FILE).exists()
            assert worker.status("a").state == "running" and read_json(job_path) == before

            pending = list(faults)
            retried = []
            reads = 0
            retry = worker.retry_job

            def inject(stage):
                nonlocal reads
                if pending and pending[0] == stage:
                    reads = 0
                    pending.pop(0)
                    raise OSError(f"temporary {stage} failure")

            def read(path):
                nonlocal reads
                if path == job_path:
                    reads += 1
                    inject("read" if reads == 1 else "verify")
                return read_json(path)

            def write(path, value):
                if path == job_path:
                    inject("write")
                write_json(path, value)

            def observe(name, error, *, wait_first=False):
                with worker.jobs_lock:
                    retried.append(
                        (
                            type(error),
                            wait_first,
                            name in worker.adopted_submissions,
                            name in worker.active_jobs,
                            (directory / RESULT_FILE).exists(),
                            worker.status(name).state,
                            list(worker.runs),
                            read_json(job_path),
                        )
                    )
                retry(name, error, wait_first=wait_first)

            patch.setattr(local_jobs, "RETRY_SECONDS", 0.001)
            patch.setattr(local_jobs, "read_json", read)
            patch.setattr(local_jobs, "write_json", write)
            patch.setattr(worker, "retry_job", observe)
            adopted = on_host(job, root / "host-b", tasks)
            worker.submit(adopted)
            wait_ended(worker, "a")
        assert not pending
        assert retried == [(JobPublicationError, concurrent, True, True, False, "running", [], before)] * len(faults)
        assert worker.runs == ["a"] and not worker.active_jobs and not worker.adopted_submissions
        assert worker.seen_data == {"a": adopted.data.path}
        assert worker.seen_task_paths == {"a": adopted.data.task_paths}
        assert worker.seen_starts == {"a": adopted.start}
        assert worker.status("a").state == "finished"
        assert read_json(job_path) == {
            "start": adopted.start,
            "data": {
                **adopted.data.to_dict(),
                "path": str(adopted.data.path),
                "task_paths": list(map(str, adopted.data.task_paths)),
            },
            "submitted_at_ns": stamp,
            "scenario": "s",
            "parameters": {},
            "request_id": "req-1",
            "component": "policy",
            "previous_job_id": "prev-0",
            "train_from_artifact_id": "art-0",
            "model": "org/model",
        }


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(steps=st.integers(1, 7), score=st.integers(-100, 100), failed=st.booleans())
@example(steps=2, score=0, failed=False)
def test_a_terminal_read_contains_every_durable_step_when_the_worker_finishes_between_reads(
    sample_job, steps, score, failed
):
    with TemporaryDirectory() as temporary, closing(GatedComponent(Path(temporary))) as worker:
        worker.submit(sample_job)
        directory = worker.job_directory("a")
        checkpoints = tuple(
            SavedCheckpoint(i, str(directory / f"step-{i}"), str(directory / f"step-{i}")) for i in range(1, steps + 1)
        )
        for checkpoint in checkpoints[:-1]:
            worker.save_checkpoint(directory, checkpoint)
        terminal = {"state": "failed", "error": "boom"} if failed else {"state": "finished"}
        terminal["metrics"] = {"score": score}
        expected = JobStatus("a", checkpoints=checkpoints, **terminal)

        def finish_during_read(path):
            value = read_json(path)
            patch.setattr(local_jobs, "read_json", read_json)
            worker.save_checkpoint(directory, checkpoints[-1])
            write_json(directory / RESULT_FILE, terminal)
            return value

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(local_jobs, "read_json", finish_during_read)
            raced = worker.status("a")
        assert raced == expected or raced == JobStatus("a", "running", checkpoints)
        assert worker.status("a") == expected
        worker.cancel("a")
        worker.save_checkpoint(directory, SavedCheckpoint(steps + 1, "late", "late"))
        assert worker.status("a") == expected


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(score=st.integers(-1000, 1000), failed=st.booleans(), repeats=st.integers(1, 4))
@example(score=0, failed=False, repeats=1)
def test_a_result_published_while_cancel_is_syncing_survives_all_subsequent_claims(sample_job, score, failed, repeats):
    with TemporaryDirectory() as temporary, closing(GatedComponent(Path(temporary))) as worker:
        worker.submit(sample_job)
        directory = worker.job_directory("a")
        result = {"state": "failed", "error": "worker error"} if failed else {"state": "finished"}
        result["metrics"] = {"score": score}
        sync = os.fsync

        def publish_elsewhere(fd):
            patch.setattr(os, "fsync", sync)
            write_json(directory / RESULT_FILE, result)
            sync(fd)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "fsync", publish_elsewhere)
            worker.cancel("a")
        with closing(GatedComponent(Path(temporary))) as restarted:
            restarted.start_jobs()
            for _ in range(repeats):
                restarted.submit(sample_job)
                worker.cancel("a")
                assert restarted.status("a") == JobStatus("a", **result)
        assert not restarted.runs and not worker.queue
        assert read_json(directory / RESULT_FILE) == result
        assert sorted(p.name for p in directory.iterdir()) == [JOB_FILE, RESULT_FILE]


def checkpoint_paths(mount, step, location):
    training = mount / "jobs" / "a" / f"step-{step}"
    artifact = mount / "reef-starts" / f"rollout_{step}"
    if location == "job":
        return training, training
    if location == "shared":
        return artifact, artifact
    return training, artifact


class WeightReader(GatedComponent):
    """Validate every prior weight file before publishing the next checkpoint."""

    def __init__(self, mount, location, *, gated=False):
        super().__init__(mount / "jobs", gated=gated)
        self.location = location
        self.mount = mount
        self.payloads = []

    def run(self, job, directory):
        earlier = self.saved(directory)
        for entry in earlier:
            assert entry.artifact_path is not None
            for path in (entry.path, entry.artifact_path):
                self.payloads.append((Path(path) / "weights").read_text(encoding="utf-8"))
        step = len(earlier) + 1
        training, artifact = checkpoint_paths(self.mount, step, self.location)
        self.started.set()
        if not self.allow_save.wait(WAIT_SECONDS):
            raise TimeoutError("worker was never released")
        for path in {training, artifact}:
            path.mkdir(parents=True)
            (path / "weights").write_text(f"step-{step}:{path.name}", encoding="utf-8")
        self.save_checkpoint(directory, SavedCheckpoint(step, str(training), str(artifact), {"step": step}))
        return {"steps": step}


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    legacy=st.booleans(),
    transfer=st.sampled_from(["move", "copy", "symlink"]),
    locations=st.lists(st.sampled_from(["job", "shared", "split"]), min_size=1, max_size=4),
)
@example(legacy=False, transfer="move", locations=["job"])
@example(legacy=True, transfer="symlink", locations=["job", "job"])
@example(legacy=True, transfer="copy", locations=["job"] * 3)
@example(legacy=True, transfer="copy", locations=["shared"] * 3)
@example(legacy=False, transfer="move", locations=["job"] * 3)
@example(legacy=False, transfer="copy", locations=["split", "shared", "job"])
def test_every_relocated_run_reads_the_prior_weights_and_only_appends_its_own_origin(
    sample_job, legacy, transfer, locations
):
    with TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        backing = root / "backing"
        backing.mkdir()
        mounts = []
        prior = []
        expected_payloads = []

        def mount_at(mount, final=False):
            mount.parent.mkdir(parents=True)
            if transfer == "symlink":
                mount.symlink_to(backing)
            elif mounts:
                if transfer == "move" or final:
                    shutil.move(str(mounts[-1]), str(mount))
                else:
                    shutil.copytree(mounts[-1], mount)
            mounts.append(mount)

        for step, location in enumerate(locations, 1):
            mount = root / str(step) / "shared"
            mount_at(mount)
            directory = mount / "jobs" / "a"
            training, artifact = checkpoint_paths(mount, step, location)
            with closing(WeightReader(mount, location, gated=True)) as worker:
                worker.start_jobs(resume_existing=False)
                worker.submit(sample_job)
                try:
                    assert worker.started.wait(WAIT_SECONDS)
                finally:
                    close_during_run(worker, "a")
                assert worker.payloads == expected_payloads
                assert not (directory / RESULT_FILE).exists()
            log = directory / CHECKPOINTS_FILE
            entry = {
                "step": step,
                "path": str(training),
                "artifact_path": str(artifact),
                "metrics": {"step": step},
                "directory": str(directory),
                "software": training_software(("reef",)),
            }
            assert read_json(log) == {"checkpoints": [*prior, entry]}
            if legacy and step == 1:
                # An older worker wrote no origin, and an adopter must never manufacture one for it.
                del entry["directory"]
                write_json(log, {"checkpoints": [entry]})
            prior.append(entry)
            expected_payloads.extend([f"step-{step}:{path.name}" for path in (training, artifact)])

        latest = mounts[-1]
        for mount in mounts:
            if mount.is_symlink():
                mount.unlink()
            elif mount != latest and mount.exists():
                shutil.rmtree(mount)
        final = root / "hosts" / "final" / "mnt" / "shared"
        mount_at(final, final=True)
        assert all(not mount.exists() for mount in mounts[:-1])
        directory = final / "jobs" / "a"
        expected = tuple(
            SavedCheckpoint(i, *map(str, checkpoint_paths(final, i, location)), {"step": i})
            for i, location in enumerate(locations, 1)
        )
        with closing(WeightReader(final, "job")) as successor:
            assert successor.saved(directory) == successor.status("a").checkpoints == expected
            successor.start_jobs(resume_existing=False)
            successor.submit(sample_job)
            wait_ended(successor, "a")
            next_step = len(locations) + 1
            path = str(directory / f"step-{next_step}")
            last = SavedCheckpoint(next_step, path, path, {"step": next_step})
            assert successor.status("a") == JobStatus(
                "a", "finished", (*expected, last), {"trained_steps": next_step, "steps": next_step}
            )
            assert successor.payloads == expected_payloads
            entries = read_json(directory / CHECKPOINTS_FILE)["checkpoints"]
            assert entries[:-1] == prior and entries[-1]["directory"] == str(directory)


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(label=st.text(alphabet="01abc", min_size=1, max_size=6), sibling=st.sampled_from(["hf", "reef-starts"]))
@example(label="0", sibling="hf")
@example(label="job-1", sibling="reef-starts")
def test_legacy_checkpoint_suffixes_require_a_real_child_and_keep_external_paths(label, sibling):
    with TemporaryDirectory() as temporary:
        base = Path(temporary)
        shared = base / "new" / label
        directory = shared / "jobs" / label
        training = directory / label
        artifact = shared / sibling / label
        existing = base / "external" / "weights"
        for path in (training, artifact, existing):
            path.mkdir(parents=True)
        # The same last component names the mount, job and weights. A bare parent must never count as weights.
        pairs = [
            (f"/old/{label}/{sibling}/{label}", str(artifact)),
            (f"/old/{label}/jobs/{label}/{label}", str(training)),
            (f"/old/other/{sibling}/{label}", str(artifact)),
            (f"/old/other/jobs/{label}/{label}", str(training)),
            (f"/old/missing/{label}", f"/old/missing/{label}"),
            (f"/old/missing/{sibling}", f"/old/missing/{sibling}"),
            (f"/old/jobs/{label}", f"/old/jobs/{label}"),
            (str(existing), str(existing)),
            ("/unrelated/missing/ckpt", "/unrelated/missing/ckpt"),
        ]
        raw = []
        expected = []
        for step, ((path, resolved), (artifact_path, resolved_artifact)) in enumerate(
            zip(pairs, reversed(pairs), strict=True), 1
        ):
            raw.append({"step": step, "path": path, "artifact_path": artifact_path, "metrics": {}})
            expected.append(SavedCheckpoint(step, resolved, resolved_artifact))
        log = directory / CHECKPOINTS_FILE
        write_json(log, {"checkpoints": raw})
        assert local_jobs.saved_checkpoints(directory) == tuple(expected)
        assert read_json(log) == {"checkpoints": raw}
