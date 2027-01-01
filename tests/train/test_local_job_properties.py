"""Drive the real local job queue through transient result failures."""

import os
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

from reef.core.training_jobs import SavedCheckpoint
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train import local_jobs
from reef.train.component import JobFailedWithMetricsError


class RecordingJobs(local_jobs.LocalJobComponent):
    """Every run records its job ID, including failures."""

    def __init__(self, root, concurrent):
        facts = LocalFacts()
        facts.concurrent_jobs = concurrent
        super().__init__(facts, root)
        self.runs = []

    def root_start(self, root):
        return "base"

    def import_start(self, artifact_dir):
        return str(artifact_dir)

    def check_job(self, job):
        pass

    def run(self, job, directory):
        self.runs.append(job.job_id)
        metrics = {"job": job.job_id}
        if job.parameters["fail"]:
            raise JobFailedWithMetricsError("training failed", metrics)
        self.save_checkpoint(directory, SavedCheckpoint(1, str(directory), str(directory), metrics))
        return metrics


@pytest.fixture(scope="module")
def data_ref():
    sample = policy_trajectory("s", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")
    return job_data_ref(JobData("batch", (sample,)))


# Fixes: b31259916, a5123884d
@pytest.mark.unit
@settings(max_examples=15, deadline=None)
@given(cases=st.lists(st.tuples(st.integers(0, 3), st.booleans()), min_size=1, max_size=4), concurrent=st.booleans())
@example(cases=[(2, True), (1, False), (0, False)], concurrent=False)
@example(cases=[(2, False), (0, True)], concurrent=True)
def test_transient_result_write_failures_never_retrain_an_ended_job(data_ref, cases, concurrent):
    """Each job runs once. The original metrics, checkpoint list and terminal state survive every retry."""
    failures = {f"job-{i}": count for i, (count, _) in enumerate(cases)}

    def unreliable_write(path, value):
        job = path.parent.name
        if path.name == local_jobs.RESULT_FILE and failures[job]:
            failures[job] -= 1
            raise OSError("storage unavailable")
        write_json(path, value)

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr(local_jobs, "RETRY_SECONDS", 0.001)
        patch.setattr(local_jobs, "write_json", unreliable_write)
        with closing(RecordingJobs(Path(directory), concurrent)) as jobs:
            jobs.start_jobs()
            for name, (_, fail) in zip(failures, cases, strict=True):
                job = TrainingJob(name, "stub", "base", data_ref, {"fail": fail}, scenario="s")
                jobs.submit(job)
                jobs.submit(job)
            wait_until(lambda: all(jobs.status(name).state != "running" for name in failures))
            assert sorted(jobs.runs) == list(failures)
            if not concurrent:
                assert jobs.runs == list(failures)
            for name, (_, fail) in zip(failures, cases, strict=True):
                status = jobs.status(name)
                assert status.state == ("failed" if fail else "finished")
                assert status.metrics == {"job": name}
                assert [c.step for c in status.checkpoints] == ([] if fail else [1])
                assert failures[name] == 0


@pytest.mark.unit
@settings(max_examples=25, deadline=None)
@given(
    legacy_first=st.booleans(),
    old_mount_still_present=st.booleans(),
    relocations=st.lists(
        st.sampled_from(["alpha", "beta", "gamma", "delta"]),
        min_size=2,
        max_size=4,
        unique=True,
    ),
    under_shared_root=st.booleans(),
)
@example(
    legacy_first=True,
    old_mount_still_present=True,
    relocations=["alpha", "beta", "gamma"],
    under_shared_root=False,
)
@example(
    legacy_first=True,
    old_mount_still_present=True,
    relocations=["alpha", "beta", "gamma"],
    under_shared_root=True,
)
@example(
    legacy_first=False,
    old_mount_still_present=False,
    relocations=["alpha", "beta", "gamma"],
    under_shared_root=False,
)
def test_checkpoint_relocation_preserves_legacy_and_recorded_origins(
    legacy_first, old_mount_still_present, relocations, under_shared_root
):
    """Appending checkpoints never overwrites legacy or prior-mount origin metadata across relocations."""
    with TemporaryDirectory() as tmpdir:
        base = Path(tmpdir).resolve()
        mounts: list[Path] = []
        expected_origins: list[str | None] = []

        def mount_path(name: str) -> Path:
            mount = base / name / "shared"
            mount.parent.mkdir(parents=True, exist_ok=True)
            return mount

        first_mount = mount_path(relocations[0])
        mounts.append(first_mount)
        first_job_dir = first_mount / "jobs" / "job-a"
        first_job_dir.mkdir(parents=True, exist_ok=True)
        first_ckpt = first_mount / "reef-starts" / "rollout_1" if under_shared_root else first_job_dir / "step-1"
        first_ckpt.mkdir(parents=True)
        (first_ckpt / "marker").write_text("ckpt-1", encoding="utf-8")
        if legacy_first:
            write_json(
                first_job_dir / local_jobs.CHECKPOINTS_FILE,
                {
                    "checkpoints": [
                        {
                            "step": 1,
                            "path": str(first_ckpt),
                            "artifact_path": str(first_ckpt),
                            "metrics": {},
                        }
                    ]
                },
            )
            expected_origins.append(None)
        else:
            with closing(RecordingJobs(first_mount / "jobs", concurrent=False)) as jobs:
                jobs.save_checkpoint(first_job_dir, SavedCheckpoint(1, str(first_ckpt), str(first_ckpt), {}))
            expected_origins.append(str(first_job_dir))

        for step, name in enumerate(relocations[1:], start=2):
            mount = mount_path(name)
            if old_mount_still_present:
                shutil.copytree(mounts[-1], mount)
            else:
                shutil.move(str(mounts[-1]), str(mount))
            mounts.append(mount)
            job_dir = mount / "jobs" / "job-a"
            ckpt = mount / "reef-starts" / f"rollout_{step}" if under_shared_root else job_dir / f"step-{step}"
            ckpt.mkdir(parents=True)
            (ckpt / "marker").write_text(f"ckpt-{step}", encoding="utf-8")
            with closing(RecordingJobs(mount / "jobs", concurrent=False)) as jobs:
                jobs.save_checkpoint(job_dir, SavedCheckpoint(step, str(ckpt), str(ckpt), {}))
            expected_origins.append(str(job_dir))

        recorded = read_json(mounts[-1] / "jobs" / "job-a" / local_jobs.CHECKPOINTS_FILE)
        assert recorded is not None
        assert [entry.get("directory") for entry in recorded["checkpoints"]] == expected_origins

        latest_mount = mounts.pop()
        for mount in mounts:
            if mount.exists():
                shutil.rmtree(mount)
        final_mount = base / "final" / "mnt" / "shared"
        final_mount.parent.mkdir(parents=True)
        shutil.move(str(latest_mount), str(final_mount))

        resolved = local_jobs.saved_checkpoints(final_mount / "jobs" / "job-a")
        assert [c.step for c in resolved] == list(range(1, len(relocations) + 1))
        for checkpoint in resolved:
            ckpt_path = Path(checkpoint.path)
            artifact_path = Path(checkpoint.artifact_path)
            assert ckpt_path.is_relative_to(final_mount)
            assert artifact_path.is_relative_to(final_mount)
            assert (ckpt_path / "marker").read_text(encoding="utf-8") == f"ckpt-{checkpoint.step}"


@pytest.mark.unit
@settings(max_examples=20, deadline=None)
@given(adoptions=st.lists(st.integers(0, 3), min_size=2, max_size=5))
@example(adoptions=[1, 0])
@example(adoptions=[2, 0, 1])
def test_adopted_job_publication_preserves_submission_order_on_restart(data_ref, adoptions):
    """Rewriting job.json during adoption never changes restart submission order."""
    with TemporaryDirectory() as tmpdir:
        root = Path(tmpdir).resolve()
        job_ids = [f"job-{idx}" for idx in range(len(adoptions))]
        with closing(RecordingJobs(root, concurrent=False)) as first:
            for idx, job_id in enumerate(job_ids):
                first.submit(TrainingJob(job_id, "stub", "base", data_ref, {"fail": False}, scenario="s"))
                ts = 1_000_000_000 + idx * 10
                os.utime(first.job_directory(job_id) / local_jobs.JOB_FILE, (ts, ts))

        with closing(RecordingJobs(root, concurrent=False)) as adopter:
            for idx, (job_id, count) in enumerate(zip(job_ids, adoptions, strict=True)):
                job_dir = adopter.job_directory(job_id)
                expected_ns = (1_000_000_000 + idx * 10) * 1_000_000_000
                for hop in range(1, count + 1):
                    submitted = read_json(job_dir / local_jobs.JOB_FILE)
                    assert submitted is not None
                    adopter.publish_adopted_job(
                        job_dir,
                        {
                            **submitted,
                            "start": f"/host-{hop}/start",
                            "data": {
                                **submitted["data"],
                                "path": f"/host-{hop}/data",
                                "task_paths": [f"/host-{hop}/task"],
                            },
                        },
                    )
                    after = read_json(job_dir / local_jobs.JOB_FILE)
                    assert after is not None
                    assert after["submitted_at_ns"] == expected_ns

        with closing(RecordingJobs(root, concurrent=False)) as restarted:
            restarted.start_jobs(resume_existing=True)
            wait_until(lambda: all(restarted.status(job_id).state == "finished" for job_id in job_ids))
            assert restarted.runs == job_ids


@pytest.mark.unit
@settings(max_examples=10, deadline=None)
@given(count=st.integers(1, 4), repeats=st.integers(1, 4), concurrent=st.booleans())
@example(count=1, repeats=1, concurrent=False)
def test_takeover_runs_each_adopted_submission_once(data_ref, count, repeats, concurrent):
    with TemporaryDirectory() as shared:
        jobs = [
            TrainingJob(f"job-{index}", "stub", "base", data_ref, {"fail": False}, scenario="s")
            for index in range(count)
        ]
        with closing(RecordingJobs(Path(shared), concurrent)) as original:
            for job in jobs:
                original.submit(job)
        with closing(RecordingJobs(Path(shared), concurrent)) as adopter:
            adopter.start_jobs(resume_existing=False)
            for job in jobs:
                for _ in range(repeats):
                    adopter.submit(job)
            wait_until(lambda: all(adopter.status(job.job_id).state == "finished" for job in jobs))
            assert sorted(adopter.runs) == [job.job_id for job in jobs]
            assert all(len(adopter.status(job.job_id).checkpoints) == 1 for job in jobs)
