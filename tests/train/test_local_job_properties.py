"""Drive the real local job queue through transient result failures."""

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
from reef.storage.durable_files import write_json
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
