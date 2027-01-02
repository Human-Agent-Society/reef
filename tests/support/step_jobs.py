"""A harness training component that saves one small checkpoint for each job, and the request that starts a job."""

from __future__ import annotations

from pathlib import Path
from threading import Event

from reef.core.training_jobs import SavedCheckpoint
from reef.storage.data.training_job import TrainingJob
from tests.support.harness_jobs import TEST_METHOD
from tests.support.runtime_stubs import StubTrainingComponent


class StepJobs(StubTrainingComponent):
    """A harness training component whose ``n``-th job saves one checkpoint holding ``model.txt`` = ``step <n>``. With
    ``block``, a job waits in ``submit``, on the thread of the training worker, so the job keeps running."""

    def __init__(self, artifact_dir: Path) -> None:
        super().__init__(artifact_dir, name="steps", shares_scenarios=True)
        self.block = False
        self.started = Event()
        self.resume = Event()

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        if self.block:
            self.started.set()
            assert self.resume.wait(10), "the test did not release the cycle"
        step = len(self.submitted)
        assert self.checkpoint_root is not None
        path = self.checkpoint_root / f"{job.data.data_id.replace(':', '-')}-{step}"
        path.mkdir(parents=True)
        (path / "model.txt").write_text(f"step {step}", encoding="utf-8")
        return (SavedCheckpoint(0, str(path), str(path)),)


def train_body() -> dict[str, object]:
    """A training request, which the harness trainer of a scenario without a recipe answers with one job."""
    return {"text": "train", "session": "", "artifact_id": "", "parameters": {"objective": TEST_METHOD}}
