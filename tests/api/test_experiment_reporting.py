"""A slow or failing tracker blocks no serving operation: its calls run on the report thread."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from tests.support.artifact_versions import RecordingExperimentTracker, dispatcher, train
from tests.support.component_trainers import wait_for_job_check

from tests.support.request_training import file_request
from reef.core.work.training import ExperimentRun
from reef.train.service.job_queue import scenario_jobs


class RunRecordingTracker(RecordingExperimentTracker):
    """Has one open run per scenario and training segment, as the W&B tracker does."""

    def experiment_run(self, context):
        run_id = f"{context.scenario}-segment-{context.run_segment}"
        return ExperimentRun("wandb", "reef", run_id, "team", f"https://wandb.ai/team/reef/runs/{run_id}")


def test_the_job_listing_names_the_run_that_records_each_job(tmp_path):
    tracker = RunRecordingTracker()
    value, _, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    try:
        train(value, 1)
        value.lifecycle.registry.experiment_reports.flush()
        (job,) = scenario_jobs(value.coordination.work_queue, "math")
        assert any(event.training_job_id == job["id"] for event in tracker.events)
        assert job["experiment"] == {
            "tracker": "wandb",
            "project": "reef",
            "entity": "team",
            "run_id": "math-segment-0",
            "url": "https://wandb.ai/team/reef/runs/math-segment-0",
        }
    finally:
        value.close()


def test_training_starts_and_reads_finish_while_the_tracker_blocks(tmp_path, monkeypatch):
    tracker = RecordingExperimentTracker()
    value, runtime, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    scenario = value.lifecycle.registry.get_or_create("math")
    # The creation's artifact is the scenario's root snapshot.
    base_artifact = scenario.repository.materialize(scenario.repository.start_artifact).artifact_id
    entered, release = Event(), Event()
    record_train_from = tracker.record_train_from

    def blocked(event):
        entered.set()
        release.wait(60)
        record_train_from(event)

    try:
        train(value, 1)
        monkeypatch.setattr(tracker, "record_train_from", blocked)
        trained = scenario.serving_artifact_id()
        start = value.artifacts.train_from("math", base_artifact)
        assert entered.wait(30)
        assert runtime.inference.inference_admission_status["open"]
        value.artifacts.train_from("math", trained)
        value.serving.activate("math", base_artifact)
        assert value.lifecycle.registry.get_or_create("math") is scenario
        assert tracker.starts == []
        release.set()
        value.lifecycle.registry.experiment_reports.flush()
        # The job's submission, checkpoint and end are steps 1 to 3.
        assert [event.commit_number for event in tracker.starts] == [4, 5]
        assert tracker.starts[0].start_artifacts.components == {"weights": start.artifact_id}
    finally:
        release.set()
        value.close()


@pytest.mark.parametrize("callback", ["record", "correlation_metrics"])
@pytest.mark.parametrize("failing", [False, True])
def test_local_tracker_read_locks(tmp_path, monkeypatch, callback, failing):
    """A blocked ``record`` holds up nothing. ``correlation_metrics`` runs before the commit record is written,
    under the operation lock only, so artifact reads still answer."""
    tracker = RecordingExperimentTracker()
    value, _, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    # Run the cycle explicitly; the request must not start a competing worker.
    monkeypatch.setattr(value.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    scenario = value.lifecycle.registry.get_or_create("math")
    file_request(value, "math")
    # The training service checks the job first; the cycle below then commits the job's submission.
    wait_for_job_check(scenario)
    entered, release = Event(), Event()

    def blocked(event):
        entered.set()
        release.wait(60)
        if failing:
            raise ConnectionError("tracker unavailable")
        if callback == "record":
            tracker.events.append(event)
        return {}

    monkeypatch.setattr(tracker, callback, blocked)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            operation = pool.submit(value.lifecycle.local_workers.process_step, "math")
            try:
                assert entered.wait(30)
                if callback == "record":
                    assert operation.result(timeout=30)
                    assert value.lifecycle.registry.get_or_create("math") is scenario
                else:
                    pool.submit(scenario.artifact_catalog.artifact_rows).result(timeout=30)
                    assert not operation.done()
            finally:
                release.set()
            assert operation.result(timeout=30)
        assert scenario.commit_number == 1
    finally:
        release.set()
        value.close()
