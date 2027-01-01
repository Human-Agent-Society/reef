from __future__ import annotations

import json
import socket
from collections import deque
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from tests.recipes.tttd.served_training import SCENARIO, ServedTraining
from tests.support.polling import wait_for_value
from tests.support.round_scripts import TOKEN

from recipes.tttd.examples.tttd.harness.run_controller import (
    ReefTrainingStatusClient,
    ScenarioTrainingStatus,
    SearchHarness,
    TrainingStatusReader,
    TTTDRunController,
    TTTDRunIdentity,
    TTTDRunStateError,
    TTTDRunStateStore,
    TTTDTrainingTimeoutError,
)


class _Archive:
    def __init__(self) -> None:
        self.steps: list[int] = []

    def state_dict(self):
        return {"steps": list(self.steps)}

    def load_state_dict(self, value):
        self.steps = list(value["steps"])

    @property
    def candidates(self):
        return tuple(SimpleNamespace(reward=float(step + 1)) for step in self.steps)


class _Harness(SearchHarness):
    def __init__(self, events, rollouts_per_step=4) -> None:
        self.archive = _Archive()
        self.events = events
        self.rollouts_per_step = rollouts_per_step

    def run_step(self, step):
        self.events.append(("run", step))
        self.archive.steps.append(step)
        return tuple(f"step-{step}-rollout-{index}" for index in range(self.rollouts_per_step))


class _StatusReader(TrainingStatusReader):
    def __init__(self, statuses, events=None) -> None:
        self.statuses = deque(statuses)
        self.events = events
        self.last = None

    def scenario_status(self, scenario):
        assert scenario == "smoke"
        if self.statuses:
            self.last = self.statuses.popleft()
        if self.events is not None:
            self.events.append(("status", None if self.last is None else self.last.finished_jobs))
        return self.last


def _identity():
    return TTTDRunIdentity(
        scenario="smoke",
        model="qwen",
        recipe="tttd",
        inference_path="/v1/chat/completions",
        instruction_sha256="instruction-hash",
        groups_per_step=2,
        rollouts_per_group=2,
        max_new_tokens=64,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        enable_thinking=True,
        exploration=1.0,
        invalid_reward=0.0,
    )


def _status(finished_jobs, served_artifact_id, *, running_job_id=None, failed_job_error=None):
    return ScenarioTrainingStatus(
        finished_jobs, running_job_id, served_artifact_id, job_data_ready=False, failed_job_error=failed_job_error
    )


@pytest.mark.integration
def test_two_by_two_smoke_waits_for_each_training_commit(tmp_path) -> None:
    events = []
    harness = _Harness(events)
    reader = _StatusReader(
        [
            _status(0, "v0"),  # initial restore check
            _status(0, "v0"),  # step 0 precondition
            _status(0, "v0", running_job_id="job-0"),  # step 0's job runs and commits its checkpoint
            _status(1, "v1"),  # step 0's job ended
            _status(1, "v1"),  # step 1 precondition
            _status(1, "v1", running_job_id="job-1"),
            _status(2, "v2"),  # step 1's job ended
        ],
        events,
    )
    store = TTTDRunStateStore(tmp_path / "state.json", _identity())
    controller = TTTDRunController(
        harness,
        reader,
        store,
        poll_interval_s=0.01,
        sleep=lambda _seconds: events.append(("sleep", None)),
        emit=lambda event: events.append((event["event"], event.get("step"))),
    )

    outcome = controller.run(2)

    assert len(outcome.results) == 8
    assert (outcome.start_step, outcome.next_step, outcome.served_artifact_id) == (0, 2, "v2")
    assert events.index(("tttd_step_committed", 0)) < events.index(("run", 1))
    assert store.load()["phase"] == "committed"
    assert store.load()["archive"] == {"steps": [0, 1]}


@pytest.mark.integration
def test_pending_archive_finishes_recovered_training_before_resuming(tmp_path) -> None:
    store = TTTDRunStateStore(tmp_path / "state.json", _identity())
    store.save_pending(next_step=1, previous_served_artifact_id="v0", archive={"steps": [0]})
    harness = _Harness([])
    reader = _StatusReader([_status(0, "v0"), _status(1, "v1")])
    controller = TTTDRunController(harness, reader, store, poll_interval_s=0.01, sleep=lambda _seconds: None)

    outcome = controller.run(1)

    assert outcome.results == ()
    assert harness.archive.steps == [0]
    assert store.load()["phase"] == "committed"
    assert store.load()["served_artifact_id"] == "v1"


@pytest.mark.integration
def test_commit_waits_until_the_new_checkpoint_serves(tmp_path) -> None:
    events = []
    emitted = []
    harness = _Harness(events)
    reader = _StatusReader(
        [
            _status(0, "v0"),  # initial restore check
            _status(0, "v0"),  # step 0 precondition
            _status(1, "v0"),  # the job ended; its checkpoint does not serve yet
            _status(1, "v1"),  # Reef activated the job's checkpoint
        ],
        events,
    )
    controller = TTTDRunController(
        harness,
        reader,
        TTTDRunStateStore(tmp_path / "state.json", _identity()),
        poll_interval_s=0.01,
        sleep=lambda _seconds: events.append(("sleep", None)),
        emit=emitted.append,
    )

    outcome = controller.run(1)

    assert outcome.served_artifact_id == "v1"
    assert ("sleep", None) in events
    assert emitted[-1] == {
        "event": "tttd_step_committed",
        "step": 0,
        "next_step": 1,
        "served_artifact_id": "v1",
        "archive_size": 1,
        "archive_best_reward": 1.0,
    }


@pytest.mark.integration
def test_resume_records_the_artifact_that_serves_now(tmp_path) -> None:
    store = TTTDRunStateStore(tmp_path / "state.json", _identity())
    store.save_committed(next_step=1, served_artifact_id="v1", archive={"steps": [0]})
    events = []
    controller = TTTDRunController(
        _Harness(events),
        _StatusReader([_status(1, "activated-v1")]),
        store,
        poll_interval_s=0.01,
        sleep=lambda _seconds: None,
        emit=events.append,
    )

    outcome = controller.run(1)

    assert outcome.results == ()
    assert outcome.served_artifact_id == "activated-v1"
    assert store.load()["served_artifact_id"] == "activated-v1"
    assert events == [
        {
            "event": "tttd_served_artifact_id_rebound",
            "step": 1,
            "previous_served_artifact_id": "v1",
            "served_artifact_id": "activated-v1",
        }
    ]


@pytest.mark.property
def test_reopening_state_refuses_a_changed_identity_or_unknown_format(tmp_path) -> None:
    store = TTTDRunStateStore(tmp_path / "state.json", _identity())
    for phase in ("pending", "committed"):
        if phase == "pending":
            store.save_pending(next_step=1, previous_served_artifact_id="v0", archive={"steps": [0]})
        else:
            store.save_committed(next_step=1, served_artifact_id="v1", archive={"steps": [0]})
        saved = json.loads(store.path.read_text(encoding="utf-8"))
        assert TTTDRunStateStore(store.path, _identity()).load() == saved
        for field in saved["identity"]:
            altered = dict(saved["identity"])
            del altered[field]
            store.path.write_text(json.dumps({**saved, "identity": altered}), encoding="utf-8")
            with pytest.raises(TTTDRunStateError, match="identity does not match"):
                TTTDRunStateStore(store.path, _identity()).load()
        for version in (1, saved["format_version"] + 1):
            state = {**saved, "format_version": version}
            if phase == "committed" and version == 1:
                state["runtime_load_id"] = state.pop("served_artifact_id")
            store.path.write_text(json.dumps(state), encoding="utf-8")
            with pytest.raises(TTTDRunStateError, match="unsupported TTTD state format"):
                store.load()


@pytest.mark.property
def test_restart_refuses_newer_or_failed_training_without_advancing_the_archive(tmp_path) -> None:
    for step in range(1, 5):
        archive = {"steps": list(range(step))}
        for pending in (True, False):
            store = TTTDRunStateStore(tmp_path / "state.json", _identity())
            if pending:
                store.save_pending(next_step=step, previous_served_artifact_id=f"v{step-1}", archive=archive)
            else:
                store.save_committed(next_step=step, served_artifact_id=f"v{step}", archive=archive)
            before = store.path.read_bytes()
            for gap in (0, 1, 2):
                error = "RuntimeError: out of memory" if gap == 0 else None
                status = _status(step + gap, f"v{step + gap}", failed_job_error=error)
                events = []
                controller = TTTDRunController(
                    _Harness(events), _StatusReader([status]), store, poll_interval_s=0.01, sleep=lambda _seconds: None
                )
                reason = f"step {step - 1} failed: {error}" if error else "beyond PUCT step"
                with pytest.raises(TTTDRunStateError, match=reason):
                    controller.run(step + 1)
                assert events == []
                assert store.path.read_bytes() == before


@pytest.mark.integration
def test_the_status_client_follows_the_jobs_of_a_scenario(training: ServedTraining) -> None:
    client = ReefTrainingStatusClient(training.url + "/", token=TOKEN)

    def read() -> ScenarioTrainingStatus:
        status = client.scenario_status(SCENARIO)
        assert status is not None
        return status

    def wait_for(condition: Callable[[ScenarioTrainingStatus], bool]) -> ScenarioTrainingStatus:
        return wait_for_value(lambda: status if condition(status := read()) else None, interval_seconds=0.05)

    assert client.scenario_status("unknown") is None
    with pytest.raises(RuntimeError, match="401"):
        ReefTrainingStatusClient(training.url, token="other").scenario_status(SCENARIO)
    # Before the first job.
    first = read()
    assert (first.finished_jobs, first.running_job_id) == (0, None)
    assert first.served_artifact_id
    # The job of step 0 runs, and its checkpoint serves after it.
    training.report_step(0)
    running = wait_for(lambda status: status.running_job_id is not None)
    assert (running.finished_jobs, running.running_job_id) == (0, training.component.running_job().job_id)
    training.component.finish({}, {})
    finished = wait_for(
        lambda status: status.finished_jobs == 1 and status.served_artifact_id != first.served_artifact_id
    )
    assert (finished.running_job_id, finished.failed_job_error) == (None, None)
    assert finished.served_artifact_id
    # The job of step 1 fails.
    training.report_step(1)
    wait_for(lambda status: status.running_job_id is not None)
    training.component.fail("RuntimeError: out of memory")
    # The status is read without a lock: for a moment it can count the job without its error.
    failed = wait_for(lambda status: status.failed_job_error is not None)
    assert (failed.finished_jobs, failed.failed_job_error) == (2, "RuntimeError: out of memory")
    assert failed.served_artifact_id == finished.served_artifact_id


@pytest.mark.integration
def test_a_status_that_does_not_come_in_time_is_not_an_error() -> None:
    """Reef may hold the status back while an engine starts: the controller asks again until its own timeout."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        client = ReefTrainingStatusClient(f"http://127.0.0.1:{silent.getsockname()[1]}", timeout_s=0.1)
        assert client.scenario_status(SCENARIO) is None


@pytest.mark.integration
def test_controller_training_deadline_is_not_a_builtin_timeout(tmp_path, monkeypatch) -> None:
    store = TTTDRunStateStore(tmp_path / "state.json", _identity())
    store.save_pending(next_step=1, previous_served_artifact_id="v0", archive={"steps": [0]})
    controller = TTTDRunController(
        _Harness([]),
        _StatusReader([_status(0, "v0")]),
        store,
        train_timeout_s=1,
        poll_interval_s=0.01,
        sleep=lambda _seconds: None,
    )
    monotonic = iter([0.0, 0.0, 2.0])
    monkeypatch.setattr(
        "recipes.tttd.examples.tttd.harness.run_controller.time.monotonic",
        lambda: next(monotonic),
    )

    with pytest.raises(TTTDTrainingTimeoutError, match="did not restore step 1 after 1s") as raised:
        controller.run(1)

    assert not isinstance(raised.value, TimeoutError)
