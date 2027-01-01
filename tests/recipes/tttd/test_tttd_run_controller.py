from __future__ import annotations

import json
import socket
from collections import deque
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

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
from tests.recipes.tttd.served_training import SCENARIO, ServedTraining
from tests.support.polling import wait_for_value
from tests.support.round_scripts import TOKEN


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


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=5))
@example([(1, 0), (1, 0)])
@example([(0, 1)])
def test_every_checkpoint_must_serve_before_the_next_step_and_restart_skips_committed_work(delays):
    statuses = [_status(0, "v0")]
    for step, (running, activating) in enumerate(delays):
        statuses.append(_status(step, f"v{step}"))
        statuses.extend([_status(step, f"v{step}", running_job_id=f"job-{step}")] * running)
        statuses.extend([_status(step + 1, f"v{step}")] * activating)
        statuses.append(_status(step + 1, f"v{step + 1}"))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "state.json"
        events = []
        committed = []

        def emit(event):
            if event["event"] == "tttd_step_committed":
                events.append(("commit", event["step"]))
                committed.append(event)

        events_reader = _StatusReader(statuses, events)
        store = TTTDRunStateStore(path, _identity())
        controller = TTTDRunController(
            _Harness(events),
            events_reader,
            store,
            poll_interval_s=0.01,
            sleep=lambda seconds: events.append(("sleep", None)),
            emit=emit,
        )
        count = len(delays)
        result = controller.run(count)
        assert (result.start_step, result.next_step, result.served_artifact_id) == (0, count, f"v{count}")
        assert result.results == tuple(f"step-{step}-rollout-{i}" for step in range(count) for i in range(4))
        assert [(kind, n) for kind, n in events if kind in ("run", "commit")] == [
            (kind, n) for n in range(count) for kind in ("run", "commit")
        ]
        assert not events_reader.statuses
        assert events.count(("sleep", None)) == sum(a + b for a, b in delays)
        assert committed == [
            {
                "event": "tttd_step_committed",
                "step": i,
                "next_step": i + 1,
                "served_artifact_id": f"v{i + 1}",
                "archive_size": i + 1,
                "archive_best_reward": float(i + 1),
            }
            for i in range(count)
        ]
        reopened = TTTDRunStateStore(path, _identity())
        assert reopened.load()["phase"] == "committed" and reopened.load()["archive"] == {"steps": list(range(count))}
        harness = _Harness([])
        resumed = TTTDRunController(harness, _StatusReader([_status(count, f"v{count}")]), reopened).run(count)
        assert resumed.results == () and harness.archive.steps == list(range(count))


@pytest.mark.integration
def test_pending_archive_recovers_and_rebinds_the_next_activated_version_without_retraining(tmp_path) -> None:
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

    events = []
    controller = TTTDRunController(
        _Harness(events),
        _StatusReader([_status(1, "activated-v1")]),
        TTTDRunStateStore(tmp_path / "state.json", _identity()),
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
    assert store.load()["archive"] == {"steps": [0]}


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
                store.save_pending(next_step=step, previous_served_artifact_id=f"v{step - 1}", archive=archive)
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
def test_two_network_timeouts_do_not_prevent_reading_a_live_scenario(training: ServedTraining) -> None:
    """Reef may hold the status back while an engine starts: the controller asks again until its own timeout."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        client = ReefTrainingStatusClient(f"http://127.0.0.1:{silent.getsockname()[1]}", timeout_s=0.1)
        assert client.scenario_status(SCENARIO) is None

        assert client.scenario_status(SCENARIO) is None
    ready = ReefTrainingStatusClient(training.url, token=TOKEN)
    status = ready.scenario_status(SCENARIO)
    assert status is not None and status.finished_jobs == 0 and status.served_artifact_id


@pytest.mark.integration
def test_a_training_timeout_preserves_the_pending_archive_for_a_clean_retry(tmp_path, monkeypatch) -> None:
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

    monkeypatch.undo()
    assert store.load()["phase"] == "pending"
    harness = _Harness([])
    recovered = TTTDRunController(harness, _StatusReader([_status(1, "v1")]), store).run(1)
    assert recovered.served_artifact_id == "v1" and recovered.results == ()
    assert harness.archive.steps == [0] and store.load()["phase"] == "committed"
