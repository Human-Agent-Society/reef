"""``driver.main`` in its own process and in the test's: exit codes, signals, failures and releases."""

from __future__ import annotations

import io
import itertools
import json
import os
import signal
import subprocess
import sys
import types
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE, RESULT_FILE
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import driver, driver_handoff
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.arguments import NO_ROLLOUT_ENGINES
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.component import scenario_save_root
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    DRIVER_FILE,
    DRIVER_LOG,
    DRIVER_REFUSAL_FILE,
    DRIVER_RESULT_FILE,
    RELEASE_FAILED_EXIT_STATUS,
    ROLE_CONFIG_FILE,
    ROLLOUT_FILE,
    UNRELEASED_DRIVER_FILE,
)
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.settings import settings_to_json
from reef.train.task_rollouts import TooManyRolloutsFailedError
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.slime_component import finished
from tests.support.slime_driver import SETTINGS, continuing_job, ended, new_service, ran, sft_job, stub_slime_parser
from tests.support.slime_driver_checks import (
    SAVING_DRIVER,
    Component,
    Runner,
    is_driver_lock_taken,
    replace_runner,
    take_request,
)
from tests.support.slime_stack import batch_for, parameters

pytestmark = pytest.mark.usefixtures("exit_calls")


class FakeDriver:
    """A driver process that runs until one of ``ends_on``: the name of a signal, or ``eof`` for the end of its input.

    It ends with the exit status ``status``. The signals in ``refused`` cannot be sent to it. ``steps`` is what
    ``stop_driver`` did with it, in order.
    """

    pid = 4242

    def __init__(self, ends_on: str, refused: tuple[str, ...] = (), status: int = 0) -> None:
        self.ends_on, self.refused, self.status = ends_on, refused, status
        self.returncode: int | None = None
        self.stdin = types.SimpleNamespace(close=self.close_input, closed=False)
        self.steps: list[str] = []

    def poll(self) -> int | None:
        if self.ends_on in self.steps:
            self.returncode = self.status
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.steps.append("wait" if timeout is None else "wait with timeout")
        if self.poll() is None:
            assert timeout is not None, "the driver never ends"
            raise subprocess.TimeoutExpired("driver", timeout)
        return self.status

    def close_input(self) -> None:
        self.stdin.closed = True
        if "eof" not in self.steps:
            self.steps.append("eof")

    def signal_group(self, process_group: int, signal_number: int) -> None:
        name = signal.Signals(signal_number).name
        if name in self.refused:
            self.steps.append(f"refused {name}")
            raise PermissionError(name)
        self.steps.append(name)


@pytest.mark.integration
@pytest.mark.parametrize("refuse_term", [False, True])
@pytest.mark.parametrize("ending", ["cooperative", "stubborn", "refused"])
def test_a_driver_stop_reaps_the_child_or_leaves_a_refused_stop_retryable(monkeypatch, ending, refuse_term):
    script = """
import signal, sys
if sys.argv[1] == "cooperative":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(15))
else:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ready", flush=True)
sys.stdin.buffer.read()
if sys.argv[1] != "cooperative":
    signal.pause()
"""
    send = os.killpg
    observed = []
    monkeypatch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 2 if ending == "cooperative" else 0.05)
    with subprocess.Popen(
        [sys.executable, "-c", script, ending], stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
    ) as child:
        assert child.stdin is not None and child.stdout is not None

        def signal_group(pid, sig):
            assert pid == child.pid
            observed.append((sig, child.stdin.closed))
            if (sig == signal.SIGTERM and refuse_term) or (sig == signal.SIGKILL and ending == "refused"):
                raise PermissionError(sig.name)
            send(pid, sig)

        monkeypatch.setattr(os, "killpg", signal_group)
        try:
            assert child.stdout.readline() == b"ready\n"
            if ending == "refused":
                with pytest.raises(PermissionError, match="SIGKILL"):
                    driver_handoff.stop_driver(child)
                assert child.poll() is None and child.stdin.closed
                assert observed == [(signal.SIGTERM, False), (signal.SIGKILL, refuse_term)]
                monkeypatch.setattr(os, "killpg", send)
            assert driver_handoff.stop_driver(child)
            assert child.stdin.closed
            assert child.returncode == (
                (0 if refuse_term else signal.SIGTERM) if ending == "cooperative" else -signal.SIGKILL
            )
            assert observed == [(signal.SIGTERM, False)] + (
                [] if ending == "cooperative" else [(signal.SIGKILL, refuse_term)]
            )
            assert not driver_handoff.stop_driver(child)
        finally:
            if child.poll() is None:
                child.kill()


@pytest.mark.property
@pytest.mark.parametrize("refusals", [0, 2])
def test_only_documented_driver_exit_codes_release_persisted_ownership(stepped, monkeypatch, refusals):
    job = sft_job(stepped)
    record = stepped.root / UNRELEASED_DRIVER_FILE
    exits = (
        (0, 1, signal.SIGTERM, RELEASE_FAILED_EXIT_STATUS, -signal.SIGKILL)
        if refusals
        else range(-signal.NSIG + 1, 256)
    )
    for status in exits:
        process = FakeDriver("release", refused=("SIGTERM", "SIGKILL"), status=status)
        stepped.driver_owner.idle_driver = driver_handoff.IdleDriver(process, process.stdin, job)
        stepped.driver_owner.release_failure = None
        record.touch()
        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", process.signal_group)
            for _ in range(refusals):
                with pytest.raises(PermissionError, match="SIGKILL"):
                    stepped.driver_owner.stop_idle_driver()
                assert process.stdin.closed and stepped.driver_owner.idle_driver.process is process
                assert stepped.driver_owner.release_failure is None and record.exists()
        process.steps.append("release")
        # All possible normal exits and all signal deaths. Only the documented success,
        # handled error and graceful shutdown exits confirm that the workers ended.
        released = status in (0, 1, signal.SIGTERM)
        for _ in range(2):
            if released:
                stepped.driver_owner.stop_idle_driver()
            else:
                with pytest.raises(RuntimeError, match=f"exit status {status};"):
                    stepped.driver_owner.stop_idle_driver()
            assert stepped.driver_owner.idle_driver is None and process.stdin.closed
            assert record.exists() is not released, status


@pytest.mark.property
@hypothesis_settings(max_examples=24, deadline=None)
@given(
    status=st.one_of(
        st.sampled_from([1, signal.SIGTERM, -signal.SIGKILL, RELEASE_FAILED_EXIT_STATUS]),
        st.integers(1 - signal.NSIG, 255).filter(bool),
    ),
    has_pipe=st.booleans(),
    saved=st.sampled_from(["none", "result", "error", "both"]),
    steps=st.integers(0, 100_000),
)
@example(-signal.SIGKILL, True, "result", 0)
@example(-signal.SIGKILL, True, "none", 0)
@example(-signal.SIGKILL, False, "none", 0)
@example(-signal.SIGKILL, False, "result", 0)
@example(3, False, "none", 0)
@example(1, True, "none", 0)
@example(1, False, "none", 0)
@example(15, False, "none", 0)
@example(1, True, "both", 2)
def test_failure_metrics_and_ownership_are_independent_of_the_request_pipe(status, has_pipe, saved, steps):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        component = new_service()
        try:
            process = FakeDriver("nothing")
            process.returncode = status
            if not has_pipe:
                process.stdin = None
            save_root = scenario_save_root(component.root, "s")
            directory = component.job_directory("job-0")
            save_root.mkdir(parents=True)
            directory.mkdir()
            (directory / DRIVER_LOG).write_text("out of memory")
            if saved in ("result", "both"):
                write_json(directory / DRIVER_RESULT_FILE, {"metrics": {"trained_steps": steps}})
            if saved in ("error", "both"):
                write_json(directory / DRIVER_ERROR_FILE, {"metrics": {"trained_steps": steps + 1}})
            failure = RuntimeError if saved == "none" else JobFailedWithMetricsError
            with pytest.raises(failure, match=f"exited with {status}; the end of {DRIVER_LOG}:\nout of memory") as exc:
                component.driver_owner.driver_metrics(process, sft_job(component), directory)
            if saved != "none":
                # Failure metrics take precedence over a previously flushed successful result.
                assert exc.value.metrics == {"trained_steps": steps + int(saved in ("error", "both"))}
            assert component.driver_owner.idle_driver is None
            assert process.stdin is None or process.stdin.closed
            if status in (1, signal.SIGTERM):
                component.archive_scenario("s")
                assert not save_root.exists()
            else:
                message = f"driver of job job-0 did not confirm the release of its workers (exit status {status};"
                refused = ran(component, sft_job(component, "job-1"))
                assert refused.state == "failed" and message in refused.error
                with pytest.raises(RuntimeError, match="driver of job job-0 did not confirm the release"):
                    component.archive_scenario("s")
                assert save_root.is_dir() and not (component.root / "driver-events").exists()
        finally:
            component.driver_owner.release_failure = None
            component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    waiting=st.sampled_from(["job", "archive"]),
    requests=st.lists(st.sampled_from(["other", "none", "waiting"]), min_size=1, max_size=8),
)
@example("job", ["none", "other"])
@example("archive", ["none", "other"])
@example("archive", ["waiting", "none", "other", "waiting"])
def test_handover_retries_a_refused_stop_only_while_a_relevant_service_waits(waiting, requests):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        component = new_service()
        process = FakeDriver("release", refused=("SIGTERM", "SIGKILL"))
        patch.setattr(os, "killpg", process.signal_group)
        component.driver_owner.idle_driver = driver_handoff.IdleDriver(process, process.stdin, sft_job(component))
        try:
            for index, request in enumerate([*requests, "waiting"]):
                before = len(process.steps)
                descriptor = None
                if request == "waiting" and waiting == "job":
                    descriptor = take_request(component)
                elif request != "none":
                    scenario = "s" if request == "waiting" else "other"
                    descriptor = driver_handoff.locked_file(
                        driver_handoff.scenario_lock_file(component.root, scenario)
                    )
                try:
                    component.driver_owner.hand_over_idle_driver()
                    assert (
                        component.driver_owner.idle_driver.process is process
                        and component.driver_owner.release_failure is None
                    )
                    if request == "waiting":
                        assert "refused SIGKILL" in process.steps[before:]
                    else:
                        assert len(process.steps) == before
                    if index == len(requests):
                        process.steps.append("release")
                        component.driver_owner.hand_over_idle_driver()
                        assert (
                            component.driver_owner.idle_driver is None
                            and component.driver_owner.release_failure is None
                        )
                finally:
                    if descriptor is not None:
                        os.close(descriptor)
        finally:
            process.steps.append("release")
            component.close()


def job_directory(root: Path, data: JobData, rollout: bool) -> Path:
    directory = root / "reef-jobs" / "job-0"
    start = root / "reef-starts" / "base"
    start.mkdir(parents=True)
    SlimeStart(None, None, {}, None).write(start)
    job_parameters = {
        **parameters("sft"),
        **({"harbor": {}} if rollout else {}),
    }
    # The job file that LocalJobComponent.submit writes: the job data reference with its local path and its tasks'.
    ref = job_data_ref(data)
    write_json(
        directory / JOB_FILE,
        {
            "scenario": "s",
            "start": str(start),
            "data": {**ref.to_dict(), "path": str(ref.path), "task_paths": [str(path) for path in ref.task_paths]},
            "parameters": job_parameters,
        },
    )
    write_json(directory / DRIVER_FILE, settings_to_json(SETTINGS))
    return directory


@pytest.mark.property
def test_only_trajectory_jobs_without_an_existing_session_drop_the_rollout_engines(tmp_path, monkeypatch, exit_calls):
    for kind, session, role_config in itertools.product(
        ("trajectory", "task", "dataset"), (False, True), (False, True)
    ):
        root = tmp_path / f"{kind}-{session}-{role_config}"
        (root / "add").mkdir(parents=True)
        calls: dict[str, Any] = {}
        replace_runner(monkeypatch, lambda settings, serving, calls=calls: Runner(settings, calls, serving))
        data = JobData("tasks", (TaskSample(root / "add"),)) if kind == "task" else batch_for(0)
        directory = job_directory(root, data, kind == "task")
        if kind == "dataset":
            submitted = read_json(directory / JOB_FILE)
            submitted["parameters"] = {"objective": "slime_dataset", "dataset": {"path": "prompts.jsonl"}}
            write_json(directory / JOB_FILE, submitted)
        if session:
            write_json(root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
        arguments = SETTINGS.arguments
        if role_config:
            role = directory / ROLE_CONFIG_FILE
            role.write_text("actor: {}")
            arguments = (*arguments, f"--megatron-config-path={role}")
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        driver.main([str(directory)])
        serving = kind != "trajectory" or session
        assert calls["serving"] is serving
        assert calls["settings"].arguments == (arguments if serving else (*arguments, NO_ROLLOUT_ENGINES))
        assert not exit_calls and not (root / UNRELEASED_DRIVER_FILE).exists()
        assert calls["job"].job_id == "job-0" and calls["closed"]
        metrics = json.loads((directory / DRIVER_RESULT_FILE).read_text())["metrics"]
        assert metrics["train/loss"] == 0.25 and metrics["driver_uptime_s"] >= 0.0
        assert set(metrics) == {"train/loss", "driver_uptime_s"}


@pytest.mark.property
@hypothesis_settings(deadline=None, max_examples=16)
@given(steps=st.lists(st.integers(1, 10**5), max_size=5, unique=True), during_start=st.booleans())
@example([], True)
@example([], False)
@example([2], False)
@example([2, 5, 9], True)
def test_failures_before_training_restore_exactly_the_last_saved_step(steps, during_start):
    calls = {}

    class Failing(Runner):
        def run(self, job, directory):
            raise RuntimeError("the workers died")

    def start(workers, settings, job, directory, *, serving):
        if during_start:
            raise RuntimeError("no GPUs")
        workers.is_released = False
        workers.runner = Failing(settings, calls, serving)
        return workers.runner

    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setattr(slime_runner.SlimeWorkers, "start", start)
        directory = job_directory(Path(root), batch_for(0), False)
        if steps:
            checkpoints = [
                {"step": i, "path": f"start-{i}", "artifact_path": f"start-{i}", "metrics": {}} for i in sorted(steps)
            ]
            write_json(directory / CHECKPOINTS_FILE, {"checkpoints": checkpoints})
        with pytest.raises(RuntimeError, match="no GPUs" if during_start else "the workers died"):
            driver.main([str(directory)])
        assert bool(calls.get("closed")) is not during_start
        assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": max(steps, default=0)}}
        assert not (directory / DRIVER_RESULT_FILE).exists()
        assert not (directory / DRIVER_REFUSAL_FILE).exists()
        assert not (Path(root) / UNRELEASED_DRIVER_FILE).exists()


@pytest.mark.property
@pytest.mark.parametrize("stage", ["start", "job", "refusal", "end of input"])
def test_release_and_sync_must_both_finish_before_clearing_the_exit_guard(tmp_path, exit_calls, capsys, stage):
    for fault in ("none", "close", "interrupted close", "sync"):
        check_exit_guard(tmp_path / fault, exit_calls, capsys, stage, fault)


def check_exit_guard(root, exit_calls, capsys, stage, fault):
    directory = job_directory(root, batch_for(0), False)
    record = root / UNRELEASED_DRIVER_FILE
    events = []
    exit_calls.clear()

    class Workers(Runner):
        def run(self, job, directory):
            if stage == "job":
                raise RuntimeError("training failed")
            if stage == "refusal":
                raise TooManyRolloutsFailedError("rollout refused", {"failed_rollouts": 2})
            return super().run(job, directory)

        def close(self):
            assert read_json(record) == {"job": "job-0"}
            events.append("close")
            if fault == "interrupted close":
                raise SystemExit("the workers did not end")
            if fault == "close":
                raise RuntimeError("the workers did not end")

    def start(workers, settings, job, directory, *, serving):
        workers.is_released = False
        if stage == "start":
            workers.resources = Workers(settings, {})
            raise RuntimeError("start failed")
        workers.runner = Workers(settings, {})
        return workers.runner

    def sync(path):
        assert path == root and not record.exists()
        assert exit_calls == [(os._exit, RELEASE_FAILED_EXIT_STATUS)]
        events.append("sync")
        if fault == "sync":
            raise OSError("the disk failed")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(slime_runner.SlimeWorkers, "start", start)
        patch.setattr(driver, "fsync_dir", sync)
        patch.setattr(sys, "stdin", io.StringIO(""))
        arguments = [str(directory)]
        if fault in ("interrupted close", "close"):
            with pytest.raises(SystemExit) as exited:
                driver.main(arguments)
            assert exited.value.code == RELEASE_FAILED_EXIT_STATUS
            assert "the workers did not end" in capsys.readouterr().err
        elif fault == "sync":
            with pytest.raises(OSError, match="the disk failed"):
                driver.main(arguments)
        elif stage == "end of input":
            driver.main(arguments)
        elif stage == "refusal":
            with pytest.raises(TooManyRolloutsFailedError, match="rollout refused"):
                driver.main(arguments)
        else:
            with pytest.raises(RuntimeError, match="start failed" if stage == "start" else "training failed"):
                driver.main(arguments)

    unreleased = fault in ("close", "interrupted close")
    assert events == (["close"] if unreleased else ["close", "sync"])
    assert record.exists() is unreleased
    assert exit_calls == ([] if fault == "none" else [(os._exit, RELEASE_FAILED_EXIT_STATUS)])
    assert (directory / DRIVER_RESULT_FILE).exists() is (stage == "end of input")
    if stage == "refusal":
        message = "rollout refused"
        if fault == "close":
            message += "; then closing the Slime runner failed: the workers did not end"
        assert read_json(directory / DRIVER_REFUSAL_FILE) == {
            "metrics": {"trained_steps": 0, "failed_rollouts": 2},
            "error": message,
        }
        assert not (directory / DRIVER_ERROR_FILE).exists()
    elif stage != "end of input":
        assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 0}}


@pytest.mark.property
def test_only_an_interrupted_gpu_reservation_leaves_persisted_ownership(tmp_path, capsys, exit_calls):
    for step, cause in itertools.product(("connection to Ray", "reservation of the GPUs"), ("signal", "error")):
        with pytest.MonkeyPatch.context() as patch:
            exit_calls.clear()
            check_interrupted_reservation(tmp_path / f"{step}-{cause}", patch, capsys, exit_calls, step, cause)


def check_interrupted_reservation(tmp_path, monkeypatch, capsys, exit_calls, step, cause):
    events: list[str] = []

    def reach(event: str) -> None:
        events.append(event)
        if event == step:
            if cause == "error":
                raise RuntimeError("an actor on the reserved GPUs died")
            signal.raise_signal(signal.SIGTERM)

    placement = types.ModuleType("slime.ray.placement_group")
    placement.create_placement_groups = lambda args: reach("reservation of the GPUs")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, placement.__name__, placement)
    monkeypatch.setattr("ray.is_initialized", lambda: False)
    monkeypatch.setattr("ray.init", lambda **options: reach("connection to Ray"))
    monkeypatch.setattr("ray.nodes", list)
    monkeypatch.setattr("ray.shutdown", lambda: reach("disconnection"))
    # What the real start of the workers gets from Slime's parser and the checkpoints.
    monkeypatch.setattr(slime_runner, "job_slime_arguments", lambda *job: (Namespace(rollout_num_gpus=0), None, None))
    storage = types.SimpleNamespace(megatron_root=tmp_path / "megatron", read_pending_intent=lambda: None)
    monkeypatch.setattr(slime_runner, "prepare_checkpoint_storage", lambda args, retention, **_kwargs: storage)
    monkeypatch.setattr(slime_runner, "load_start_checkpoint", lambda args, rollout_id, load_optimizer_state: None)

    directory = job_directory(tmp_path, batch_for(0), False)
    is_unconfirmed = step == "reservation of the GPUs"
    if cause == "error" and not is_unconfirmed:
        with pytest.raises(RuntimeError, match="an actor on the reserved GPUs died"):
            driver.main([str(directory)])
    else:
        with pytest.raises(SystemExit) as exited:
            driver.main([str(directory)])
        assert exited.value.code == (RELEASE_FAILED_EXIT_STATUS if is_unconfirmed else signal.SIGTERM)
    assert events == ["connection to Ray"] + ([step] if is_unconfirmed else []) + ["disconnection"]
    assert read_json(tmp_path / UNRELEASED_DRIVER_FILE) == ({"job": "job-0"} if is_unconfirmed else None)
    assert not (directory / DRIVER_RESULT_FILE).exists()
    assert (directory / DRIVER_ERROR_FILE).exists() is (cause == "error")
    assert exit_calls == ([(os._exit, RELEASE_FAILED_EXIT_STATUS)] if is_unconfirmed else [])
    log = capsys.readouterr().err
    assert ("returned no placement group" in log) is is_unconfirmed
    # The log also has the error that ended the start.
    assert ("an actor on the reserved GPUs died" in log) is (cause == "error" and is_unconfirmed)


@pytest.mark.property
def test_repeated_signals_cannot_confirm_a_failed_release(tmp_path, exit_calls):
    for status, moment in itertools.product(
        (None, signal.SIGTERM, 1), ("before the handler changes", "while the error is logged")
    ):
        with pytest.MonkeyPatch.context() as patch:
            exit_calls.clear()
            check_failure_handler(tmp_path / f"{status}-{moment}", patch, exit_calls, status, moment)


def check_failure_handler(tmp_path, monkeypatch, exit_calls, status, moment):
    previous, set_handler = signal.getsignal(signal.SIGTERM), signal.signal
    events: list[str] = []

    def send() -> None:
        events.append("signal")
        for _ in range(3):
            signal.raise_signal(signal.SIGTERM)

    def send_then_set(signum, handler):
        # Python runs the old handler for a signal that arrived just before the change.
        monkeypatch.setattr(signal, "signal", set_handler)
        send()
        return set_handler(signum, handler)

    class Unreleased:
        def close(self):
            events.append("release")
            raise RuntimeError("the workers did not end")

    def start(workers, settings, job, directory, *, serving):
        workers.is_released, workers.resources = False, Unreleased()
        if status is not None:
            set_handler(signal.SIGTERM, lambda signum, frame: sys.exit(status))
        if moment == "before the handler changes":
            monkeypatch.setattr(signal, "signal", send_then_set)
        else:
            monkeypatch.setattr("traceback.print_exc", send)
        raise RuntimeError("the workers did not start")

    monkeypatch.setattr(slime_runner.SlimeWorkers, "start", start)
    try:
        with pytest.raises(SystemExit) as exited:
            driver.main([str(job_directory(tmp_path, batch_for(0), False))])
    finally:
        set_handler(signal.SIGTERM, previous)
    assert exited.value.code == RELEASE_FAILED_EXIT_STATUS
    # The signal prevented no attempt of the release.
    assert events == (["signal", "release"] if moment == "before the handler changes" else ["release", "signal"])

    assert read_json(tmp_path / UNRELEASED_DRIVER_FILE) == {"job": "job-0"}
    assert exit_calls == [(os._exit, RELEASE_FAILED_EXIT_STATUS)]


@pytest.mark.property
@pytest.mark.parametrize("ray_status", [None, signal.SIGTERM, 1], ids=["reef", "ray-term", "ray-error"])
def test_each_interruptible_exit_confirms_release_only_after_durable_removal(tmp_path, exit_calls, ray_status):
    # Vary the interrupted line as well as the handler that can see a second signal.
    endings = {
        "end of input": 0,
        "failed job": 1,
        "signal during the job": signal.SIGTERM,
        "failed start": 1,
        "signal during the start": signal.SIGTERM,
        "failed release of a failed start": RELEASE_FAILED_EXIT_STATUS,
        "signal before the driver gets the runner": signal.SIGTERM,
        "signal as the driver handles a failed start": 1,
    }
    for ending, status in endings.items():
        with pytest.MonkeyPatch.context() as patch:
            check_interrupted_exit(tmp_path / ending, patch, exit_calls, ending, status, ray_status)


def check_interrupted_exit(tmp_path, monkeypatch, exit_calls, ending, status, ray_status):
    events: list[str] = []
    set_handler = signal.signal
    record = tmp_path / UNRELEASED_DRIVER_FILE
    real_sync = driver.fsync_dir

    def sync(root):
        assert root == tmp_path and not record.exists()
        assert events.count("release") == 1
        assert exit_calls == [(os._exit, RELEASE_FAILED_EXIT_STATUS)]
        real_sync(root)
        events.append("synced")

    monkeypatch.setattr(driver, "fsync_dir", sync)

    def send_then_set(signum, new_handler):
        # Python runs the old handler for a signal that arrived just before the change.
        monkeypatch.setattr(signal, "signal", set_handler)
        signal.raise_signal(signal.SIGTERM)
        return set_handler(signum, new_handler)

    class EndingRunner(Runner):
        def run(self, job, directory):
            if ending == "failed job":
                raise RuntimeError("the workers died")
            if ending == "signal during the job":
                signal.raise_signal(signal.SIGTERM)
            return {}

        def close(self):
            events.append("release")

    class Resources:
        """What the start took before its runner."""

        def close(self):
            if ending == "failed release of a failed start":
                raise RuntimeError("the workers did not end")
            events.append("release")

    def start(workers, settings, job, directory, *, serving):
        assert read_json(record) == {"job": job.job_id}
        events.append("start")
        workers.is_released, workers.resources = False, Resources()
        if ray_status is not None:
            signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(ray_status))
        if ending == "signal as the driver handles a failed start":
            monkeypatch.setattr(signal, "signal", send_then_set)
            raise RuntimeError("the workers did not start")
        if ending in ("failed start", "failed release of a failed start"):
            raise RuntimeError("the workers did not start")
        if ending == "signal during the start":
            signal.raise_signal(signal.SIGTERM)
        workers.runner = EndingRunner(settings, {})
        if ending == "signal before the driver gets the runner":
            signal.raise_signal(signal.SIGTERM)
        return workers.runner

    def send_at_line(frame, event, argument):
        """Send SIGTERM before the line number ``line`` of those that ``driver.main`` runs after the start."""
        if frame.f_code is not driver.main.__code__:
            return None
        if event == "line" and "start" in events:
            events.append("line")
            if events.count("line") == line:
                events.append("signal")
                signal.raise_signal(signal.SIGTERM)
        return send_at_line

    monkeypatch.setattr(slime_runner.SlimeWorkers, "start", start)
    can_release = ending != "failed release of a failed start"
    # Only Ray's handler raises at a second signal, which can then prevent the release.
    can_prevent = ending == "signal as the driver handles a failed start" and ray_status is not None
    prevented: list[int] = []
    directory = job_directory(tmp_path, batch_for(0), False)
    handler, trace = signal.getsignal(signal.SIGTERM), sys.gettrace()
    try:
        for line in itertools.count(1):
            events.clear()
            for file in (DRIVER_ERROR_FILE, DRIVER_RESULT_FILE):
                (directory / file).unlink(missing_ok=True)
            exit_calls.clear()
            monkeypatch.setattr(sys, "stdin", io.StringIO(""))
            sys.settrace(send_at_line)
            try:
                driver.main([str(directory)])
                exited = 0
            except SystemExit as exc:
                exited = exc.code
            except RuntimeError:
                # The exit status of Python after an error.
                exited = 1
            finally:
                sys.settrace(trace)
            if exit_calls:
                # This call ends the process, whatever its status was.
                [(function, exited)] = exit_calls
                assert function is os._exit
            released = events.count("release")
            if can_prevent and released == 0:
                prevented.append(line)
            else:
                assert released == int(can_release), f"line {line} exits with {exited}"
            # A signal at no line prevents a true report of the release.
            assert (exited != RELEASE_FAILED_EXIT_STATUS) is (released == 1), f"line {line} exits with {exited}"
            assert record.exists() is (released == 0), (line, events)
            assert events.count("synced") == released, (line, events)
            if "signal" not in events:
                # The driver ended before this line, so no signal changed its status.
                assert (directory / DRIVER_RESULT_FILE).exists() is (ending == "end of input")
                break
    finally:
        set_handler(signal.SIGTERM, handler)
    assert bool(prevented) is can_prevent
    if ending.startswith("signal") and ending != "signal during the job" and ray_status is not None:
        status = ray_status
    assert line > 5 and exited == status


@pytest.mark.integration
def test_stop_driver_handles_missing_process_group_and_closes_stdin(monkeypatch):
    # Synchronize the exit at the signal boundary so stop_driver must still wait for a real child.
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.readline()"],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as child:
        assert child.stdin is not None
        stream = child.stdin

        def exit_before_signal(pid: int, sig: int) -> None:
            assert (pid, sig) == (child.pid, signal.SIGTERM)
            assert not stream.closed
            stream.write(b"exit\n")
            stream.flush()
            raise ProcessLookupError

        monkeypatch.setattr(slime_component.os, "killpg", exit_before_signal)
        assert driver_handoff.stop_driver(child) is False
        assert child.returncode == 0 and stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("refused", [False, True])
@pytest.mark.parametrize("failed_close", [False, True])
def test_driver_failure_survives_worker_cleanup_and_service_restart(parsed, monkeypatch, refused, failed_close):
    """Run the driver's entry point in the child. Only the GPU runner is replaced."""
    component = Component(SETTINGS)
    metrics: dict[str, Any] = {"trained_steps": 1}
    message = "too many rollouts failed: 1 of 2 (50%), over the limit of 25%"
    if refused:
        metrics.update(
            rollout_rewards={"task-0": [1.0], "task-1": []},
            removed_rollouts=1,
            failed_rollouts=1,
            failed_by_cause={"harness_error": 1},
            scored_share=0.5,
        )
    component.script = f"""
from pathlib import Path
from reef.train.slime_backend import driver

class Runner:
    def run(self, job, directory):
        if {refused}:
            raise driver.TooManyRolloutsFailedError({message!r}, {metrics!r})
        driver.write_json(directory / driver.DRIVER_ERROR_FILE, {{"metrics": {metrics!r}}})
        raise RuntimeError("boom after step 1")

    def close(self):
        Path("closed").touch(exist_ok=False)
        if {failed_close}:
            raise RuntimeError("the GPUs stayed held")

def start(workers, settings, job, directory, *, serving):
    workers.is_released = False
    workers.runner = Runner()
    return workers.runner

driver.SlimeWorkers.start = start
driver.main()
"""
    directory = component.job_directory("job-0")
    try:
        status = ran(component, sft_job(component))
        assert status.state == "failed", status.error
        assert status.metrics == metrics, status.error
        assert (directory / "closed").exists()
        assert not (directory / DRIVER_RESULT_FILE).exists()
        assert (component.root / UNRELEASED_DRIVER_FILE).exists() is failed_close
        assert (component.driver_owner.release_failure is not None) is failed_close
        if failed_close:
            assert f"exit status {RELEASE_FAILED_EXIT_STATUS};" in component.driver_owner.release_failure
        log = (directory / DRIVER_LOG).read_text()
        assert ("the GPUs stayed held" in log) is failed_close
        if refused:
            if failed_close:
                message += "; then closing the Slime runner failed: the GPUs stayed held"
            assert read_json(directory / DRIVER_REFUSAL_FILE) == {"error": message, "metrics": metrics}
            assert status.error == f"TooManyRolloutsFailedError: {message}"
        else:
            assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": metrics}
            code = RELEASE_FAILED_EXIT_STATUS if failed_close else 1
            assert status.error.startswith(f"JobFailedWithMetricsError: the Slime driver exited with {code};")
            assert "boom after step 1" in status.error
    finally:
        component.driver_owner.release_failure = None
        component.close()

    if refused and not failed_close:
        # Reproduce a service crash between the driver's refusal and local publication.
        (directory / RESULT_FILE).unlink()
        restarted = Component(SETTINGS)
        monkeypatch.setattr(restarted, "model_of", lambda job: "org/scenario-model")

        def unavailable(model):
            raise RuntimeError(f"{model} is not on this host")

        monkeypatch.setattr(slime_component, "model_directory", unavailable)
        restarted.script = 'from pathlib import Path; Path("unexpected-driver").touch()'
        restarted.start_jobs()
        try:
            assert finished(restarted, "job-0") == status
            assert (directory / DRIVER_LOG).read_text() == log
            assert not (directory / "unexpected-driver").exists()
        finally:
            restarted.close()
    else:
        assert Component(SETTINGS).status("job-0") == status


@pytest.mark.integration
@pytest.mark.parametrize("steps", [0, 2, 10000])
def test_log_tail_and_last_metrics_survive_a_crash_after_the_result(parsed, monkeypatch, steps) -> None:
    component = Component(SETTINGS)
    monkeypatch.setattr(component, "can_keep_workers", lambda job: False)
    component.script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"(Path(sys.argv[1]) / {DRIVER_RESULT_FILE!r}).write_text(json.dumps({{'metrics': {{'trained_steps': {steps}}}}}))\n"
        "print('discarded' + 'x' * 4096)\n"
        "print('cleanup exploded')\n"
        "raise SystemExit(1)\n"
    )
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert status.error.startswith("JobFailedWithMetricsError: the Slime driver exited with 1")
        assert "cleanup exploded" in status.error
        assert "discarded" not in status.error
        assert status.metrics == {"trained_steps": steps}
        assert "discarded" in (component.job_directory("job-0") / DRIVER_LOG).read_text()
        assert not (component.job_directory("job-0") / DRIVER_ERROR_FILE).exists()
    finally:
        component.close()

    assert Component(SETTINGS).status("job-0") == status


@pytest.mark.integration
@pytest.mark.parametrize("prepared", [True, False])
def test_refusal_from_another_driver_wins_even_if_local_preparation_fails(
    parsed, caplog, monkeypatch, prepared
) -> None:
    metrics = {"failed_rollouts": 3, "trained_steps": 1}
    component = Component(SETTINGS)
    directory = component.job_directory("job-0")
    directory.mkdir(parents=True)
    expected = "job job-0 waits"
    if not prepared:

        def unavailable(job):
            raise RuntimeError("the model is not on this host")

        monkeypatch.setattr(component, "prepare_driver_files", unavailable)
        expected = "may still be training on another Slime driver"
    # The driver of an earlier component has the lock of the drivers.
    lock = driver_handoff.locked_file(component.root / DRIVER_LOCK_FILE)
    assert lock is not None
    try:
        try:
            component.start_jobs()
            component.submit(sft_job(component))
            wait_until(lambda: expected in caplog.text, message="the component did not wait")
            assert component.status("job-0").state == "running"
            assert not (directory / RESULT_FILE).exists()
            write_json(directory / DRIVER_REFUSAL_FILE, {"error": "3 of 4", "metrics": metrics})
        finally:
            os.close(lock)
        status = finished(component, "job-0")
        assert (status.state, status.error) == ("failed", "TooManyRolloutsFailedError: 3 of 4")
        assert status.metrics == metrics and not (directory / DRIVER_LOG).exists()
    finally:
        component.close()

    assert Component(SETTINGS).status("job-0") == status
    assert not is_driver_lock_taken(component.root)


@pytest.mark.integration
@pytest.mark.parametrize("barrier", [None, "refusal", "error", "rollout", "release", "result", "late cleanup"])
def test_only_an_untouched_job_can_move_from_a_dead_warm_driver_to_a_new_one(parsed, monkeypatch, barrier):
    real_read_json = slime_component.read_json

    def read_and_signal(path: Path) -> dict[str, Any] | None:
        value = real_read_json(path)
        if path.name == DRIVER_RESULT_FILE and (path.parent / DRIVER_REFUSAL_FILE).exists():
            (path.parent / "polled-after-error").touch()
        return value

    monkeypatch.setattr(driver_handoff, "read_json", read_and_signal)
    component = Component(SETTINGS)
    metrics = {"trained_steps": 0}
    payload: dict[str, Any] = {"metrics": metrics}
    error_file = DRIVER_ERROR_FILE
    exit_status = RELEASE_FAILED_EXIT_STATUS if barrier in ("release", "late cleanup") else 1
    prefix = f"JobFailedWithMetricsError: the Slime driver exited with {exit_status};"
    if barrier in ("refusal", "late cleanup"):
        metrics["failed_rollouts"] = 1 if barrier == "late cleanup" else 2
        payload["error"] = "too many rollouts failed"
        error_file = DRIVER_REFUSAL_FILE
        prefix = "TooManyRolloutsFailedError: too many rollouts failed"
        if barrier == "late cleanup":
            prefix += "; then closing the Slime runner failed: cleanup boom"
    elif barrier == "error":
        payload["error"] = "no trainable prompt groups"
        prefix = "JobFailedWithMetricsError: no trainable prompt groups"

    component.script = f"""
import json, os, sys, time
from pathlib import Path
from reef.storage.durable_files import write_json
directory = Path(sys.argv[1])
if directory.name == "job-0":
    # Save the first checkpoint exactly as the other single-job drivers do.
{indent(SAVING_DRIVER, "    ")}
    request = sys.stdin.readline()
    if not request:
        raise SystemExit(0)
    directory = directory.with_name(json.loads(request))
    (directory / "warm-pid").write_text(str(os.getpid()))
    write_json(directory / {error_file!r}, {payload!r})
    if {barrier == "late cleanup"}:
        # Wait for the parent to observe the first refusal before publishing the final error.
        for _ in range(100):
            if (directory / "polled-after-error").exists():
                break
            time.sleep(0.05)
        payload = {payload!r}
        payload["error"] += "; then closing the Slime runner failed: cleanup boom"
        write_json(directory / {error_file!r}, payload)
    if {barrier == "rollout"}:
        write_json(directory / "rollout.json", {{"rollout_id": 1, "step": 1}})
    if {barrier == "result"}:
        write_json(directory / "driver-result.json", {{"metrics": {{"trained_steps": 4}}}})
    print("continued driver failed")
    raise SystemExit({exit_status})

(directory / "fresh-ran").touch(exist_ok=False)
write_json(directory / "driver-result.json", {{"metrics": {{"pid": os.getpid(), "retried": True}}}})
"""
    component.start_jobs()
    try:
        first = ended(component, sft_job(component))
        assert first.state == "finished", first.error
        pid = component.driver_owner.idle_driver.process.pid
        second = ended(component, continuing_job(component, "job-0", "job-1"))
        directory = component.job_directory("job-1")
        assert int((directory / "warm-pid").read_text()) == pid
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert (directory / "fresh-ran").exists() is (barrier is None)
        assert (directory / ROLLOUT_FILE).exists() is (barrier == "rollout")
        assert (component.driver_owner.release_failure is not None) is (barrier in ("release", "late cleanup"))
        if barrier is None:
            assert second.state == "finished", second.error
            assert second.metrics["driver_started"] == 1
            assert second.metrics["retried"] is True and second.metrics["pid"] != pid
            assert not (directory / error_file).exists()
        else:
            assert second.state == "failed", second
            assert second.error.startswith(prefix), second.error
            assert second.metrics == metrics
            if barrier == "late cleanup":
                assert (directory / "polled-after-error").exists()
                assert not (directory / DRIVER_RESULT_FILE).exists()
                assert "job job-1 did not confirm" in component.driver_owner.release_failure
                assert second.error == prefix
                payload["error"] += "; then closing the Slime runner failed: cleanup boom"
            assert read_json(directory / error_file) == payload
            assert component.driver_owner.idle_driver is None
    finally:
        component.driver_owner.release_failure = None
        component.close()
    restarted = Component(SETTINGS)
    assert restarted.status("job-0") == first
    assert restarted.status("job-1") == second
