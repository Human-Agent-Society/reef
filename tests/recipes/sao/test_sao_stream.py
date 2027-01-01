"""The streaming driver of the IMO-AnswerBench example: its pacing, and what it does when training or Reef stops."""

from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "sao" / "examples" / "imo_answerbench"


class Progress:
    """The training's progress as the driver reads it: ``checks`` gives the steps of each check, or what it raises;
    the last one stays. ``waited`` holds the steps that the driver waited for."""

    def __init__(self, *checks: int | Exception) -> None:
        self.checks = list(checks)
        self.waited: list[int] = []

    def check(self) -> int:
        found = self.checks.pop(0) if len(self.checks) > 1 else self.checks[0]
        if isinstance(found, Exception):
            raise found
        return found

    def wait(self, expected: int) -> None:
        self.waited.append(expected)


@pytest.fixture
def stream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    """``stream.py`` with batches of two rollouts, on two problems whose answer is 4."""
    problems = tmp_path / "problems.jsonl"
    problems.write_text(
        "".join(json.dumps({"problem_idx": i, "problem": "2 + 2?", "gold": "4"}) + "\n" for i in (0, 1))
    )
    for name, value in {
        "REEF_TOKEN": "token",
        "SAO_PROBLEMS": str(problems),
        "SAO_BATCH": "2",
        "SAO_BUDGET": "6",
        "SAO_IN_FLIGHT": "1",
        "SAO_AHEAD": "0",
        "SAO_STALL_S": "100",
        "SAO_RECORDS_PATH": str(tmp_path / "records.jsonl"),
    }.items():
        monkeypatch.setenv(name, value)
    for name in [name for name in sys.modules if name.split(".")[0] in ("harness", "training_state")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(EXAMPLE))
    try:
        spec = importlib.util.spec_from_file_location("sao_stream", EXAMPLE / "stream.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] in ("harness", "training_state")]:
            del sys.modules[name]


def run_driver(stream: ModuleType, monkeypatch: pytest.MonkeyPatch, progress: Progress, reasons: list[str]) -> list:
    """Run the driver; the replies end with ``reasons``, one after the other. Return the reports that it made."""
    reports: list[dict] = []

    class Client:
        def __init__(self, *_: object, **__: object) -> None: ...

        def inference_with_record(self, *_: object) -> tuple[dict, str]:
            choice = {"message": {"content": "\\boxed{4}"}, "finish_reason": reasons.pop(0)}
            return {"choices": [choice], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}, "receipt"

        def report(self, _scenario: str, payload: dict) -> None:
            reports.append(payload)

    monkeypatch.setattr(stream, "ReefClient", Client)
    monkeypatch.setattr(stream, "TrainingProgress", lambda *_, **__: progress)
    monkeypatch.setattr(stream, "serving_artifact", lambda: None)
    stream.main()
    return reports


@pytest.mark.unit
def test_the_driver_waits_only_for_the_batches_of_rollouts_that_train(stream, monkeypatch) -> None:
    progress = Progress(5)
    reports = run_driver(stream, monkeypatch, progress, ["stop", "length", "stop", "length", "stop", "stop"])
    assert len(reports) == 6
    assert progress.waited == [2]


@pytest.mark.unit
def test_a_failed_job_ends_the_driver_before_its_budget_is_spent(stream, monkeypatch) -> None:
    reasons = ["stop"] * 6
    with pytest.raises(RuntimeError, match="out of memory"):
        run_driver(stream, monkeypatch, Progress(5, 5, 5, RuntimeError("out of memory")), reasons)
    assert len(reasons) >= 4


@pytest.mark.unit
def test_the_pacer_counts_the_served_steps_itself_and_releases_a_batch_when_none_comes(stream, monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(stream, "time", SimpleNamespace(time=lambda: clock[0]))
    progress = Progress(0)
    pacer = stream.TrainerPacer(progress)
    assert pacer.has_room(1)
    assert not pacer.has_room(2)  # one batch is out: the next rollout waits for the first step
    progress.checks = [1]
    assert pacer.has_room(2)
    clock[0] = 100
    assert not pacer.has_room(4)
    clock[0] = 101  # no second step comes for STALL_S
    assert pacer.has_room(4) and pacer.credit == 2
    assert not pacer.has_room(6)  # the next batch waits as long again


class Driver:
    """The driver with a pool that runs nothing by itself, on a clock that each wait moves. ``plan`` gives what each
    rollout does, in the order of their starts: the seconds that it takes, and whether it trains or what it raises."""

    def __init__(
        self, stream: ModuleType, monkeypatch: pytest.MonkeyPatch, plan: list[tuple[float, bool | Exception]]
    ):
        self.clock = 0.0
        self.starts: list[float] = []
        self.checks: list[float] = []
        self.running: list[tuple[float, Future, bool | Exception]] = []
        self.plan = plan
        self.steps = 0
        self.fails_at: float | None = None
        for name, value in {
            "ReefClient": lambda *_, **__: None,
            "TrainingProgress": lambda *_, **__: self,
            "ThreadPoolExecutor": lambda **_: nullcontext(self),
            "time": SimpleNamespace(time=lambda: self.clock, sleep=self.sleep),
            "wait": self.wait_for_one,
        }.items():
            monkeypatch.setattr(stream, name, value)

    def submit(self, *_: object) -> Future:
        future: Future = Future()
        seconds, result = self.plan.pop(0)
        self.starts.append(self.clock)
        self.running.append((self.clock + seconds, future, result))
        return future

    def sleep(self, seconds: float) -> None:
        self.clock += seconds

    def wait_for_one(self, pending: dict, timeout: float, return_when: str) -> tuple[set, set]:
        ends = min(end for end, _, _ in self.running)
        self.clock = min(max(self.clock, ends), self.clock + timeout)
        for entry in [entry for entry in self.running if entry[0] <= self.clock]:
            self.running.remove(entry)
            _, future, result = entry
            if isinstance(result, Exception):
                future.set_exception(result)
            else:
                future.set_result({"trains": result})
        done = {future for future in pending if future.done()}
        return done, set(pending) - done

    def check(self) -> int:
        self.checks.append(self.clock)
        if self.fails_at is not None and self.clock >= self.fails_at:
            raise RuntimeError("out of memory")
        return self.steps

    def wait(self, expected: int) -> None:
        self.expected = expected


@pytest.mark.unit
def test_rollouts_in_flight_count_against_the_pace_until_they_settle(stream, monkeypatch) -> None:
    monkeypatch.setattr(stream, "IN_FLIGHT", 4)
    monkeypatch.setattr(stream, "BUDGET", 3)
    # The limit is one batch of two. The second rollout does not train, so a third may start when it ends.
    driver = Driver(stream, monkeypatch, [(50, True), (20, False), (5, True)])
    stream.main()
    assert driver.starts == [0, 0, 20]
    assert driver.expected == 1


@pytest.mark.unit
def test_a_failed_rollout_gives_its_place_back_after_the_pause(stream, monkeypatch) -> None:
    monkeypatch.setattr(stream, "IN_FLIGHT", 4)
    monkeypatch.setattr(stream, "BUDGET", 2)
    driver = Driver(stream, monkeypatch, [(5, ConnectionResetError()), (70, True), (5, True)])
    stream.main()
    assert driver.starts[:2] == [0, 0]
    assert 65 <= driver.starts[2] <= 65 + stream.PROGRESS_POLL_S


@pytest.mark.unit
def test_training_is_checked_during_the_pause_after_a_failure(stream, monkeypatch) -> None:
    driver = Driver(stream, monkeypatch, [(5, ConnectionResetError())])
    driver.fails_at = 20
    with pytest.raises(RuntimeError, match="out of memory"):
        stream.main()
    assert driver.clock <= 20 + stream.PROGRESS_POLL_S
    assert driver.starts == [0]


@pytest.mark.unit
def test_a_rollout_goes_on_when_the_read_of_the_serving_version_fails(stream, monkeypatch) -> None:
    monkeypatch.setattr(stream, "read_scenario", lambda _: None)
    assert stream.serving_artifact() is None
    # Nothing listens on Reef's port: the rollout failed, and the driver tries it again.
    assert issubclass(ConnectionRefusedError, stream.ROLLOUT_FAILURES)


def test_failed_stream_import_restores_example_modules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    original = ModuleType("harness")
    monkeypatch.setitem(sys.modules, "harness", original)
    monkeypatch.delitem(sys.modules, "training_state", raising=False)
    (tmp_path / "harness.py").write_text("")
    (tmp_path / "training_state.py").write_text("")
    (tmp_path / "stream.py").write_text("import harness, training_state\nraise RuntimeError('bad settings')\n")
    with monkeypatch.context() as patch:
        patch.setattr(sys.modules[__name__], "EXAMPLE", tmp_path)
        with pytest.raises(RuntimeError, match="bad settings"):
            next(stream.__wrapped__(patch, tmp_path))
    assert sys.modules["harness"] is original
    assert "training_state" not in sys.modules


# Fixes: d7a5e2dd7
@pytest.mark.unit
@settings(deadline=None, max_examples=16)
@given(st.sets(st.sampled_from(["harness", "harness.child", "training_state"])), st.booleans())
def test_failed_stream_setup_preserves_the_original_imports(existing: set[str], nested: bool) -> None:
    names = ("harness", "harness.child", "training_state")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as outer:
        root = Path(directory)
        (root / "harness").mkdir()
        (root / "harness/__init__.py").write_text("")
        (root / "harness/child.py").write_text("")
        (root / "training_state.py").write_text("")
        imports = "import harness.child" if nested else "import harness"
        (root / "stream.py").write_text(f"{imports}\nimport training_state\nraise RuntimeError('setup failed')\n")
        previous = {name: ModuleType(name) for name in existing}
        for name in names:
            if name in previous:
                outer.setitem(sys.modules, name, previous[name])
            else:
                outer.delitem(sys.modules, name, raising=False)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys.modules[__name__], "EXAMPLE", root)
            with pytest.raises(RuntimeError, match="setup failed"):
                next(stream.__wrapped__(patch, root))
        assert {name: sys.modules[name] for name in names if name in sys.modules} == previous
