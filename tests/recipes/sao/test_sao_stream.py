"""The streaming driver of the IMO-AnswerBench example: its pacing, and what it does when training or Reef stops."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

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
    spec = importlib.util.spec_from_file_location("sao_stream", EXAMPLE / "stream.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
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
    clock, slept = [0.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(stream, "time", SimpleNamespace(time=lambda: clock[0], sleep=sleep))
    pacer = stream.TrainerPacer(Progress(0, 0, 1))
    pacer.wait(1)
    assert not slept
    pacer.wait(2)  # one batch is out: the next rollout waits for the first step
    assert (len(slept), pacer.credit) == (1, 0)
    pacer.wait(4)  # no second step comes for STALL_S
    assert sum(slept) > 100 and pacer.credit == 2
    held = len(slept)
    pacer.wait(6)  # the next batch waits as long again
    assert len(slept) > held + 1 and pacer.credit == 4


@pytest.mark.unit
def test_a_rollout_goes_on_when_the_read_of_the_serving_version_fails(stream, monkeypatch) -> None:
    monkeypatch.setattr(stream, "read_scenario", lambda _: None)
    assert stream.serving_artifact() is None
    # Nothing listens on Reef's port: the rollout failed, and the driver tries it again.
    assert issubclass(ConnectionRefusedError, stream.ROLLOUT_FAILURES)
