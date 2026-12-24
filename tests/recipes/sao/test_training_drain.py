"""What the drivers of the IMO-AnswerBench example read before they go on: the trained versions that served.

A wait must fail, rather than report success, when a step does not come.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

EXAMPLE = Path(__file__).resolve().parents[3] / "recipes/sao/examples/imo_answerbench"
#: The operation of each kind of artifact row, and whether it served.
KINDS = {"trained": ("training", True), "waits": ("training", False), "created": ("creation", True)}
RUNNING = {"runs": [{"run_id": "r1", "state": "running", "reason": None}]}


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"imo_{name}", EXAMPLE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artifacts(*kinds: str) -> dict:
    """The answer of the artifacts route, newest first, with the IDs ``a0``, ``a1`` and so on; the newest version that
    served is active."""
    rows = [
        {"artifact_id": f"a{index}", "operation": KINDS[kind][0], "activated": KINDS[kind][1], "active": False}
        for index, kind in enumerate(kinds)
    ]
    next(row for row in rows if row["activated"])["active"] = True
    return {"artifacts": rows}


def ready(artifact_id: str, state: str = "ready") -> dict:
    return {"state": state, "artifact_id": artifact_id}


def progress(monkeypatch: pytest.MonkeyPatch, answers: dict[str, list]):
    """A ``TrainingProgress`` of 5 clock steps. ``answers`` holds the answers of each route, given one after the
    other; the last one stays."""
    state = load("training_state")
    clock = iter(range(1000))
    given = {
        "inference/status": [ready("a0")],
        "recipe-runs": [RUNNING],
        "recipe-runs/r1": [{"rounds": []}],
        **{path: list(values) for path, values in answers.items()},
    }
    monkeypatch.setattr(state, "time", SimpleNamespace(time=lambda: next(clock), sleep=lambda _: None))
    monkeypatch.setattr(
        state, "read_scenario", lambda path: given[path].pop(0) if len(given[path]) > 1 else given[path][0]
    )
    return state.TrainingProgress(5, poll_s=0)


@pytest.mark.unit
def test_only_versions_that_served_count_once_the_engines_answer_with_the_active_one() -> None:
    state = load("training_state")
    rows = artifacts("waits", "trained", "trained", "created")["artifacts"]
    assert state.served_steps(rows, ready("a1")) == 2
    assert state.served_steps(rows, ready("a1", "loading")) is None
    assert state.served_steps(rows, ready("a2")) is None


@pytest.mark.unit
def test_a_wait_counts_from_the_start_of_the_driver(monkeypatch, capsys) -> None:
    listed = [artifacts("trained", "created"), artifacts("trained", "trained", "created")]
    waited = progress(monkeypatch, {"artifacts": listed})
    assert waited.base == 1
    waited.wait(1)
    assert "trained: 1/1 steps served" in capsys.readouterr().out


@pytest.mark.unit
def test_a_step_that_does_not_serve_ends_the_wait_with_an_error(monkeypatch) -> None:
    waited = progress(monkeypatch, {"artifacts": [artifacts("created")]})
    with pytest.raises(TimeoutError, match="0/1"):
        waited.wait(1)


@pytest.mark.unit
def test_a_failed_job_ends_the_wait_but_not_one_of_an_earlier_start(monkeypatch) -> None:
    def failed(*rounds: int) -> dict:
        return {
            "rounds": [
                {"round": number, "training": {"state": "failed", "error": f"job {number} is out of memory"}}
                for number in rounds
            ]
        }

    waited = progress(
        monkeypatch, {"artifacts": [artifacts("created")], "recipe-runs/r1": [failed(3), failed(3), failed(3, 4)]}
    )
    with pytest.raises(RuntimeError, match="job 4 is out of memory"):
        waited.wait(1)


@pytest.mark.unit
def test_an_ended_recipe_run_ends_the_wait(monkeypatch) -> None:
    ended = {"runs": [{"run_id": "r1", "state": "failed", "reason": "a round failed three times"}]}
    waited = progress(monkeypatch, {"artifacts": [artifacts("created")], "recipe-runs": [RUNNING, ended]})
    with pytest.raises(RuntimeError, match="a round failed three times"):
        waited.wait(1)


@pytest.mark.unit
@pytest.mark.parametrize("batch", [None, "16"])
def test_the_config_of_the_run_takes_the_batch_of_the_shell(tmp_path, monkeypatch, capsys, batch) -> None:
    monkeypatch.delenv("SAO_BATCH", raising=False)
    if batch is not None:
        monkeypatch.setenv("SAO_BATCH", batch)
    source = EXAMPLE / "config-30b.json"
    load("run_config").main(str(source), str(tmp_path / "config.json"))

    expected = json.loads(source.read_text())
    if batch is not None:
        expected["job_samples"] = 16
        expected["job_parameters"]["options"].update({"rollout-batch-size": "16", "global-batch-size": "16"})
    assert json.loads((tmp_path / "config.json").read_text()) == expected
    assert capsys.readouterr().out == f"{batch or 8}\n"
