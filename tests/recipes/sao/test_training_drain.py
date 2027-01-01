"""What the drivers of the IMO-AnswerBench example read before they go on: the trained versions that served.

A wait must fail, rather than report success, when a step does not come.
"""

import http.client
import importlib.util
import json
import urllib.error
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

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


def progress(monkeypatch: pytest.MonkeyPatch, answers: dict[str, list], *, timeout_s: float = 20):
    """A ``TrainingProgress`` on a clock that each sleep moves by one second. ``answers`` holds the answers of each
    route, given one after the other; the last one stays, and an exception is raised."""
    state = load("training_state")
    clock = [0.0]
    given = {
        "inference/status": [ready("a0")],
        "recipe-runs": [RUNNING],
        "recipe-runs/r1": [{"rounds": []}],
        **{path: list(values) for path, values in answers.items()},
    }

    def sleep(_seconds: float) -> None:
        clock[0] += 1

    def read(path: str) -> dict | None:
        answer = given[path].pop(0) if len(given[path]) > 1 else given[path][0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(state, "time", SimpleNamespace(time=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(state, "read_scenario", read)
    return state.TrainingProgress(timeout_s, poll_s=0)


def rounds(*failed: int) -> dict:
    """The answer of a recipe run whose jobs of the rounds ``failed`` failed."""
    return {
        "rounds": [
            {"round": number, "training": {"state": "failed", "error": f"job {number} is out of memory"}}
            for number in failed
        ]
    }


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
    waited = progress(
        monkeypatch, {"artifacts": [artifacts("created")], "recipe-runs/r1": [rounds(3), rounds(3), rounds(3, 4)]}
    )
    with pytest.raises(RuntimeError, match="job 4 is out of memory"):
        waited.wait(1)


@pytest.mark.unit
def test_an_old_failure_is_known_also_when_reef_is_busy_at_the_start(monkeypatch) -> None:
    listed = [artifacts("created"), artifacts("created"), artifacts("trained", "created")]
    waited = progress(monkeypatch, {"artifacts": listed, "recipe-runs/r1": [None, rounds(3)]})
    waited.wait(1)


@pytest.mark.unit
def test_a_read_that_fails_for_a_moment_does_not_end_the_wait(monkeypatch) -> None:
    refused = ConnectionRefusedError()
    listed = [artifacts("created"), None, refused, refused, artifacts("trained", "created")]
    progress(monkeypatch, {"artifacts": listed}).wait(1)


@pytest.mark.unit
def test_a_reef_that_is_gone_ends_the_wait(monkeypatch) -> None:
    listed = [artifacts("created"), ConnectionRefusedError()]
    waited = progress(monkeypatch, {"artifacts": listed}, timeout_s=1000)
    with pytest.raises(RuntimeError, match="not reachable"):
        waited.wait(1)


@pytest.mark.unit
@pytest.mark.parametrize("route", ["artifacts", "inference/status", "recipe-runs"])
def test_a_reef_that_gives_no_full_answer_for_long_ends_the_wait(monkeypatch, route: str) -> None:
    good = {"artifacts": artifacts("created"), "inference/status": ready("a0"), "recipe-runs": RUNNING}[route]
    waited = progress(monkeypatch, {"artifacts": [artifacts("created")], route: [good, None]}, timeout_s=5000)
    with pytest.raises(RuntimeError, match="no full answer"):
        waited.wait(1)


@pytest.mark.unit
def test_a_long_load_of_a_version_and_short_silences_do_not_end_the_wait(monkeypatch) -> None:
    loads = [ready("a0"), *[ready("a0", "starting")] * 1500, *[None] * 1000, ready("a0"), *[None] * 1000]
    waited = progress(
        monkeypatch,
        {
            "artifacts": [artifacts("created")] * 2 + [artifacts("trained", "created")],
            "inference/status": [*loads, ready("a0")],
        },
        timeout_s=5000,
    )
    waited.wait(1)


@pytest.mark.unit
@pytest.mark.parametrize(("unread_s", "gone"), [(2000, False), (15, True)], ids=["a trial between", "checks go on"])
def test_only_a_time_without_reads_ends_a_silence(monkeypatch, unread_s: int, gone: bool) -> None:
    waited = progress(
        monkeypatch, {"artifacts": [artifacts("created"), None, None, artifacts("trained", "created")]}, timeout_s=5000
    )
    waited.check()
    # The silence began long ago, and the last read was unread_s ago.
    waited.silent_since, waited.read_at = -1500.0, waited.read_at - unread_s
    if gone:
        with pytest.raises(RuntimeError, match="no full answer"):
            waited.wait(1)
    else:
        waited.wait(1)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("failure", "raised"),
    [
        (urllib.error.HTTPError("u", 502, "bad gateway", {}, None), None),
        (urllib.error.HTTPError("u", 503, "busy", {}, None), None),
        (urllib.error.URLError(TimeoutError()), None),
        (http.client.RemoteDisconnected(), None),
        (ConnectionResetError(), None),
        (urllib.error.HTTPError("u", 401, "no", {}, None), RuntimeError),
        (urllib.error.URLError(ConnectionRefusedError()), ConnectionRefusedError),
    ],
    ids=["502", "503", "timeout", "disconnected", "reset", "401", "refused"],
)
def test_only_a_refusal_ends_a_read_of_reef(monkeypatch, failure: Exception, raised: type | None) -> None:
    def fail(*_: object, **__: object) -> None:
        raise failure

    state = load("training_state")
    monkeypatch.setenv("REEF_TOKEN", "token")
    monkeypatch.setattr(state.urllib.request, "urlopen", fail)
    if raised is None:
        assert state.read_scenario("artifacts") is None
    else:
        with pytest.raises(raised):
            state.read_scenario("artifacts")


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


# Fixes: fb4951bc9
@pytest.mark.unit
@given(st.lists(st.sampled_from(["trained", "waits", "created"]), max_size=20), st.integers(0, 10))
def test_progress_counts_training_that_served_since_start(kinds: list[str], prior: int) -> None:
    history = ["trained"] * prior + ["created"]
    before = artifacts(*history)
    after = artifacts("trained", *kinds, *history)
    with pytest.MonkeyPatch.context() as patch:
        driver = progress(patch, {"artifacts": [before, after], "inference/status": [ready("a0")]})
        assert driver.base == prior
        assert driver.check() == 1 + kinds.count("trained")
