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


def progress(
    monkeypatch: pytest.MonkeyPatch,
    answers: dict[str, list],
    *,
    timeout_s: float = 20,
    clock: list[float] | None = None,
):
    """A ``TrainingProgress`` on a clock that each sleep moves by one second. ``answers`` holds the answers of each
    route, given one after the other; the last one stays, and an exception is raised."""
    state = load("training_state")
    if clock is None:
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


@pytest.mark.integration
def test_only_new_served_versions_count_once_the_engines_load_the_active_one(monkeypatch, capsys) -> None:
    # Start with a previously trained version. The newest training result still awaits activation.
    listed = [artifacts("trained", "created"), artifacts("waits", "trained", "trained", "created")]
    statuses = [ready("a0"), ready("a1", "loading"), ready("a2"), ready("a1")]
    waited = progress(monkeypatch, {"artifacts": listed, "inference/status": statuses})
    assert waited.base == 1
    assert waited.check() == 0  # loading
    assert waited.check() == 0  # still serving the previous version
    waited.wait(1)
    assert "trained: 1/1 steps served" in capsys.readouterr().out


@pytest.mark.property
def test_a_step_that_does_not_serve_ends_the_wait_with_an_error(monkeypatch) -> None:
    for expected in range(1, 5):
        for trained in range(expected):
            listed = [artifacts("created"), artifacts(*(["trained"] * trained), "created")]
            waited = progress(monkeypatch, {"artifacts": listed})
            with pytest.raises(TimeoutError, match=f"{trained}/{expected}"):
                waited.wait(expected)


@pytest.mark.integration
def test_a_failed_job_ends_the_wait_but_not_one_of_an_earlier_start(monkeypatch) -> None:
    waited = progress(
        monkeypatch, {"artifacts": [artifacts("created")], "recipe-runs/r1": [rounds(3), rounds(3), rounds(3, 4)]}
    )
    with pytest.raises(RuntimeError, match="job 4 is out of memory"):
        waited.wait(1)


@pytest.mark.property
def test_an_old_failure_is_known_also_when_reef_is_busy_at_the_start(monkeypatch) -> None:
    for skipped in range(1, 6):
        listed = [artifacts("created")] * (skipped + 1) + [artifacts("trained", "created")]
        start = [None] * skipped + [rounds(3)]
        waited = progress(monkeypatch, {"artifacts": listed, "recipe-runs/r1": start})
        waited.wait(1)
        assert waited.trained == 1


@pytest.mark.property
def test_a_read_that_fails_for_a_moment_does_not_end_the_wait(monkeypatch) -> None:
    from itertools import product

    for failures in product((None, ConnectionRefusedError()), repeat=3):
        listed = [artifacts("created"), *failures, artifacts("trained", "created")]
        waited = progress(monkeypatch, {"artifacts": listed})
        waited.wait(1)
        assert waited.trained == 1


@pytest.mark.property
def test_a_reef_that_is_gone_ends_the_wait(monkeypatch) -> None:
    for initial in (0.0, 3600.0):
        clock = [initial]
        listed = [artifacts("created"), ConnectionRefusedError()]
        waited = progress(monkeypatch, {"artifacts": listed}, timeout_s=1000, clock=clock)
        start = clock[0]
        with pytest.raises(RuntimeError, match="not reachable"):
            waited.wait(1)
        assert clock[0] - start == 60


@pytest.mark.property
@pytest.mark.parametrize("route", ["artifacts", "inference/status", "recipe-runs"])
def test_a_reef_that_gives_no_full_answer_for_long_ends_the_wait(monkeypatch, route: str) -> None:
    good = {"artifacts": artifacts("created"), "inference/status": ready("a0"), "recipe-runs": RUNNING}[route]
    clock = [0.0]
    waited = progress(
        monkeypatch, {"artifacts": [artifacts("created")], route: [good, None]}, timeout_s=5000, clock=clock
    )
    start = clock[0]
    for elapsed in range(0, 1200, 60):
        clock[0] = start + elapsed
        assert waited.check() == 0
    clock[0] = start + 1199
    assert waited.check() == 0
    clock[0] = start + 1200
    with pytest.raises(RuntimeError, match="no full answer"):
        waited.wait(1)


@pytest.mark.integration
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


@pytest.mark.property
@pytest.mark.parametrize("gap", [180, 181])
def test_a_gap_longer_than_three_minutes_resets_the_silence(monkeypatch, gap: int) -> None:
    clock = [0.0]
    waited = progress(
        monkeypatch,
        {"artifacts": [artifacts("created"), *[None] * 8, artifacts("trained", "created")]},
        timeout_s=5000,
        clock=clock,
    )
    # Seven failed reads span 1080s. The eighth reaches the 1200s silence limit unless a trial interrupted polling.
    for interval in [180] * 6 + [gap]:
        assert waited.check() == 0
        clock[0] += interval
    if gap == 180:
        with pytest.raises(RuntimeError, match="no full answer"):
            waited.wait(1)
    else:
        waited.wait(1)


@pytest.mark.integration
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


@pytest.mark.property
def test_an_ended_recipe_run_ends_the_wait(monkeypatch) -> None:
    for state in ("failed", "stopped", "completed"):
        ended = {"runs": [{"run_id": "r1", "state": state, "reason": "a round failed three times"}]}
        waited = progress(monkeypatch, {"artifacts": [artifacts("created")], "recipe-runs": [RUNNING, ended]})
        with pytest.raises(RuntimeError, match=f"run r1 {state}: a round failed three times"):
            waited.wait(1)


@pytest.mark.integration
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
