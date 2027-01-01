"""What the drivers of the IMO-AnswerBench example read before they go on: the trained versions that served.

A wait must fail, rather than report success, when a step does not come.
"""

import http.client
import importlib.util
import json
import urllib.error
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from aiohttp import web
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.support.served_app import Served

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


@pytest.mark.property
def test_a_step_that_does_not_serve_ends_the_wait_with_an_error(monkeypatch) -> None:
    for expected in range(1, 5):
        for trained in range(expected):
            listed = [artifacts("created"), artifacts(*(["trained"] * trained), "created")]
            waited = progress(monkeypatch, {"artifacts": listed})
            with pytest.raises(TimeoutError, match=f"{trained}/{expected}"):
                waited.wait(expected)


@pytest.mark.property
def test_only_a_new_run_or_round_failure_stops_training(monkeypatch) -> None:
    later = {"runs": [{"run_id": "r2", "state": "running", "reason": None}]}
    for count in range(1, 5):
        old = list(range(3, 3 + count))
        for restarted in (False, True):
            listed = [RUNNING, RUNNING, later if restarted else RUNNING]
            new = 3 if restarted else old[-1] + 1
            waited = progress(
                monkeypatch,
                {
                    "artifacts": [artifacts("created")],
                    "recipe-runs": listed,
                    "recipe-runs/r1": [rounds(*old), rounds(*reversed(old)), rounds(*old, new)],
                    "recipe-runs/r2": [rounds(new)],
                },
            )
            assert waited.check() == 0
            with pytest.raises(RuntimeError, match=f"job {new} is out of memory"):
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


@pytest.mark.property
def test_an_engine_loading_answer_resets_even_a_nearly_exhausted_silence_budget(monkeypatch) -> None:
    for silence in (1, 1000, 1199, 1200):
        clock = [0.0]
        # Full answers, even during prolonged loading, must separate the two outages.
        loads = [
            ready("a0"),
            *[ready("a0", "starting")] * 1500,
            *[None] * silence,
            ready("a0", "loading"),
            *[None] * silence,
        ]
        waited = progress(
            monkeypatch,
            {
                "artifacts": [artifacts("created")] * 2 + [artifacts("trained", "created")],
                "inference/status": [*loads, ready("a0")],
            },
            timeout_s=5000,
            clock=clock,
        )
        waited.wait(1)
        assert waited.trained == 1
        assert clock[0] == len(loads)


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@example(gap=180)
@example(gap=181)
@given(gap=st.integers(120, 900))
def test_a_gap_longer_than_three_minutes_resets_the_silence(gap: int) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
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
        if gap <= 180:
            with pytest.raises(RuntimeError, match="no full answer"):
                waited.wait(1)
        else:
            waited.wait(1)


@pytest.mark.integration
def test_read_scenario_separates_refusals_transient_errors_and_a_stopped_service(monkeypatch) -> None:
    state = load("training_state")
    monkeypatch.setenv("REEF_TOKEN", "token")
    codes = [401, 404, 429, 499, 500, 502, 503, 599, 200]
    seen = []

    async def answer(request: web.Request) -> web.Response:
        seen.append(request.headers.get("Authorization"))
        return web.json_response({"artifacts": []}, status=codes[len(seen) - 1])

    app = web.Application()
    app.router.add_get(f"/reef/scenarios/{state.SCENARIO}/artifacts", answer)
    server = Served(app)
    try:
        state.SERVICE_URL = f"http://127.0.0.1:{server.port}"
        for code in codes:
            if code == 200:
                assert state.read_scenario("artifacts") == {"artifacts": []}
            elif code < 500:
                with pytest.raises(RuntimeError, match=f"HTTP {code}"):
                    state.read_scenario("artifacts")
            else:
                assert state.read_scenario("artifacts") is None
        assert seen == ["Bearer token"] * len(codes)
    finally:
        server.close()
    with pytest.raises(ConnectionRefusedError):
        state.read_scenario("artifacts")


@pytest.mark.property
def test_an_interrupted_artifact_read_does_not_prevent_the_next_poll(monkeypatch) -> None:
    state = load("training_state")
    monkeypatch.setenv("REEF_TOKEN", "token")
    from io import BytesIO

    def read(*_, **__):
        item = answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return BytesIO(item)

    monkeypatch.setattr(state.urllib.request, "urlopen", read)
    for count in range(1, 4):
        answers = [
            urllib.error.URLError(TimeoutError()),
            http.client.RemoteDisconnected(),
            ConnectionResetError(),
        ] * count
        answers.append(b'{"artifacts":[]}')
        assert [state.read_scenario("artifacts") for _ in range(count * 3)] == [None] * (count * 3)
        assert state.read_scenario("artifacts") == {"artifacts": []}


@pytest.mark.property
def test_an_ended_recipe_run_ends_the_wait(monkeypatch) -> None:
    for state in ("failed", "stopped", "completed"):
        ended = {"runs": [{"run_id": "r1", "state": state, "reason": "a round failed three times"}]}
        waited = progress(monkeypatch, {"artifacts": [artifacts("created")], "recipe-runs": [RUNNING, ended]})
        with pytest.raises(RuntimeError, match=f"run r1 {state}: a round failed three times"):
            waited.wait(1)


@pytest.mark.integration
@pytest.mark.parametrize("batch", [None, "16"])
def test_rewriting_a_run_switches_the_entire_batch_and_leaves_the_source_unchanged(
    tmp_path, monkeypatch, capsys, batch
) -> None:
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

    monkeypatch.delenv("SAO_BATCH", raising=False)
    load("run_config").main(str(source), str(tmp_path / "config.json"))
    restored = json.loads((tmp_path / "config.json").read_text())
    assert restored == json.loads(source.read_text())
    assert restored["job_samples"] == 8
    assert capsys.readouterr().out.strip() == "8"


# Fixes: fb4951bc9
@pytest.mark.property
@settings(max_examples=35, deadline=None)
@given(st.lists(st.sampled_from(sorted(KINDS)), max_size=20), st.integers(0, 10), st.integers(0, 8))
@example([], 0, 0)
@example(["trained", "created", "waits", "trained"], 2, 2)
def test_progress_counts_training_that_served_since_start(kinds: list[str], prior: int, pending: int) -> None:
    history = ["trained"] * prior + ["created"]
    before = artifacts(*history)
    after = artifacts(*["waits"] * pending, "trained", *kinds, *history)
    active = f"a{pending}"
    statuses = [ready("a0"), ready(active, "loading"), ready(f"a{pending + 1}"), ready(active)]
    added = 1 + kinds.count("trained")
    with pytest.MonkeyPatch.context() as patch, redirect_stdout(StringIO()) as output:
        driver = progress(patch, {"artifacts": [before, after], "inference/status": statuses})
        assert driver.base == prior
        assert driver.check() == 0  # loading
        assert driver.check() == 0  # stale engine
        driver.wait(added)
        assert f"trained: {added}/{added} steps served" in output.getvalue()
        assert driver.check() == added  # polling a current engine again cannot double count a step
