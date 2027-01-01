from __future__ import annotations

import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
JUDGE_SERVERS = (
    REPO_ROOT / "recipes/tttd/examples/tttd/harbor/erdos_min_overlap/environment/judge_server.py",
    REPO_ROOT / "recipes/tttd/examples/tttd/harbor/circle_packing_26/environment/judge_server.py",
    REPO_ROOT / "recipes/tttd/examples/tttd/harbor/circle_packing_32/environment/judge_server.py",
)


def _load_judge_server(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("server_path", JUDGE_SERVERS)
def test_judge_scores_independent_submissions_concurrently(monkeypatch, tmp_path, server_path):
    data_dir = tmp_path / server_path.parents[1].name
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    module = _load_judge_server(server_path, f"test_{server_path.parents[1].name}_judge")
    judge = module.Judge()

    # Each score waits for the three others, so the judge must run the four at once.
    all_scorers_entered = threading.Barrier(4)

    def score(path):
        all_scorers_entered.wait(timeout=30)
        value = float(path.read_text())
        return {"reward": value, "reason": "ok"}

    judge.score = score
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda value: judge.submit(str(value).encode()), range(1, 5)))

    assert sorted(payload["n"] for status, payload in responses if status == 200) == [0, 1, 2, 3]
    assert all(payload["valid"] is True for status, payload in responses if status == 200)
    expected_remaining = None if judge.max_submissions is None else judge.max_submissions - 4
    assert judge.status() == {"used": 4, "remaining": expected_remaining, "best": 4.0, "pending": 0}
    assert judge.final_result()["reward"] == 4.0


@pytest.mark.parametrize(
    ("result", "expected_valid", "expected_score"),
    [
        ({"reward": 0.0, "reason": "zero radii", "valid": True}, True, 0.0),
        ({"reward": 1.0, "reason": "bad", "valid": False}, False, 1.0),
        ({"reward": 0.0, "reason": "legacy invalid"}, False, 0.0),
        ({"reward": 2.5, "reason": "legacy valid"}, True, 2.5),
        ({"reward": float("nan"), "reason": "nan", "valid": True}, False, float("nan")),
    ],
)
def test_judge_reports_validity_on_submit(monkeypatch, tmp_path, result, expected_valid, expected_score):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "judge"))
    module = _load_judge_server(JUDGE_SERVERS[0], "test_tttd_judge_validity")
    judge = module.Judge()
    judge.score = lambda _path: result

    status, payload = judge.submit(b"print(1)")

    assert status == 200
    assert payload["valid"] is expected_valid
    if expected_score == expected_score:
        assert payload["score"] == expected_score


def test_judge_marks_crashing_scorer_invalid(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "judge"))
    module = _load_judge_server(JUDGE_SERVERS[0], "test_tttd_judge_exception")
    judge = module.Judge()

    def boom(_path):
        raise RuntimeError("boom")

    judge.score = boom

    status, payload = judge.submit(b"print(1)")

    assert status == 200
    assert payload["score"] == 0.0
    assert payload["valid"] is False
    assert "boom" in payload["reason"]


@pytest.mark.parametrize("server", JUDGE_SERVERS)
def test_timeout_releases_files_held_by_a_solutions_workers(tmp_path, server):
    import fcntl
    import time

    score = _load_judge_server(server.with_name("score.py"), f"test_{server.parents[1].name}_score")
    score.TIMEOUT_SEC = 2
    lock = tmp_path / "worker"
    worker = (
        f"import fcntl,time; f=open({str(lock)!r}, 'w'); fcntl.flock(f, fcntl.LOCK_EX); "
        "f.write('ready'); f.flush(); time.sleep(8)"
    )
    solution = tmp_path / "solution.py"
    solution.write_text(
        f"import subprocess,sys,time\nsubprocess.Popen([sys.executable, '-c', {worker!r}])\ntime.sleep(8)\n"
    )
    assert score.grade(solution)["reason"] == "program exceeded 2s"
    assert lock.read_text() == "ready"
    deadline = time.monotonic() + 2
    with lock.open() as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail("a worker kept running after its solution timed out")
                time.sleep(0.01)
