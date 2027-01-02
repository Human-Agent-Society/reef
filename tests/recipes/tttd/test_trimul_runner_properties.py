"""The TriMul judge times one candidate at a time on one machine."""

from __future__ import annotations

import fcntl
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from recipes.tttd.examples.guidance_ttt.judges.trimul_runner import run_mode

# An example that fails waits for its time limit, so a failure is reported without shrinking.
NO_SHRINKING = (Phase.explicit, Phase.generate)
# As the official evaluator, it runs the candidate in a process of its own. Each process holds a lock while it lives.
EVALUATOR = """
import fcntl, os, subprocess, sys, time
depth, end = {depth}, {end!r}
level = int(os.environ.get("LEVEL", "0"))
lock = open(f"lock-{{level}}", "w")
fcntl.flock(lock, fcntl.LOCK_EX)
if level < depth:
    subprocess.Popen([sys.executable, __file__], env={{**os.environ, "LEVEL": str(level + 1)}})
while not os.path.exists(f"lock-{{depth}}"):
    time.sleep(0.01)
if level == 0 and end != "hang":
    os.write(int(os.environ["POPCORN_FD"]), b"check: pass\\n")
    os._exit(int(end))
time.sleep(60)
"""


def released(path: Path) -> bool:
    """Whether the process that held the lock of ``path`` has ended. A killed process can need a moment for that."""
    with path.open() as lock:
        for _ in range(200):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                time.sleep(0.01)
    return False


@pytest.mark.property
@settings(deadline=None, max_examples=6, phases=NO_SHRINKING)
@given(st.integers(0, 3), st.sampled_from(["0", "1", "hang"]))
@example(1, "hang")
@example(1, "0")
def test_no_process_of_a_candidate_outlives_its_evaluation(depth: int, end: str) -> None:
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        (workspace / "eval.py").write_text(EVALUATOR.format(depth=depth, end=end))
        ends = end != "hang"
        result = run_mode(workspace, mode="test", cases=[], timeout_s=10 if ends else 2, subprocess_env=None)
        assert all(released(path) for path in workspace.glob("lock-*"))
        assert result["timed_out"] is not ends
        assert result["passed"] is (ends and end == "0")


@pytest.mark.property
@settings(deadline=None, max_examples=4, phases=NO_SHRINKING)
@given(st.booleans(), st.text("ab\n", max_size=40))
@example(True, "")
def test_a_process_in_another_session_does_not_delay_the_result(is_hanging: bool, text: str) -> None:
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        (workspace / "eval.py").write_text(
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(6)'], start_new_session=True)\n"
            f"print({text!r}, end='', flush=True)\n"
            f"time.sleep({60 if is_hanging else 0})\n"
        )
        started_at = time.monotonic()
        result = run_mode(workspace, mode="test", cases=[], timeout_s=1 if is_hanging else 30, subprocess_env=None)
        assert time.monotonic() - started_at < 5
        assert result["timed_out"] is is_hanging
        assert result["stdout"] == text
