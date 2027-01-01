"""``run_script`` of the test support does what a new interpreter does."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.support import script_process
from tests.support.script_process import run_script

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted(
    str(path.relative_to(REPO_ROOT)) for path in REPO_ROOT.glob("recipes/**/recipe/src/run.py") if path.is_file()
)
PROGRAMS = {
    "output": "import sys; print('out'); print('error', file=sys.stderr)",
    "code": "raise SystemExit(3)",
    "text": "raise SystemExit('the reason')",
    "error": "def run():\n    raise ValueError('wrong')\nrun()",
    "end": "import os; os._exit(9)",
    "exit function": "import atexit; atexit.register(print, 'done'); print('first')",
    "signal": "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
    "thread": "import threading\nbegan = threading.Event()\ndef late():\n    began.wait()\n    print('late')\n"
    "threading.Thread(target=late).start()\nprint('first')\nbegan.set()",
    "name": "import sys; print(__name__, sys.argv, sys.path[0], 'pytest' in sys.modules)",
    "environment": "import os; print(os.environ.get('GIVEN'), 'HOME' in os.environ, os.getcwd())",
}


def in_interpreter(arguments: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *arguments], env=env, capture_output=True, text=True, check=False)


def last_line(text: str) -> str:
    return text.strip().rsplit("\n", 1)[-1]


@pytest.mark.acceptance
@pytest.mark.parametrize("program", PROGRAMS.values(), ids=PROGRAMS)
def test_a_program_ends_as_in_a_new_interpreter(program: str, tmp_path: Path) -> None:
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.environ.get("PYTHONPATH", ""), "GIVEN": "a"}
    script = tmp_path / "script.py"
    script.write_text(program)
    for arguments in (["-c", program, "one"], [str(script), "one", "two"]):
        ours, theirs = run_script(arguments, env=env, timeout=30), in_interpreter(arguments, env)
        assert (ours.returncode, ours.stdout) == (theirs.returncode, theirs.stdout)
        assert last_line(ours.stderr) == last_line(theirs.stderr)


@pytest.mark.acceptance
@pytest.mark.parametrize("script", SCRIPTS)
def test_a_recipe_script_imports_what_it_needs(script: str) -> None:
    # Outside a round, each script ends with an error that names what Reef sets.
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    ours, theirs = (run([str(REPO_ROOT / script)], env) for run in (in_child, in_interpreter))
    assert ours.returncode == theirs.returncode != 0
    assert last_line(ours.stderr) == last_line(theirs.stderr)


def in_child(arguments: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return run_script(arguments, env=env, timeout=30)


@pytest.mark.acceptance
def test_consecutive_scripts_have_isolated_modules_and_different_hash_seeds() -> None:
    program = "import json; print(getattr(json, 'left', 'nothing'), hash('a')); json.left = 'something'"
    previous = None
    for _ in range(4):
        result = run_script(["-c", program], env=dict(os.environ), timeout=30)
        assert result.returncode == 0, result.stderr
        state, seed = result.stdout.split()
        assert state == "nothing"
        assert seed != previous
        previous = seed


@pytest.mark.acceptance
def test_a_script_that_does_not_end_is_killed() -> None:
    program = "import time\nprint('began', flush=True)\nwhile True:\n    time.sleep(1)"
    with pytest.raises(subprocess.TimeoutExpired) as late:
        run_script(["-c", program], env=dict(os.environ), timeout=1)
    assert late.value.stdout == "began\n"
    assert run_script(["-c", "print(1)"], env=dict(os.environ), timeout=30).stdout == "1\n"


@pytest.mark.acceptance
def test_a_server_that_ended_is_replaced() -> None:
    def scripts() -> list[str]:
        return [run_script(["-c", "print(1)"], env=dict(os.environ), timeout=30).stdout for _ in range(2)]

    assert scripts() == ["1\n", "1\n"]
    for server in script_process.servers:
        server.close()
    assert scripts() == ["1\n", "1\n"]


@pytest.mark.acceptance
def test_the_sitecustomize_of_a_path_that_a_test_adds_runs_first(tmp_path: Path) -> None:
    (tmp_path / "sitecustomize.py").write_text("import json\njson.dumps = lambda value: 'patched'\n")
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    program = "import json, sys; print(json.dumps(1), sys.path[1])"
    ours = run_script(["-c", program], env=env, timeout=30)
    assert ours.stdout == in_interpreter(["-c", program], env).stdout == f"patched {tmp_path}\n"


@pytest.mark.acceptance
def test_a_path_that_a_test_sets_for_its_own_process_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_script(["-c", ""], env=dict(os.environ), timeout=30)
    (tmp_path / "only_of_this_test.py").write_text("value = 7\n")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    program = "import only_of_this_test; print(only_of_this_test.value)"
    assert run_script(["-c", program], env=dict(os.environ), timeout=30).stdout == "7\n"
