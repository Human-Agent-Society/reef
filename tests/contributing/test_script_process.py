"""``run_script`` of the test support does what a new interpreter does."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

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


@pytest.mark.property
@settings(max_examples=2, deadline=None)
@given(st.permutations(tuple(PROGRAMS)), st.lists(st.text("ab AZ_-ç\t", max_size=8), max_size=4))
@example(tuple(PROGRAMS), ["one", "two"])
def test_mixed_script_exits_preserve_arguments_output_and_the_next_interpreter(order, extra):
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.environ.get("PYTHONPATH", ""), "GIVEN": "a"}
    with TemporaryDirectory() as root:
        for index, name in enumerate(order):
            program = PROGRAMS[name]
            script = Path(root) / f"script {index}.py"
            script.write_text(program)
            for arguments in (["-c", program, *extra[:1]], [str(script), *extra]):
                ours = run_script(arguments, env=env, timeout=30)
                theirs = in_interpreter(arguments, env)
                assert (ours.returncode, ours.stdout, last_line(ours.stderr)) == (
                    theirs.returncode,
                    theirs.stdout,
                    last_line(theirs.stderr),
                ), (name, arguments)
        # The same servers must still be able to execute a clean command after any exit.
        probe = run_script(
            ["-c", "import os; print(os.environ.get('GIVEN'))"], env={**env, "GIVEN": "next"}, timeout=30
        )
        assert (probe.returncode, probe.stdout, probe.stderr) == (0, "next\n", "")


@pytest.mark.integration
def test_every_installed_recipe_reaches_the_round_check_in_both_interpreters() -> None:
    required = ("REEF_RECIPE_API_URL", "REEF_RECIPE_TOKEN", "REEF_ROUND_FILE")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for key in required:
        env.pop(key, None)
    assert SCRIPTS
    for script in SCRIPTS:
        args = [str(REPO_ROOT / script)]
        expected = in_interpreter(args, env)
        actual = run_script(args, env=env, timeout=30)
        assert actual.returncode == expected.returncode != 0, script
        assert actual.stdout == expected.stdout, script
        error = last_line(actual.stderr)
        assert error == last_line(expected.stderr), script
        # Equal import failures would also give equal exits. Require the recipe's own diagnostic.
        assert error.startswith("RuntimeError:") and all(key in error for key in required), (script, error)


@pytest.mark.acceptance
def test_consecutive_scripts_have_isolated_modules_and_different_hash_seeds() -> None:
    program = "import json; print(getattr(json, 'left', 'nothing'), hash('a')); json.left = 'something'"
    previous = None
    for attempt in range(4):
        code = program + ("; raise SystemExit(19)" if attempt == 1 else "")
        result = run_script(["-c", code], env=dict(os.environ), timeout=30)
        assert result.returncode == (19 if attempt == 1 else 0), result.stderr
        state, seed = result.stdout.split()
        assert state == "nothing"
        assert seed != previous
        previous = seed

    # One failure must not leak module writes even into the next run on the same worker.
    replay = run_script(["-c", program], env=dict(os.environ), timeout=30)
    assert replay.returncode == 0
    assert replay.stdout.split()[0] == "nothing"


@pytest.mark.integration
def test_timeout_keeps_both_streams_and_later_runs_survive_server_replacement() -> None:
    env = dict(os.environ)
    program = "import sys,time\nprint('began',flush=True)\nprint('waiting',file=sys.stderr,flush=True)\nwhile True: time.sleep(1)"
    with pytest.raises(subprocess.TimeoutExpired) as late:
        run_script(["-c", program], env=env, timeout=1)
    assert (late.value.stdout, late.value.stderr) == ("began\n", "waiting\n")
    for phase in ("after timeout", "after restart"):
        if phase == "after restart":
            for server in script_process.servers:
                server.close()
        for i in range(2):
            args = ["-c", "import sys; print(*sys.argv[1:])", phase, str(i)]
            answer = run_script(args, env=env, timeout=30)
            assert (answer.returncode, answer.stdout, answer.stderr) == (0, f"{phase} {i}\n", "")
        assert all(server.process.poll() is None for server in script_process.servers)


@pytest.mark.integration
def test_import_path_precedence_and_customizations_do_not_leak_between_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = dict(os.environ)
    run_script(["-c", ""], env=original, timeout=30)
    roots = [tmp_path / "one", tmp_path / "two"]
    for root, value in zip(roots, (7, 9), strict=True):
        root.mkdir()
        (root / "sitecustomize.py").write_text(f"import json\njson.dumps = lambda value: 'patched {value}'\n")
        (root / "only_of_this_test.py").write_text(f"value = {value}\n")
    args = ["-c", "import json,sys,only_of_this_test as m; print(json.dumps(1),sys.path[1],m.value)"]
    for paths, expected in ((roots, 7), (roots[::-1], 9)):
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*map(str, paths), original.get("PYTHONPATH", "")]))
        env = dict(os.environ)
        ours = run_script(args, env=env, timeout=30)
        assert ours.returncode == 0, ours.stderr
        assert ours.stdout == in_interpreter(args, env).stdout == f"patched {expected} {paths[0]} {expected}\n"
    for _ in range(2):
        clean = run_script(
            ["-c", "import json,importlib.util; print(json.dumps(1), importlib.util.find_spec('only_of_this_test'))"],
            env=original,
            timeout=30,
        )
        assert (clean.returncode, clean.stdout, clean.stderr) == (0, "1 None\n", "")


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    st.text("ab01_-", min_size=1, max_size=8),
    st.text("cd23_-", min_size=1, max_size=8),
)
@example("real_dir", "link_dir")
@example("-", "-")
def test_symlinked_script_resolves_sys_path_like_python(target_name: str, link_name: str) -> None:
    """Symlinked script paths put the resolved script directory on sys.path[0], matching Python."""
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.environ.get("PYTHONPATH", "")}
    program = "import sys; print(sys.argv[0], sys.path[0])"
    with TemporaryDirectory() as root:
        # The two alphabets overlap. Equal basenames still need distinct filesystem entries.
        target_dir = Path(root) / "targets" / target_name
        target_dir.mkdir(parents=True)
        script = target_dir / "entry.py"
        script.write_text(program)
        link_dir = Path(root) / "links" / link_name
        link_dir.parent.mkdir()
        link_dir.symlink_to(target_dir, target_is_directory=True)
        linked_script = link_dir / "entry.py"
        ours = run_script([str(linked_script)], env=env, timeout=30)
        theirs = in_interpreter([str(linked_script)], env)
        assert (ours.returncode, ours.stdout, ours.stderr) == (theirs.returncode, theirs.stdout, theirs.stderr)
