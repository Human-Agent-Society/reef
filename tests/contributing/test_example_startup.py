"""Run example launchers with lightweight services, without GPUs or provider calls."""

import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ("recipes/basic/examples/arithmetic", "recipes/sao/examples/imo_answerbench")


def _write_command(directory: Path, name: str, source: str) -> None:
    path = directory / name
    path.write_text(f"#!{sys.executable}\n" + source)
    path.chmod(0o755)


@pytest.mark.parametrize("example", EXAMPLES)
@pytest.mark.parametrize(
    "mode", ["exit", "exit-success", "stale-ready", "hanging-probe", "ready", "workload-error", "signal"]
)
def test_example_startup_and_cleanup(tmp_path: Path, example: str, mode: str) -> None:
    # As deep as in the repository: the launcher puts its relative root on the import path, and Python lists it.
    tmp_path = tmp_path / example
    tmp_path.mkdir(parents=True)
    script = tmp_path / "run.sh"
    shutil.copyfile(ROOT / example / "run.sh", script)
    recipe_script = tmp_path.parents[1] / "recipe" / "src" / "round.py"
    recipe_script.parent.mkdir(parents=True)
    recipe_script.write_text("# the first version")
    commands = tmp_path / "bin"
    commands.mkdir()
    _write_command(
        commands,
        "python3",
        """import os, signal, sys, time
from pathlib import Path

mode = os.environ['REEF_TEST_MODE']
if sys.argv[1:] == ['run.py']:
    Path('work/workload-started').touch()
    raise SystemExit(9 if mode == 'workload-error' else 0)
if sys.argv[1:2] == ['run_config.py']:
    # The launcher writes the config of the recipe run, and reads the rollouts of one job.
    Path(sys.argv[3]).write_text(sys.argv[2])
    print(1)
    raise SystemExit(0)
if sys.argv[1:4] == ['-m', 'reef', 'recipe']:
    with open('work/recipe-commands', 'a') as commands:
        print(*sys.argv[4:], file=commands)
    if os.environ.get('REEF_TEST_RECIPE_FAILS'):
        raise SystemExit(1)  # Reef does not answer the status, and refuses a second run.
    if sys.argv[4] == 'run':
        Path('work/recipe-run').write_text(' '.join(sys.argv[4:]))
        print('  "run_id": "r1",')
    elif not Path('work/recipe-run').exists():
        raise SystemExit(1)
    # A run of the basic recipe ends by itself; one that trains goes on.
    elif sys.argv[5] == 'basic-arithmetic':
        print(f'  "state": "{os.environ.get("REEF_TEST_RUN_STATE", "finished")}",')
    else:
        print('  "state": "running",')
    raise SystemExit(0)
Path('work/service.pid').write_text(str(os.getpid()))
print('example startup output', flush=True)
if mode in ('stale-ready', 'hanging-probe'):
    Path('work/service-started').touch()
    while not Path('work/probe-started').exists():
        time.sleep(0.01)
if mode in ('exit', 'exit-success', 'stale-ready', 'hanging-probe'):
    raise SystemExit(0 if mode == 'exit-success' else 7)
def stop(signum, frame):
    Path('work/service-stopped').touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
Path('work/service-started').touch()
while True:
    time.sleep(0.01)
""",
    )
    _write_command(
        commands,
        "curl",
        """import os, sys, time
from pathlib import Path

mode = os.environ['REEF_TEST_MODE']
if mode in ('stale-ready', 'hanging-probe'):
    # Keep the owned service alive until the launcher reaches this probe.
    while not Path('work/service-started').exists():
        time.sleep(0.01)
    Path('work/probe-started').touch()
if mode == 'hanging-probe':
    # A probe without a short --max-time hangs past the test's timeout; a bounded one times out at once.
    timeout = float(sys.argv[sys.argv.index('--max-time') + 1]) if '--max-time' in sys.argv else 0
    if not 0 < timeout <= 5:
        time.sleep(120)
    raise SystemExit(28)
if mode == 'stale-ready':
    # Answer only after Reef has exited, independent of process scheduling.
    pid = int(Path('work/service.pid').read_text())
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            raise SystemExit(0)
        time.sleep(0.01)
time.sleep(0.05)
raise SystemExit(0 if mode in ('ready', 'workload-error') and Path('work/service-started').exists() else 7)
""",
    )
    # The launcher polls with `sleep 1`; a short sleep keeps its loop and the test fast.
    sleep = commands / "sleep"
    sleep.write_text("#!/bin/sh\nexec /bin/sleep 0.01\n")
    sleep.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
        "REEF_TEST_MODE": mode,
    }
    process = subprocess.Popen(
        ["bash", str(script)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        markers = {"signal": "service-started", "stale-ready": "probe-started", "hanging-probe": "probe-started"}
        if mode in markers:
            reached = tmp_path / "work" / markers[mode]
            deadline = time.monotonic() + 30
            while not reached.exists() and process.poll() is None:
                assert time.monotonic() < deadline, f"launcher did not reach {reached.name}"
                time.sleep(0.01)
            assert reached.exists(), f"launcher exited before {reached.name}"
        if mode == "signal":
            process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=30)
        expected = {"ready": 0, "workload-error": 9, "signal": 143}.get(mode, 1)
        assert process.returncode == expected, stderr
        assert (tmp_path / "work/workload-started").exists() == (mode in ("ready", "workload-error"))
        if "basic" in example:
            commands_run = tmp_path / "work/recipe-commands"
            # The recipe reads the report of the workload: it runs after a workload that succeeded.
            assert commands_run.exists() == (mode == "ready")
            if mode == "ready":
                assert commands_run.read_text().splitlines() == [
                    "run basic-arithmetic ../../recipe --url http://127.0.0.1:8900",
                    "status basic-arithmetic r1 --url http://127.0.0.1:8900",
                ]
                failed = subprocess.run(
                    ["bash", str(script)],
                    cwd=tmp_path,
                    env={**env, "REEF_TEST_RUN_STATE": "failed"},
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert failed.returncode == 1 and '"state": "failed"' in failed.stdout, failed.stderr
        elif mode in ("ready", "workload-error"):
            # The SAO example starts its recipe before its workload.
            started = (tmp_path / "work/recipe-run").read_text()
            model = Path(env["HOME"]) / "models" / "Qwen2.5-1.5B-Instruct"
            assert started == (
                f"run sao-smoke {tmp_path}/../../recipe --model {model} --config @{tmp_path}/work/new-config.json"
            )
            # A second start goes on with that run, and refuses another config.
            (tmp_path / "work/recipe-run").write_text("the first start")
            for config, code in (("config.json", expected), ("other.json", 1)):
                again = subprocess.run(
                    ["bash", str(script)],
                    cwd=tmp_path,
                    env={**env, "SAO_CONFIG_JSON": config},
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert again.returncode == code, again.stderr
                assert ("runs the recipe with another config" in again.stderr) == (config == "other.json")
            # A start that Reef refuses changes nothing of what is known about the run.
            source = recipe_script.read_text()
            recipe_script.write_text("# the next version")
            again = subprocess.run(
                ["bash", str(script)],
                cwd=tmp_path,
                env={**env, "SAO_CONFIG_JSON": "other.json", "REEF_TEST_RECIPE_FAILS": "1"},
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert again.returncode == 1, again.stderr
            assert (tmp_path / "work/config.json").read_text() == "config.json"
            assert (tmp_path / "work/recipe/src/round.py").read_text() == source
            recipe_script.write_text(source)
            # Python's cache is no part of the recipe. Another source is another recipe, and so is one that is not known.
            (recipe_script.parent / "__pycache__").mkdir()
            (recipe_script.parent / "__pycache__" / "round.pyc").write_text("")
            for change, code in (
                (lambda: None, expected),
                (lambda: recipe_script.write_text("# the next version"), 1),
                (lambda: shutil.rmtree(tmp_path / "work/recipe"), 1),
            ):
                change()
                again = subprocess.run(
                    ["bash", str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
                )
                assert again.returncode == code, again.stderr
                refused = "another version of the recipe" in again.stderr and "move ./work away" in again.stderr
                assert refused == (code != expected)
            # An earlier start began the run, and stopped before it wrote the config.
            (tmp_path / "work/config.json").unlink()
            again = subprocess.run(
                ["bash", str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
            )
            assert again.returncode == 1 and "its config is not known" in again.stderr, again.stderr
            assert (tmp_path / "work/recipe-run").read_text() == "the first start"
        if mode not in ("ready", "workload-error", "signal"):
            assert "Reef failed to start" in stderr
            assert str(tmp_path / "work/reef.log") in stderr
            assert "example startup output" in (tmp_path / "work/reef.log").read_text()
        if mode in ("ready", "workload-error", "signal"):
            assert (tmp_path / "work/service-stopped").exists()
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "work/service.pid").read_text()), 0)
    finally:
        # The old infinite wait and failed assertions must not leave test workers alive.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate(timeout=5)


@pytest.mark.parametrize(
    "example",
    ["recipes/sao/examples/imo_answerbench"],
)
def test_only_the_owner_reads_the_token_that_a_launcher_makes(tmp_path: Path, example: str) -> None:
    [command] = [line for line in (ROOT / example / "run.sh").read_text().splitlines() if "openssl rand" in line]
    (tmp_path / "work").mkdir()
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f"umask 022\n{command}"],
        cwd=tmp_path,
        env={**os.environ, "RUN_DIR": str(tmp_path / "work")},
        check=True,
    )
    token = tmp_path / "work" / "token"
    assert token.read_text().strip()
    assert token.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("state", ["fresh", "legacy", "symlink", "empty", "generator-fails"])
def test_ceobench_launcher_protects_the_service_token(tmp_path: Path, state: str) -> None:
    script = ROOT / "recipes/sao/examples/ceobench/run.sh"
    run_dir = tmp_path / "state"
    token = run_dir / "token"
    legacy = "legacy-token\n"
    target = tmp_path / "unrelated"
    if state in ("legacy", "symlink", "empty"):
        run_dir.mkdir(mode=0o755)
        if state == "symlink":
            target.write_text(legacy)
            target.chmod(0o644)
            token.symlink_to(target)
        else:
            token.write_text(legacy if state == "legacy" else "")
            token.chmod(0o644)

    commands = tmp_path / "bin"
    commands.mkdir()
    (tmp_path / "Qwen3.6-27B").mkdir()
    _write_command(
        commands,
        "docker",
        """import os, sys
from pathlib import Path

if sys.argv[1] == 'compose':
    token = Path(os.environ['RUN_DIR']) / 'token'
    assert token.parent.stat().st_mode & 0o777 == 0o700
    assert token.stat().st_mode & 0o777 == 0o600
    assert token.read_text().strip() == os.environ['REEF_TOKEN']
    (token.parent / 'compose-ran').touch()
elif sys.argv[1] == 'exec':
    print('{"state": "running"}')
""",
    )
    _write_command(commands, "uv", "import os\nassert os.environ['REEF_TOKEN']\n")
    if state == "generator-fails":
        _write_command(commands, "openssl", "print('partial')\nraise SystemExit(1)\n")
    result = subprocess.run(
        ["bash", "-c", 'umask 022; exec bash "$1"', "bash", str(script)],
        env={
            **os.environ,
            "PATH": f"{commands}:{os.environ['PATH']}",
            "MODEL_DIR": str(tmp_path),
            "RUN_DIR": str(run_dir),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run_dir.stat().st_mode & 0o777 == 0o700
    assert not list(run_dir.glob(".token.*"))
    if state in ("fresh", "legacy"):
        assert result.returncode == 0, result.stderr
        assert (run_dir / "compose-ran").exists()
        if state == "legacy":
            assert token.read_text() == legacy
    else:
        assert result.returncode != 0
        assert not (run_dir / "compose-ran").exists()
        if state == "symlink":
            assert "must be a regular file" in result.stderr
            assert target.read_text() == legacy
            assert target.stat().st_mode & 0o777 == 0o644
        elif state == "empty":
            assert "token file is empty" in result.stderr
        else:
            assert not token.exists()


@pytest.mark.parametrize("reuse", [False, True])
def test_skill_stream_keeps_its_service_token_private(tmp_path: Path, reuse: bool) -> None:
    example = Path("recipes/sdft/examples/skill_stream")
    script = tmp_path / example / "run.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / example / "run.sh", script)
    commands = tmp_path / "bin"
    commands.mkdir()
    _write_command(commands, "docker", "raise SystemExit(0)\n")
    _write_command(
        commands,
        "uv",
        "import os\nfrom pathlib import Path\n"
        "token = Path(os.environ['RUN_DIR'], 'token').read_text().strip()\n"
        "raise SystemExit(0 if token and os.environ['REEF_TOKEN'] == token else 1)\n",
    )
    models = tmp_path / "models"
    (models / "Qwen2.5-7B-Instruct").mkdir(parents=True)
    run_dir = tmp_path / "work"
    token = run_dir / "token"
    if reuse:
        run_dir.mkdir()
        run_dir.chmod(0o755)
        token.write_text("existing-test-token\n")
        token.chmod(0o644)

    subprocess.run(
        ["bash", "-c", 'umask 022; exec bash "$1"', "bash", str(script)],
        env={
            **os.environ,
            "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
            "MODEL_DIR": str(models),
            "RUN_DIR": str(run_dir),
        },
        check=True,
        timeout=10,
    )

    assert run_dir.stat().st_mode & 0o777 == 0o700
    assert token.stat().st_mode & 0o777 == 0o600
    if reuse:
        assert token.read_text() == "existing-test-token\n"
