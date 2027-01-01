"""One round of a recipe as a Harbor trial (RFC #2370), with a stand-in for the harbor command line."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.recipe_rounds.manifest import RecipeManifest, read_recipe_manifest
from reef.core.recipe_rounds.round_task import RoundContext, RoundNetwork, RoundTask, write_round_task
from reef.execution.sandbox.harbor_cli import failure_output, harbor_environment
from reef.execution.sandbox.round_trial import RoundTokens, RoundTrial, RoundTrialError, run_round_trial
from tests.support.round_trials import trial_result

FAKE_HARBOR = '''#!{python}
"""A stand in for harbor: records its arguments and the round's variables, then writes the trial of its script."""
import json, os, sys
from pathlib import Path

arguments = sys.argv[1:]
script = json.loads(Path(__file__).with_suffix(".json").read_text())
names = ("REEF_RECIPE_SRC_TOKEN", "REEF_RECIPE_TESTS_TOKEN", "E2B_API_KEY", "HARBOR_TELEMETRY")
Path(script["record_path"]).write_text(json.dumps({{"arguments": arguments, "env": {{n: os.environ.get(n) for n in names}}}}))
if script.get("exit_code"):
    sys.stdout.write(script["stdout"])
    sys.stderr.write(script["stderr"])
    sys.exit(script["exit_code"])
trial = Path(arguments[arguments.index("-o") + 1]) / "job" / "trial"
(trial / "verifier").mkdir(parents=True)
(trial / "result.json").write_text(script["result"])
for relative, text in script.get("files", {{}}).items():
    (trial / relative).parent.mkdir(parents=True, exist_ok=True)
    (trial / relative).write_text(text)
'''


def fake_harbor(tmp_path: Path, **script: object) -> tuple[str, Path]:
    """Write the stand-in harbor with ``script`` and return its path and the file it records its run in."""
    path = tmp_path / "bin" / "harbor"
    path.parent.mkdir(parents=True)
    path.write_text(FAKE_HARBOR.format(python=sys.executable))
    record_path = tmp_path / "run.json"
    path.with_suffix(".json").write_text(json.dumps({"record_path": str(record_path), **script}))
    path.chmod(0o755)
    return str(path), record_path


def round_task(tmp_path: Path, *, tests: bool = True) -> tuple[RoundTask, RecipeManifest]:
    """Write a recipe with a carry path and one secret, and the task of its round 0."""
    recipe = tmp_path / "recipe"
    (recipe / "environment").mkdir(parents=True)
    (recipe / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (recipe / "src").mkdir()
    (recipe / "src" / "run.sh").write_text("#!/bin/bash\n")
    manifest_text = (
        'schema: reef.recipe/1\nname: demo\nversion: "1"\nsrc: {entry: src/run.sh, timeout_sec: 60, secrets: [E2B_API_KEY]}\n'
        "carry: [/workspace/notes, /workspace/missing]\n"
    )
    if tests:
        (recipe / "tests").mkdir()
        (recipe / "tests" / "test.sh").write_text("#!/bin/bash\n")
        manifest_text += "tests: {entry: tests/test.sh, timeout_sec: 60}\n"
    (recipe / "recipe.yml").write_text(manifest_text)
    manifest = read_recipe_manifest(recipe)
    context = RoundContext("demo", "1", 0, 1, None, None, {}, manifest.budget)
    task = write_round_task(
        recipe, manifest, context, RoundNetwork("http://api.test", "http://api.test/models"), tmp_path / "round"
    )
    return task, manifest


def run_round(tmp_path: Path, harbor: str, task: RoundTask, manifest: RecipeManifest) -> RoundTrial:
    """Run ``task`` as a trial of the stand-in ``harbor``, with its jobs and the recipe's one secret."""
    return run_round_trial(
        task,
        manifest,
        TOKENS,
        tmp_path / "jobs",
        harbor=harbor,
        timeout_seconds=30,
        environment="docker",
        secrets={"E2B_API_KEY": "e2b-key"},
    )


TOKENS = RoundTokens(src="src-token", tests="tests-token")
DECISION = json.dumps({"activate": "art-1", "reason": "first version", "feedback": {"improved": True}})


@pytest.mark.integration
def test_a_round_gives_harbor_the_tokens_and_secrets_and_reads_the_decision(tmp_path, monkeypatch):
    monkeypatch.delenv("REEF_RECIPE_SRC_TOKEN", raising=False)
    monkeypatch.delenv("HARBOR_TELEMETRY", raising=False)
    task, manifest = round_task(tmp_path)
    files = {"verifier/decision.json": DECISION, "artifacts/workspace/notes/idea.md": "lower the lr\n"}
    harbor, record_path = fake_harbor(tmp_path, result=trial_result(rewards={"reward": 0.7}), files=files)

    with pytest.raises(ValueError, match=r"needs the secrets \['E2B_API_KEY'\]"):
        run_round_trial(task, manifest, TOKENS, tmp_path / "jobs", harbor=harbor, timeout_seconds=30)
    assert not record_path.exists()
    trial = run_round(tmp_path, harbor, task, manifest)

    record = json.loads(record_path.read_text())
    assert record["arguments"] == [
        *("run", "-p", str(task.directory), "-a", "oracle", "-e", "docker"),
        *("-o", str(tmp_path / "jobs"), "-n", "1", "--yes"),
    ]
    assert record["env"] == {
        "REEF_RECIPE_SRC_TOKEN": "src-token",
        "REEF_RECIPE_TESTS_TOKEN": "tests-token",
        "E2B_API_KEY": "e2b-key",
        "HARBOR_TELEMETRY": "0",
    }
    assert trial.src_error is None
    assert trial.check is not None and (trial.check.activate, trial.check.reward) == ("art-1", 0.7)
    # Only the carry path that the trial left is carried.
    assert trial.carried == {PurePosixPath("/workspace/notes"): trial.trial_directory / "artifacts/workspace/notes"}


@pytest.mark.integration
def test_a_round_without_tests_runs_with_verification_off_and_has_no_check(tmp_path, monkeypatch):
    monkeypatch.setenv("HARBOR_TELEMETRY", "1")
    task, manifest = round_task(tmp_path, tests=False)
    # Even if a runner writes a valid decision, a round without tests cannot authorize activation.
    files = {"verifier/decision.json": DECISION, "artifacts/workspace/notes/next.txt": "retry"}
    harbor, record_path = fake_harbor(tmp_path, result=trial_result(rewards={"reward": 1.0}), files=files)

    trial = run_round(tmp_path, harbor, task, manifest)

    record = json.loads(record_path.read_text())
    assert record["env"]["HARBOR_TELEMETRY"] == "1"
    assert record["arguments"][-2:] == ["--yes", "--disable-verification"]
    assert trial.check is None and trial.src_error is None
    assert (trial.trial_directory / "verifier" / "decision.json").read_text() == DECISION
    assert set(trial.carried) == {PurePosixPath("/workspace/notes")}
    assert (trial.carried[PurePosixPath("/workspace/notes")] / "next.txt").read_text() == "retry"


@pytest.mark.unit
def test_a_failed_src_is_the_round_error(tmp_path):
    task, manifest = round_task(tmp_path)
    timeout = trial_result(error="src ran 60 s")
    harbor, _ = fake_harbor(tmp_path, result=timeout)
    trial = run_round(tmp_path, harbor, task, manifest)
    assert trial.src_error == "AgentTimeoutError: src ran 60 s"
    assert trial.check is not None and trial.check.activate is None

    files = {"agent/exit-code.txt": "2\n", "agent/oracle.txt": "training\nKeyError: 'lr'\n"}
    # Harbor's own error of the exit names the code alone; the round names what the script printed last.
    exited = trial_result(error="Oracle solution exited with code 2", error_type="NonZeroAgentExitCodeError")
    harbor, _ = fake_harbor(tmp_path / "second", result=exited, files=files)
    trial = run_round(tmp_path / "second", harbor, task, manifest)
    assert trial.src_error == "src exited 2: KeyError: 'lr'"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stdout", "stderr", "expected"),
    [
        ("", " \n", ""),
        # Harbor 0.30 prints its own errors on stdout, with an empty stderr.
        ("Unknown option 'task_directory'.\n", "", "stdout: Unknown option 'task_directory'."),
        ("table", " docker daemon is not running\n", "docker daemon is not running | stdout: table"),
        ("", "prefix" + "x" * 500, "x" * 500),
        ("prefix" + "é" * 500, "prefix" + "y" * 500, "y" * 500 + " | stdout: " + "é" * 500),
    ],
    ids=["blank", "stdout", "both", "stderr-tail", "both-tails"],
)
def test_a_failed_harbor_run_reports_the_end_of_both_streams(tmp_path, stdout, stderr, expected):
    task, manifest = round_task(tmp_path)
    harbor, _ = fake_harbor(tmp_path, exit_code=3, stdout=stdout, stderr=stderr)
    with pytest.raises(RoundTrialError) as failure:
        run_round(tmp_path, harbor, task, manifest)
    assert str(failure.value) == f"the round's Harbor run exited 3: {expected}"


@pytest.mark.unit
def test_an_error_of_harbors_command_line_reads_as_a_plain_traceback():
    """Harbor's command line is a Typer application, which draws an error in a box unless its environment refuses."""
    program = "import typer\ndef run():\n    raise ModuleNotFoundError('no dockerfile_parse')\ntyper.run(run)"
    run = subprocess.run(
        [sys.executable, "-c", program], env=harbor_environment(), capture_output=True, text=True, check=False
    )
    assert run.returncode == 1
    text = failure_output(run.stdout, run.stderr)
    assert text.endswith("ModuleNotFoundError: no dockerfile_parse") and "│" not in text


@pytest.mark.unit
def test_a_round_reads_relative_paths_against_the_working_directory(tmp_path, monkeypatch):
    task, manifest = round_task(tmp_path)
    _, record_path = fake_harbor(tmp_path, result=trial_result(rewards={"reward": 1.0}))
    monkeypatch.chdir(tmp_path)
    relative_task = RoundTask(Path("round"), task.runs_tests)

    trial = run_round_trial(
        relative_task,
        manifest,
        TOKENS,
        Path("jobs"),
        harbor="bin/harbor",
        timeout_seconds=30,
        environment="docker",
        secrets={"E2B_API_KEY": "k"},
    )

    arguments = json.loads(record_path.read_text())["arguments"]
    assert arguments[arguments.index("-p") + 1] == str(tmp_path / "round")
    assert arguments[arguments.index("-o") + 1] == str(tmp_path / "jobs")
    assert trial.trial_directory == tmp_path / "jobs" / "job" / "trial"


@pytest.mark.unit
def test_a_harbor_that_cannot_start_is_a_round_trial_error(tmp_path):
    task, manifest = round_task(tmp_path)
    with pytest.raises(RoundTrialError, match="Harbor did not start"):
        run_round(tmp_path, str(tmp_path / "no-harbor"), task, manifest)


# Fixes: f4017b050
@pytest.mark.unit
@settings(max_examples=15, deadline=None)
@given(st.integers(1, 125), st.lists(st.text("abc xyz", min_size=1, max_size=15), max_size=8))
def test_exit_diagnostic_preserves_the_last_nonblank_script_line(code, lines):
    from reef.execution.sandbox.round_trial import read_round_trial

    with TemporaryDirectory() as directory:
        root = Path(directory)
        _, manifest = round_task(root, tests=False)
        trial = root / "jobs/job/trial"
        (trial / "agent").mkdir(parents=True)
        (trial / "agent/exit-code.txt").write_text(f"{code}\n")
        (trial / "agent/oracle.txt").write_text("\n".join([*lines, "  ", ""]))
        (trial / "result.json").write_text(
            trial_result(error=f"Oracle solution exited with code {code}", error_type="NonZeroAgentExitCodeError")
        )
        last = next((line.strip() for line in reversed(lines) if line.strip()), "no output")
        assert read_round_trial(root / "jobs", manifest, runs_tests=False).src_error == f"src exited {code}: {last}"
