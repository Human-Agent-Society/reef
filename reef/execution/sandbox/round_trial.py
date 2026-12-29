"""Run the Harbor task of one round of a recipe and read what the round left (RFC #2370).

``run_round_trial`` runs a task that ``reef.core.recipe_rounds.round_task.write_round_task`` wrote: Harbor's oracle
agent runs the ``src`` script, and Harbor's verifier runs the ``tests`` script in a separate container. The round's
tokens and the recipe's secrets reach Harbor only through the environment of the child process; Harbor puts them
into the scripts' environment from the ``${VARIABLE}`` values of ``task.toml``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from harbor.models.trial.result import TrialResult
from pydantic import ValidationError

from reef.core.recipe_rounds.manifest import RecipeManifest
from reef.core.recipe_rounds.round_result import read_round_check
from reef.core.recipe_rounds.round_task import SRC_TOKEN_VARIABLE, TESTS_TOKEN_VARIABLE, RoundTask
from reef.core.recipe_rounds.round_values import RoundCheckResult
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessRequest, ProcessScope, ProcessScopeClosedError
from reef.execution.sandbox.harbor_cli import failure_output, harbor_command, harbor_environment
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.round_output import SRC_OUTPUT_FILE, HiddenValues, read_output_end
from reef.protocol.base import ReefError

STOP_GRACE_SECONDS = 30.0
#: The most characters of the last output line of a failed ``src`` that the error keeps.
OUTPUT_LINE_CHARACTERS = 300


class RoundTrialError(ReefError):
    """A round's Harbor trial that left nothing to read: Harbor did not start, failed, timed out or was stopped."""


@dataclass(frozen=True)
class RoundTokens:
    """The two tokens of one round of a recipe.

    Values: ``src`` and ``tests`` are distinct non-empty strings: the recipe API token of each script for this round.
    Purpose: control makes them at the start of a round; ``run_round_trial`` gives them to Harbor.
    """

    src: str
    tests: str

    def __post_init__(self) -> None:
        if not self.src or not self.tests or self.src == self.tests:
            raise ValueError("a round has two distinct non-empty tokens")


@dataclass(frozen=True)
class RoundTrial:
    """What one round's Harbor trial left.

    Values: ``trial_directory`` is Harbor's directory of the trial. ``src_error`` describes how ``src`` failed (a
    non-zero exit with the last output line, or else the trial's exception), or is None when it ran to its end; a round
    with a ``src_error`` failed, and serves nothing. ``check`` is the decision of the tests, or None for a recipe
    without tests. ``carried`` maps each ``carry`` path that Harbor collected to its copy in the trial directory.
    Purpose: ``run_round_trial`` makes it; control decides the round from it and gives ``carried`` to the next round.
    """

    trial_directory: Path
    src_error: str | None
    check: RoundCheckResult | None
    carried: dict[PurePosixPath, Path]


def run_round_trial(
    round_task: RoundTask,
    manifest: RecipeManifest,
    tokens: RoundTokens,
    jobs_path: Path,
    *,
    harbor: str,
    timeout_seconds: float,
    environment: str = "e2b",
    secrets: Mapping[str, str] | None = None,
    task_images: TaskImages | None = None,
) -> RoundTrial:
    """Run ``round_task`` once with Harbor's oracle agent in the Harbor environment ``environment``.

    ``secrets`` holds a value for each name of ``manifest.src.secrets`` and no other. The child process gets this
    process's environment with the two tokens and the secrets added, so that the environment's credentials also
    reach Harbor. A task without tests runs with verification off. ``jobs_path`` must not exist; Harbor writes the
    job there. Raise ``ValueError`` for missing or unknown secrets, and ``RoundTrialError`` when Harbor exits with an
    error, does not start, runs longer than ``timeout_seconds``, is stopped, or writes no readable trial result.
    Relative paths, and a relative ``harbor`` path, are read against this process's working directory.
    """
    secrets = dict(secrets or {})
    if set(secrets) != set(manifest.src.secrets):
        raise ValueError(f"the round needs the secrets {sorted(manifest.src.secrets)}, and got {sorted(secrets)}")
    # Harbor runs in the task directory, so every path it gets is absolute.
    task_directory, jobs_path = round_task.directory.absolute(), jobs_path.absolute()
    if "/" in harbor:
        harbor = str(Path(harbor).absolute())
    if jobs_path.exists():
        raise ValueError(f"the jobs directory {jobs_path} already exists")
    options = ["--yes"] + ([] if round_task.runs_tests else ["--disable-verification"])
    command = harbor_command(
        harbor,
        task_directory,
        "oracle",
        jobs_path,
        environment=environment,
        task_images=task_images,
        options=options,
    )
    scope = CURRENT_PROCESS_SCOPE.get() or ProcessScope()
    child_environment = (
        harbor_environment() | secrets | {SRC_TOKEN_VARIABLE: tokens.src, TESTS_TOKEN_VARIABLE: tokens.tests}
    )
    try:
        run = scope.run(
            ProcessRequest(
                argv=tuple(command),
                cwd=task_directory,
                env=child_environment,
                timeout_seconds=timeout_seconds,
                grace_seconds=STOP_GRACE_SECONDS,
            )
        )
    except ProcessScopeClosedError as exc:
        raise RoundTrialError("the process scope is closing; the round did not start") from exc
    except OSError as exc:
        raise RoundTrialError(f"Harbor did not start: {exc}") from exc
    if run.reason == "timed_out":
        raise RoundTrialError(f"the round's Harbor run did not finish within {timeout_seconds:g} s")
    if run.reason == "stopped":
        raise RoundTrialError("the round's Harbor run was stopped")
    if run.exit_code != 0:
        raise RoundTrialError(
            f"the round's Harbor run exited {run.exit_code}: {failure_output(run.stdout, run.stderr)}"
        )
    return read_round_trial(jobs_path, manifest, runs_tests=round_task.runs_tests)


def read_round_trial(jobs_path: Path, manifest: RecipeManifest, *, runs_tests: bool) -> RoundTrial:
    """What the round of ``manifest`` left in ``jobs_path``, the jobs directory of a Harbor run that ended.

    ``runs_tests`` is that of the round's task (``RoundTask``). Raise ``RoundTrialError`` when the directory does not
    hold one readable trial result.
    """
    results = sorted(jobs_path.glob("*/*/result.json"))
    if len(results) != 1:
        raise RoundTrialError(f"expected one trial result under {jobs_path}, found {len(results)}")
    trial_directory = results[0].parent
    try:
        trial = TrialResult.model_validate_json(results[0].read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise RoundTrialError(f"{results[0]} is not a readable Harbor trial result") from exc
    # A script that exits with an error leaves its exit code. Harbor also raises for it, with a message that names only
    # the code, so the last output line comes first: it is the script's own error.
    src_error = None
    exit_code_path = trial_directory / "agent" / "exit-code.txt"
    exit_code = exit_code_path.read_text(encoding="utf-8").strip() if exit_code_path.is_file() else "0"
    if exit_code not in ("", "0"):
        output = read_output_end(trial_directory / SRC_OUTPUT_FILE, HiddenValues())
        lines = [] if output is None else [line.strip() for line in output.text.splitlines() if line.strip()]
        last_line = lines[-1][-OUTPUT_LINE_CHARACTERS:] if lines else "no output"
        src_error = f"src exited {exit_code}: {last_line}"
    elif trial.exception_info is not None:
        src_error = f"{trial.exception_info.exception_type}: {trial.exception_info.exception_message}"
    carried = {
        path: trial_directory / "artifacts" / Path(*path.parts[1:])
        for path in manifest.carry
        if (trial_directory / "artifacts" / Path(*path.parts[1:])).exists()
    }
    check = read_round_check(trial_directory) if runs_tests else None
    return RoundTrial(trial_directory, src_error, check, carried)
