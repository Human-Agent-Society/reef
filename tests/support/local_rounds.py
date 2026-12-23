"""Run the rounds of recipe runs as Reef runs them, with a process on this host in place of Harbor's container.

``run_rounds`` starts the round worker of a dispatcher whose ``live`` keeps recipe sources. The round loop, the queue,
the recipe source, the round's task and its tokens are Reef's own; only ``run_round_trial`` is replaced by
``run_src``, which runs the script ``src`` of a task and no tests.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

import pytest
from tests.support.round_scripts import TOKEN
from tests.support.script_process import run_script

from reef.control.dispatcher import Dispatcher
from reef.control.recipe.rounds import worker as round_worker
from reef.control.recipe.rounds.worker import RoundTrialWorker
from reef.core.recipe_rounds.manifest import RecipeManifest
from reef.core.recipe_rounds.round_task import RoundTask
from reef.execution.sandbox.round_trial import RoundTokens, RoundTrial

#: The seconds between two steps of the round loop.
STEP_SECONDS = 0.1


def run_rounds(dispatcher: Dispatcher, url: str, work_directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the rounds that ``dispatcher`` queues until it closes. Their scripts reach its app at ``url``."""
    monkeypatch.setattr(round_worker, "run_round_trial", run_src)
    dispatcher.lifecycle.round_loop.interval_seconds = STEP_SECONDS
    dispatcher.lifecycle.round_loop.wake()
    dispatcher.workers.add(
        RoundTrialWorker(
            dispatcher.coordination.work_queue,
            sources=dispatcher.live.recipe_sources,
            tokens=(TOKEN,),
            recipe_api_url=url,
            served_url=None,
            serving=dispatcher.coordination.serving_requests,
            harbor="harbor",
            environment="docker",
            work_directory=work_directory,
            worker_id="rounds-test",
            environ={},
        )
    )


def run_src(
    task: RoundTask,
    manifest: RecipeManifest,
    tokens: RoundTokens,
    jobs_path: Path,
    *,
    harbor: str,
    timeout_seconds: float,
    environment: str,
    secrets: Mapping[str, str],
) -> RoundTrial:
    """Run ``src`` of ``task`` as a process with the environment variables that ``task.toml`` gives it."""
    if task.runs_tests or secrets:
        raise ValueError("this trial runs a recipe without tests and secrets")
    solution = task.directory / "solution"
    values = tomllib.loads((task.directory / "task.toml").read_text())["solution"]["env"]
    places = {"${REEF_RECIPE_SRC_TOKEN}": tokens.src, "/solution/": f"{solution}/"}
    for placeholder, value in places.items():
        values = {name: text.replace(placeholder, value) for name, text in values.items()}
    script = solution / "recipe" / manifest.src.entry
    finished = run_script([str(script)], env={**os.environ, **values}, timeout=timeout_seconds)
    error = None if finished.returncode == 0 else f"src exited {finished.returncode}: {finished.stderr}"
    return RoundTrial(jobs_path, error, None, {})
