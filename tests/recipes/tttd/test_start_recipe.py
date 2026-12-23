"""``start_recipe.py`` of the examples starts a run of the TTT-Discover recipe directory, or keeps the running one."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.recipes.tttd.served_training import GRID, MODEL, SCENARIO, ServedTraining
from tests.support.round_scripts import TOKEN

from recipes.tttd.examples import start_recipe
from recipes.tttd.examples.start_recipe import running_run, wait_for_first_round
from reef.deploy.recipe_cli import ReefServer


@pytest.mark.integration
def test_a_restart_keeps_the_running_run_and_an_ended_run_is_not_started_again(training: ServedTraining) -> None:
    server = ReefServer(training.url, TOKEN)
    (run,) = server.call("GET", start_recipe.runs_path(SCENARIO))["runs"]
    assert run["config"].items() >= GRID.items()

    assert running_run(server, SCENARIO, MODEL, GRID) == run["run_id"]

    # The run keeps its config, so a changed file would have no effect.
    options = {"job_parameters": {"options": {"lr": 1e-5}}}
    with pytest.raises(SystemExit, match=r"another config, which it keeps: restore \['job_parameters'\]"):
        running_run(server, SCENARIO, MODEL, {**GRID, **options})
    # A key that the file no longer sets has the recipe's own value again.
    with pytest.raises(SystemExit, match=r"restore \['rollouts_per_group'\]"):
        running_run(server, SCENARIO, MODEL, {"groups_per_step": GRID["groups_per_step"]})

    server.call("POST", f"{start_recipe.runs_path(SCENARIO)}/{run['run_id']}/stop")
    with pytest.raises(SystemExit, match=r"ended \(stopped: .*use a new state directory"):
        running_run(server, SCENARIO, MODEL, GRID)
    with pytest.raises(SystemExit, match=r"ended \(stopped: "):
        wait_for_first_round(server, SCENARIO, run["run_id"], timeout_s=10, poll_s=0.05)


@pytest.mark.integration
def test_a_first_round_that_does_not_end_stops_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    served = ServedTraining(tmp_path, monkeypatch)
    try:
        server = ReefServer(served.url, TOKEN)
        # The recipe's script refuses this grid, so each attempt of the first round fails.
        run_id = running_run(server, SCENARIO, MODEL, {"groups_per_step": 1, "rollouts_per_group": 2})
        with pytest.raises(SystemExit, match=f"scenario '{SCENARIO}'"):
            wait_for_first_round(server, SCENARIO, run_id, timeout_s=5, poll_s=0.05)
    finally:
        served.close()
