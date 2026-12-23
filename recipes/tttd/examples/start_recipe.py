"""Run the TTT-Discover recipe directory, ``recipes/tttd/recipe``, on the scenario of an example.

The ``run.sh`` of each example calls this script once Reef serves. It starts a run of the directory, as ``reef recipe
run`` does, and waits until the first round has run. The first round needs no report, so a deployment whose rounds
cannot start, or cannot reach Reef, stops here and not at the end of a search step.

A run goes on when Reef restarts, so the script leaves a run that is still running alone. Such a run
keeps the config that it started with, so the script stops when the config file changed. It does not start another
run after one that ended: a new run starts from the first report of the scenario, and would train its steps again.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
from pathlib import Path
from typing import Any

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.values import deep_merge
from reef.deploy.recipe_cli import ReefServer, run_recipe

RECIPE = Path(__file__).resolve().parents[1] / "recipe"
#: The seconds that the first round may take. It builds the recipe's image.
FIRST_ROUND_TIMEOUT_S = 1800.0
POLL_S = 5.0


def running_run(server: ReefServer, scenario: str, model: str, config: dict[str, Any]) -> str:
    """The ID of the run of ``scenario`` that is running: the one that Reef keeps, or a new one of the recipe."""
    # Creating a scenario that exists changes nothing.
    server.send("POST", "/reef/scenarios", {"name": scenario, "model": model})
    runs = server.call("GET", runs_path(scenario))["runs"]
    for run in runs:
        if run["state"] == "running":
            kept = run["config"]
            # As Reef makes the config of a new run: the config file over the recipe's own values.
            wanted = deep_merge(read_recipe_manifest(RECIPE).config, config)
            changed = sorted(key for key in {*wanted, *kept} if wanted.get(key) != kept.get(key))
            if changed:
                raise SystemExit(
                    f"the recipe of scenario {scenario!r} runs with another config, which it keeps: restore {changed} "
                    "in the config file or the recipe, or use a new state directory"
                )
            return run["run_id"]
    if runs:
        raise SystemExit(
            f"the recipe of scenario {scenario!r} ended ({describe(runs[-1])}); use a new state directory"
        )
    return run_recipe(server, scenario, RECIPE, model=model, config=config)["run_id"]


def wait_for_first_round(server: ReefServer, scenario: str, run_id: str, timeout_s: float, poll_s: float) -> None:
    """Return once the run has decided a round; exit with the run's reason when the run ended."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        run = server.call("GET", f"{runs_path(scenario)}/{run_id}")
        if run["state"] != "running":
            raise SystemExit(f"the recipe of scenario {scenario!r} ended ({describe(run)})")
        if any(round["decision"] is not None for round in run["rounds"]):
            return
        time.sleep(poll_s)
    raise SystemExit(f"no round of the recipe of scenario {scenario!r} ended after {timeout_s:g} s")


def runs_path(scenario: str) -> str:
    return f"/reef/scenarios/{urllib.parse.quote(scenario, safe='')}/recipe-runs"


def describe(run: dict[str, Any]) -> str:
    return f"{run['state']}: {run['reason']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", help="The scenario's name; a new one is created.")
    parser.add_argument("--url", default="http://127.0.0.1:8900", help="The Reef server (default: %(default)s).")
    parser.add_argument("--model", required=True, help="The model that a new scenario serves.")
    parser.add_argument("--config", type=Path, required=True, help="The JSON file of the run's config.")
    arguments = parser.parse_args()
    server = ReefServer(arguments.url, os.environ["REEF_TOKEN"])
    run_id = running_run(server, arguments.scenario, arguments.model, json.loads(arguments.config.read_text()))
    wait_for_first_round(server, arguments.scenario, run_id, FIRST_ROUND_TIMEOUT_S, POLL_S)
    print(f"the TTT-Discover recipe runs on scenario {arguments.scenario}: run {run_id}")


if __name__ == "__main__":
    main()
