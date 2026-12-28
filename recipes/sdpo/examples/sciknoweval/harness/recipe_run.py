"""The watch over the recipe's run, on the host while the stage runs in the task container.

The stage holds a client token, which does not open the routes of recipe runs. So the harness, which holds the service
token, ends the trial when no new artifact can come.
"""

from __future__ import annotations

import asyncio
from urllib.parse import quote

from reef_client import ReefClient, ReefClientError

#: The seconds between two reads of the recipe's run.
WATCH_INTERVAL_S = 30.0


def check_recipe_run(client: ReefClient, scenario: str) -> None:
    """``RuntimeError`` when no recipe run trains ``scenario``, or when a job of the run failed: the step's artifact
    never comes. An error of Reef that can pass, such as 503 or no answer, raises nothing."""
    path = f"/reef/scenarios/{quote(scenario, safe='')}/recipe-runs"
    try:
        running = [run for run in client.get(path)["runs"] if run["state"] == "running"]
        if not running:
            raise RuntimeError(f"no recipe run trains {scenario}")
        rounds = client.get(f"{path}/{running[0]['run_id']}")["rounds"]
    except ReefClientError as error:
        if error.status in (401, 403, 404):
            raise
        return
    except OSError:
        return  # no answer: the stage notices a service that is gone
    for played in rounds:
        training = played["training"]
        if training is not None and training["state"] == "failed":
            raise RuntimeError(f"training failed: {training['error']}")


async def watch_recipe_run(client: ReefClient, scenario: str) -> None:
    """``check_recipe_run`` again and again. It ends only with an error."""
    while True:
        await asyncio.to_thread(check_recipe_run, client, scenario)
        await asyncio.sleep(WATCH_INTERVAL_S)
