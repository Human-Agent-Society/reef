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


def failed_jobs(client: ReefClient, scenario: str) -> dict[tuple[str, int], str] | None:
    """The error of each failed job among the newest rounds of the running recipe run, by run and round. None for an
    error of Reef that can pass, such as 503 or no answer. ``RuntimeError`` when no recipe run trains ``scenario``."""
    path = f"/reef/scenarios/{quote(scenario, safe='')}/recipe-runs"
    try:
        running = [run["run_id"] for run in client.get(path)["runs"] if run["state"] == "running"]
        if not running:
            raise RuntimeError(f"no recipe run trains {scenario}")
        rounds = client.get(f"{path}/{running[0]}")["rounds"]
    except ReefClientError as error:
        if error.status in (401, 403, 404):
            raise
        return None
    except OSError:
        return None  # no answer: the stage notices a service that is gone
    return {
        (running[0], played["round"]): played["training"]["error"]
        for played in rounds
        if played["training"] is not None and played["training"]["state"] == "failed"
    }


async def watch_recipe_run(client: ReefClient, scenario: str) -> None:
    """Read the recipe's run again and again. It ends only with an error: a job failed since the first answer, so the
    step's artifact never comes, or no recipe run trains ``scenario``. A stage that goes on after a crash may have
    older failed jobs. Its steps do not wait for them."""
    known = None
    while True:
        failed = await asyncio.to_thread(failed_jobs, client, scenario)
        if failed is not None:
            known = failed.keys() if known is None else known
            new = [error for job, error in failed.items() if job not in known]
            if new:
                raise RuntimeError(f"training failed: {new[0]}")
        await asyncio.sleep(WATCH_INTERVAL_S)
