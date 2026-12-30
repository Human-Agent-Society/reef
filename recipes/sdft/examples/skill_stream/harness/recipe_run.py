"""The watch over the recipe's run, on the host while the stage runs in the task container.

The stage holds a client token, which does not open the routes of recipe runs. So the harness, which holds the service
token, ends the trial when no new artifact can come.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Collection
from urllib.parse import quote

from reef_client import ReefClient, ReefClientError

#: The seconds between two reads of the recipe's run.
WATCH_INTERVAL_S = 30.0
#: The seconds in which Reef must answer before the stage starts, and those between two tries.
FIRST_READ_TIMEOUT_S = 300.0
FIRST_READ_INTERVAL_S = 10.0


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


async def jobs_failed_before(client: ReefClient, scenario: str) -> frozenset[tuple[str, int]]:
    """The jobs that failed before the stage starts, by run and round. A stage that goes on after a crash may have some,
    and its steps do not wait for them.

    ``RuntimeError`` when no recipe run trains ``scenario``, or when Reef does not answer within
    ``FIRST_READ_TIMEOUT_S``: the stage must not start then, for a later failure could not be told from an old one."""
    deadline = time.monotonic() + FIRST_READ_TIMEOUT_S
    while True:
        failed = await asyncio.to_thread(failed_jobs, client, scenario)
        if failed is not None:
            return frozenset(failed)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Reef did not say within {FIRST_READ_TIMEOUT_S:.0f}s how the recipe run of {scenario} stands; "
                "the stage did not start"
            )
        await asyncio.sleep(min(FIRST_READ_INTERVAL_S, remaining))


async def watch_recipe_run(client: ReefClient, scenario: str, known: Collection[tuple[str, int]]) -> None:
    """Read the recipe's run again and again. It ends only with an error: a job that is not in ``known`` failed, so the
    step's artifact never comes, or no recipe run trains ``scenario``."""
    while True:
        failed = await asyncio.to_thread(failed_jobs, client, scenario)
        new = [error for job, error in (failed or {}).items() if job not in known]
        if new:
            raise RuntimeError(f"training failed: {new[0]}")
        await asyncio.sleep(WATCH_INTERVAL_S)
