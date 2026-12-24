"""How far the recipe run of the drivers' scenario has trained; ``run.py`` and ``stream.py`` wait on it.

Each job of the recipe is one optimizer step and makes one version. The round after the job proposes the version, and
Reef serves it when it decides that round. So a step is done here when its version serves, not when its job ends.
"""

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

#: The Reef that ``run.sh`` starts, with the token that it makes, and the drivers' scenario.
SERVICE_URL = "http://127.0.0.1:8900"
SCENARIO = "sao-smoke"


def read_scenario(path: str) -> dict[str, Any] | None:
    """The JSON answer of ``/reef/scenarios/<SCENARIO>/<path>``, or None while Reef is busy (a timeout or a 503).

    ``RuntimeError`` when Reef is gone or refuses the request: waiting does not help then.
    """
    request = urllib.request.Request(
        f"{SERVICE_URL}/reef/scenarios/{SCENARIO}/{path}",
        headers={"Authorization": f"Bearer {os.environ['REEF_TOKEN']}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code == 503:
            return None
        raise RuntimeError(f"Reef refused to read {path} of {SCENARIO}: HTTP {error.code}") from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            raise RuntimeError("The Reef server is not reachable") from error
        return None
    except TimeoutError:
        return None


def served_steps(artifacts: Sequence[dict[str, Any]], status: dict[str, Any]) -> int | None:
    """How many trained versions served, from the rows of the ``artifacts`` route and the ``inference/status`` answer.

    A version that waits for its round does not count. None while the engines do not answer with the active version.
    """
    active = [row["artifact_id"] for row in artifacts if row["active"]]
    if status["state"] != "ready" or status["artifact_id"] not in active:
        return None
    return sum(1 for row in artifacts if row["operation"] == "training" and row["activated"])


def training_step_count() -> int | None:
    """The trained versions of the scenario that served so far, or None while Reef is busy or loads a version."""
    listed = read_scenario("artifacts")
    status = read_scenario("inference/status")
    return None if listed is None or status is None else served_steps(listed["artifacts"], status)


def failed_rounds() -> dict[tuple[str, int], str]:
    """The error of each failed job among the newest rounds of the running recipe run, by run and round.

    ``RuntimeError`` when no recipe run trains the scenario.
    """
    listed = read_scenario("recipe-runs")
    if listed is None:
        return {}
    running = [run["run_id"] for run in listed["runs"] if run["state"] == "running"]
    if not running:
        ended = "; ".join(f"run {run['run_id']} {run['state']}: {run['reason']}" for run in listed["runs"])
        raise RuntimeError(f"No recipe run trains {SCENARIO} ({ended or 'it has no run'})")
    run = read_scenario(f"recipe-runs/{running[0]}")
    return {
        (running[0], played["round"]): played["training"]["error"]
        for played in ([] if run is None else run["rounds"])
        if played["training"] is not None and played["training"]["state"] == "failed"
    }


class TrainingProgress:
    """The steps that the recipe run trains from now on: a scenario of an earlier start already has versions.

    Making one blocks until the engines answer the scenario. They start after Reef does, and refuse calls before.
    """

    def __init__(self, timeout_s: float, poll_s: float) -> None:
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.base = self.first_count()
        self.known_failures = failed_rounds()

    def first_count(self) -> int:
        """The count once the scenario serves; ``TimeoutError`` when it does not within the timeout."""
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            count = training_step_count()
            if count is not None:
                return count
            time.sleep(self.poll_s)
        raise TimeoutError(f"{SCENARIO} does not serve within {self.timeout_s:.0f}s")

    def wait(self, expected: int) -> None:
        """Block until ``expected`` steps since the start serve.

        ``RuntimeError`` when a job failed since the start, for its rollouts do not train again, or when the recipe
        run ended.
        """
        deadline = time.time() + self.timeout_s
        trained = None
        while time.time() < deadline:
            count = training_step_count()
            if count is not None:
                trained = count - self.base
                if trained >= expected:
                    print(f"    trained: {trained}/{expected} steps served", flush=True)
                    return
            failures = [error for key, error in failed_rounds().items() if key not in self.known_failures]
            if failures:
                raise RuntimeError(f"A training job failed: {failures[0]}")
            time.sleep(self.poll_s)
        raise TimeoutError(f"Only {trained}/{expected} training steps served within {self.timeout_s:.0f}s")
