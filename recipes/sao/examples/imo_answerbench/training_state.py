"""How far the recipe run of the drivers' scenario has trained; ``run.py`` and ``stream.py`` wait on it.

Each job of the recipe is one optimizer step and makes one version. The round after the job proposes the version, and
Reef serves it when it decides that round. So a step is done here when its version serves, not when its job ends.
"""

import http.client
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
#: The seconds without a listener on Reef's port after which Reef is gone.
GONE_AFTER_S = 60
#: The seconds without a full answer, such as timeouts or HTTP 500, after which Reef no longer works. Reef answers these
#: reads also while it loads a version, so a load needs no time here. A busy host may still miss some reads: 20 minutes
#: is twice the step of the batch-128 runs, about 10 minutes with its load.
SILENT_AFTER_S = 1200
#: The seconds between two reads after which the first says nothing about the time to the second. A driver that waits
#: reads again sooner: one check is at most four requests of 30 s, and then a poll.
UNREAD_AFTER_S = 180


def read_scenario(path: str) -> dict[str, Any] | None:
    """The JSON answer of ``/reef/scenarios/<SCENARIO>/<path>``, or None for a read that failed for now: a timeout, a
    lost connection, or an HTTP status from 500.

    ``ConnectionRefusedError`` when nothing listens on Reef's port. ``RuntimeError`` when Reef refuses the request:
    another read does not help then.
    """
    request = urllib.request.Request(
        f"{SERVICE_URL}/reef/scenarios/{SCENARIO}/{path}",
        headers={"Authorization": f"Bearer {os.environ['REEF_TOKEN']}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code >= 500:
            return None
        raise RuntimeError(f"Reef refused to read {path} of {SCENARIO}: HTTP {error.code}") from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            raise error.reason from error
        return None
    except (OSError, http.client.HTTPException):
        return None


def served_steps(artifacts: Sequence[dict[str, Any]], status: dict[str, Any]) -> int | None:
    """How many trained versions served, from the rows of the ``artifacts`` route and the ``inference/status`` answer.

    A version that waits for its round does not count. None while the engines do not answer with the active version.
    """
    active = [row["artifact_id"] for row in artifacts if row["active"]]
    if status["state"] != "ready" or status["artifact_id"] not in active:
        return None
    return sum(1 for row in artifacts if row["operation"] == "training" and row["activated"])


def failed_rounds() -> dict[tuple[str, int], str] | None:
    """The error of each failed job among the newest rounds of the running recipe run, by run and round, or None while
    Reef is busy.

    ``RuntimeError`` when no recipe run trains the scenario.
    """
    listed = read_scenario("recipe-runs")
    if listed is None:
        return None
    running = [run["run_id"] for run in listed["runs"] if run["state"] == "running"]
    if not running:
        ended = "; ".join(f"run {run['run_id']} {run['state']}: {run['reason']}" for run in listed["runs"])
        raise RuntimeError(f"No recipe run trains {SCENARIO} ({ended or 'it has no run'})")
    run = read_scenario(f"recipe-runs/{running[0]}")
    if run is None:
        return None
    return {
        (running[0], played["round"]): played["training"]["error"]
        for played in run["rounds"]
        if played["training"] is not None and played["training"]["state"] == "failed"
    }


class TrainingProgress:
    """The steps that the recipe run trains from now on: a scenario of an earlier start already has versions.

    ``trained`` is the number of the versions that served since the start, as the last read gave it. Reef lists only the
    newest rounds of a run, so a driver calls ``check`` again and again while it works, and learns of each failed job.

    Making one blocks until the engines answer the scenario. They start after Reef does, and refuse calls before.
    """

    def __init__(self, timeout_s: float, poll_s: float) -> None:
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.trained = 0
        self.base: int | None = None
        self.known_failures: frozenset[tuple[str, int]] | None = None
        #: When the reads began to find no listener, and to give no full answer; None after a read that did not.
        self.refused_since: float | None = None
        self.silent_since: float | None = None
        self.read_at: float | None = None
        deadline = time.time() + self.timeout_s
        while self.base is None or self.known_failures is None:
            if time.time() >= deadline:
                raise TimeoutError(f"{SCENARIO} does not serve within {self.timeout_s:.0f}s")
            self.check()
            time.sleep(self.poll_s)

    def check(self) -> int:
        """``trained``, read again when the last read is ``poll_s`` old. A read that fails for a moment changes nothing.

        ``RuntimeError`` when a job failed since the start, for its rollouts do not train again, when the recipe run
        ended, when Reef refuses the read, when nothing listened on its port for ``GONE_AFTER_S``, or when it gave no
        full answer for ``SILENT_AFTER_S``. An answer that says that Reef loads a version is a full one.
        """
        now = time.time()
        if self.read_at is not None and now - self.read_at < self.poll_s:
            return self.trained
        if self.read_at is not None and now - self.read_at > UNREAD_AFTER_S:
            # The driver read nothing for a while, such as during a trial. That time says nothing about Reef.
            self.refused_since = self.silent_since = None
        self.read_at = now
        try:
            listed, status, failures = read_scenario("artifacts"), read_scenario("inference/status"), failed_rounds()
        except ConnectionRefusedError as error:
            self.refused_since = now if self.refused_since is None else self.refused_since
            if now - self.refused_since >= GONE_AFTER_S:
                raise RuntimeError("The Reef server is not reachable") from error
            return self.trained
        self.refused_since = None
        if failures is not None:
            self.note_failures(failures)
        if listed is None or status is None or failures is None:
            self.silent_since = now if self.silent_since is None else self.silent_since
            if now - self.silent_since >= SILENT_AFTER_S:
                raise RuntimeError(f"Reef gave no full answer about {SCENARIO} for {now - self.silent_since:.0f}s")
        else:
            self.silent_since = None
        count = None if listed is None or status is None else served_steps(listed["artifacts"], status)
        if count is not None:
            self.base = count if self.base is None else self.base
            self.trained = count - self.base
        return self.trained

    def note_failures(self, failures: dict[tuple[str, int], str]) -> None:
        """Take the first ``failures`` as those of before the start, and raise ``RuntimeError`` for a later one."""
        if self.known_failures is None:
            self.known_failures = frozenset(failures)
        new = [error for job, error in failures.items() if job not in self.known_failures]
        if new:
            raise RuntimeError(f"A training job failed: {new[0]}")

    def wait(self, expected: int) -> None:
        """Block until ``expected`` steps since the start serve, or raise what ``check`` raises; ``TimeoutError`` after
        ``timeout_s``."""
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            if self.check() >= expected:
                print(f"    trained: {self.trained}/{expected} steps served", flush=True)
                return
            time.sleep(self.poll_s)
        raise TimeoutError(f"Only {self.trained}/{expected} training steps served within {self.timeout_s:.0f}s")
