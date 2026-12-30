"""One CEO-Bench rollout, trained while it is played.

    solve  — reef-eval runs the harbor/ task under our agent; the benchmark's
             bash agent plays the configured number of days with every model
             call served by Reef
    learn  — when a week ends, the agent reports that week's turns with the
             week's change in company value (cash plus the subscription
             run-rate over the weeks left); Reef's SAO recipe trains on the
             accepted turns while the agent is already playing the next
             week, and the engine serves the updated adapter
    verify — Harbor's verifier scores the finished run from its world.nmdb

This is test-time training: the policy adapts inside the rollout it is
scored on. ``CEOBENCH_SEED`` (default ``42``) and ``CEOBENCH_DAYS`` (default
``500``) pick the rollout. Replicates are independent runs from the base
model, one stack each: a Reef process trains one scenario for its lifetime,
so a second seed on the same stack would start from the first seed's adapter.
After the rollout the loop waits until no new trained version serves any more,
so the adapter on disk is the one the rollout ended with.
"""

import asyncio
import http.client
import os
import time
import urllib.error
from pathlib import Path

from reef_eval import Lab

from harness.report import ScenarioStatus

MODEL = "reef"  # model name the agent sends; Reef's SGLang serves it

HERE = Path(__file__).resolve().parent
SERVICE_URL = os.environ["REEF_SERVICE_URL"].rstrip("/")
SCENARIO = os.environ.get("REEF_SCENARIO", "ceobench-sao")
TOKEN = os.environ["REEF_TOKEN"]
SEED = int(os.environ.get("CEOBENCH_SEED", "42"))
DAYS = int(os.environ.get("CEOBENCH_DAYS", "500"))
#: Training is quiescent once the step count holds for this long: longer than one step and the recipe round that
#: proposes its version, or the drain would return while the rollout's last batch is still training.
TRAIN_QUIET_S = 900.0
#: Ceiling on waiting for one rollout's training steps before moving on with a warning.
TRAIN_DRAIN_TIMEOUT_S = 7200.0


#: The service is gone or rejecting requests; waiting cannot help.
SERVICE_GONE = -1


def training_step_count(steps: ScenarioStatus) -> int | None:
    """The trained versions that served so far; ``None`` while the service is busy or loads a version.

    A timeout, a lost connection and an HTTP status from 500 are "try again". A refused connection or an HTTP rejection
    is terminal: the stack is gone, or this loop is talking to something that is not its deployment.
    """
    try:
        return steps.served_steps()
    except urllib.error.HTTPError as error:
        return None if error.code >= 500 else SERVICE_GONE
    except urllib.error.URLError as error:
        return SERVICE_GONE if isinstance(error.reason, ConnectionRefusedError) else None
    except (OSError, http.client.HTTPException):
        return None


def wait_for_training() -> int:
    """Block until the count of trained versions that served stops moving; return that count.

    Only a read that gives the same count ``TRAIN_QUIET_S`` after the last change shows that training stopped. A read
    that fails, or that finds Reef loading a version, does not.
    """
    steps = ScenarioStatus(SERVICE_URL, SCENARIO, TOKEN)
    deadline = time.time() + TRAIN_DRAIN_TIMEOUT_S
    last, last_change = training_step_count(steps), time.time()
    while time.time() < deadline:
        if last == SERVICE_GONE:
            print("    WARNING: the Reef server is not reachable; skipping the training drain")
            return 0
        time.sleep(10)
        read_at = time.time()
        current = training_step_count(steps)
        if current is None:
            continue
        if current != last:
            last, last_change = current, time.time()
        elif read_at - last_change >= TRAIN_QUIET_S:
            return current
    print(f"    WARNING: training still moving after {TRAIN_DRAIN_TIMEOUT_S}s")
    return last or 0


async def main() -> None:
    lab = Lab(HERE / "work" / "lab")
    agent = {"name": "harness:HarborAgent", "model_name": MODEL, "kwargs": {"seed": SEED, "days": DAYS}}
    # The scenario is part of the rollout's identity: the untrained baseline and a trained
    # rollout on the same seed are two rows, not one recorded twice.
    row = await lab.run(str(HERE / "harbor"), agent, tags={"seed": SEED, "days": DAYS, "scenario": SCENARIO})
    print(f"seed {SEED}: reward {row.rewards}")
    if row.tags.get("error"):
        raise RuntimeError(f"Harbor trial failed: {row.tags['error']}")
    if os.environ.get("CEOBENCH_REPORTS", "1") == "0":
        print("    untrained: no reports posted")
        return
    print(f"    trained: {wait_for_training()} steps served")


asyncio.run(main())
