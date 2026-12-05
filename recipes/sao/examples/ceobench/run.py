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
After the rollout the loop waits for the scenario's version chain to stop
growing, so the adapter on disk is the one the rollout ended with.
"""

import asyncio
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from reef_eval import Lab

MODEL = "reef"  # model name the agent sends; Reef's SGLang serves it

HERE = Path(__file__).resolve().parent
SERVICE_URL = os.environ["REEF_SERVICE_URL"].rstrip("/")
SCENARIO = os.environ.get("REEF_SCENARIO", "ceobench-sao")
TOKEN = os.environ.get("REEF_TOKEN", "reef-local")
SEED = int(os.environ.get("CEOBENCH_SEED", "42"))
DAYS = int(os.environ.get("CEOBENCH_DAYS", "500"))
#: Training is quiescent once the step count holds for this long: longer than one
#: step, or the drain would return while the rollout's last batch is still training.
TRAIN_QUIET_S = 900.0
#: Ceiling on waiting for one rollout's training steps before moving on with a warning.
TRAIN_DRAIN_TIMEOUT_S = 7200.0


#: The service is gone or rejecting requests; waiting cannot help.
SERVICE_GONE = -1


def failed_step(scenario: dict | None) -> str | None:
    """The error of the scenario's last training job when it failed, otherwise None.

    ``finished_jobs`` counts a job that failed too (``JobLoopState`` in ``reef/train/jobs.py``).
    A failed job publishes no weights, so ``served_artifact_id`` stays on the artifact before it
    and the served-weights rule would count the failure as a trained step.
    """
    metrics = ((scenario or {}).get("last_training_commit") or {}).get("metrics") or {}
    job = metrics.get("training_job") or {}
    return job.get("error") or "" if job.get("event") == "failed" else None


def trained_steps(scenario: dict | None) -> int:
    """The training steps whose weights the engines serve.

    A job writes its submission, its checkpoint and its end as three commits, so ``commit_number``
    counts three per step and cannot be a step count. A step is trained once its job ended
    (``finished_jobs``) and the engines serve its weights: until ``served_artifact_id`` is the active
    weights artifact, the engines still answer from the step before, and a sampled week would measure
    weights that are being replaced. ``harness.report.trained_steps`` applies the same rule.
    """
    if scenario is None:
        return 0
    finished = scenario.get("finished_jobs")
    if finished is None:
        # No job loop: the scenario commits once per step, as it did before jobs existed.
        return int(scenario["commit_number"])
    finished = int(finished) - 1 if failed_step(scenario) is not None else int(finished)
    weights = (scenario.get("artifacts") or {}).get("weights") or {}
    served = scenario.get("served_artifact_id")
    return finished if served is not None and served == weights.get("active") else max(finished - 1, 0)


def training_step_count() -> int | None:
    """Training steps committed so far; ``None`` while the service is busy.

    The scenario's registry lock serializes status reads with training, so a
    timeout is "try again". A refused connection or an HTTP rejection is
    terminal: the stack is gone, or this loop is talking to something that is
    not its deployment.
    """
    request = urllib.request.Request(f"{SERVICE_URL}/reef/status", headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError:
        return SERVICE_GONE
    except urllib.error.URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            return SERVICE_GONE
        return None
    except TimeoutError:
        return None
    return trained_steps(payload["scenarios"].get(SCENARIO))


def wait_for_training() -> int:
    """Block until the training step count stops moving; return that count."""
    deadline = time.time() + TRAIN_DRAIN_TIMEOUT_S
    last, last_change = training_step_count(), time.time()
    while time.time() < deadline:
        if last == SERVICE_GONE:
            print("    WARNING: the Reef server is not reachable; skipping the training drain")
            return 0
        time.sleep(10)
        current = training_step_count()
        if current is not None and current != last:
            last, last_change = current, time.time()
        elif time.time() - last_change >= TRAIN_QUIET_S:
            return last or 0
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
    print(f"    trained: {wait_for_training()} steps committed")


asyncio.run(main())
