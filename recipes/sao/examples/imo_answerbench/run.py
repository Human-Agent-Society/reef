"""The continual-learning loop, written out.

For each task, in order:

    solve  — reef-eval runs the task under our agent (six attempts, each an
             inference through Reef)
    verify — Harbor's isolated verifier scores every attempt
    learn  — the agent reports each score against its receipt; Reef's SAO
             recipe trains on the rollouts, and the *next* task is served
             by the updated weights

The ordering is the experiment: task N+1 measures what task N taught. That
only holds if task N's rollouts have actually trained before task N+1
starts, so after each rollout the loop blocks until the scenario's version
log carries one ``training`` step per scored rollout so far. Rollouts
are quick at this model size while a train step also saves a checkpoint and
publishes weights; without the barrier the rollout loop finishes ahead of
training and the process exit tears the stack down over a queue of
never-trained rollouts.
"""

import asyncio
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from reef_eval import Lab

MODEL = "reef"  # model name the agent sends; Reef's SGLang serves it

#: The drain below reads the same deployment the agent talks to. Copied from
#: harness/agent.py rather than imported, because the harness is installed on
#: its own into reef-eval's environment while run.py stays host-side.
SERVICE_URL = "http://127.0.0.1:8900"
TOKEN = "reef-local"
SCENARIO = "sao-smoke"
ROLLOUTS = 6

HERE = Path(__file__).resolve().parent
TASKS = ["imo-4", "imo-8", "imo-12"]
AGENT = {"name": "harness:HarborAgent", "model_name": MODEL}
#: Ceiling on waiting for one task's six training steps (checkpoint saves
#: and weight publishes included) before failing the run.
TRAIN_DRAIN_TIMEOUT_S = 1800

#: The service is gone or rejecting requests; waiting cannot help.
_SERVICE_GONE = -1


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
    weights artifact, the engines still answer from the step before, and a sample taken there
    measures weights that are being replaced.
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

    The scenario's registry lock serializes status reads with training, so
    this request legitimately stalls for the length of an in-flight train
    step (which includes a checkpoint save and a weight publish). A timeout
    is "try again", not an error. A refused connection or an HTTP rejection
    is terminal: the stack is gone or this loop is talking to something that
    is not its deployment, and waiting cannot change either.
    """
    request = urllib.request.Request(f"{SERVICE_URL}/reef/status", headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError:
        return _SERVICE_GONE  # answered and rejected: not our deployment
    except urllib.error.URLError as error:
        if isinstance(getattr(error, "reason", None), ConnectionRefusedError):
            return _SERVICE_GONE
        return None  # stalled behind a train step — try again
    except TimeoutError:
        return None
    return trained_steps(payload["scenarios"].get(SCENARIO))


def wait_for_training(expected: int) -> None:
    """Block until ``expected`` rollouts have each committed a training step."""
    deadline = time.time() + TRAIN_DRAIN_TIMEOUT_S
    trained = None
    while time.time() < deadline:
        trained = training_step_count()
        if trained == _SERVICE_GONE:
            raise RuntimeError("The Reef server is not reachable during the training drain")
        if trained is not None and trained >= expected:
            print(f"    trained: {trained}/{expected} rollouts committed")
            return
        time.sleep(10)
    raise TimeoutError(f"Only {trained}/{expected} rollouts trained within {TRAIN_DRAIN_TIMEOUT_S}s")


async def main():
    lab = Lab(HERE / "work" / "lab")
    for position, name in enumerate(TASKS):
        row = await lab.run(str(HERE / "harbor" / name), AGENT, tags={"position": position})
        print(f"[{position}] {name}: reward {row.rewards}")
        wait_for_training(expected=(position + 1) * ROLLOUTS)


if __name__ == "__main__":
    asyncio.run(main())
