"""Stream single rollouts of many problems through Reef, N in flight, the paper's way.

SAO (arXiv:2607.07508, §4.1) trains with a batch of 128 rollouts and a group
size of 1: every rollout in a step comes from a different prompt, and a rollout
joins the next step the moment it is scored, without waiting for siblings. The
Harbor loop in ``run.py`` is the smallest possible instance of that (six
rollouts of one problem, one optimizer step each) and is meant as a smoke
test. This driver is the paper's shape at the two-node budget of serve-30b.yaml: it
keeps ``IN_FLIGHT`` requests open at all times, each on a problem drawn from a
training pool, grades each completion with the same strict rule the Harbor
verifier uses, and reports the score against that rollout's receipt. Reef
trains whenever ``training.config.global_batch_size`` reports have accumulated.

Problems come from a JSONL file with ``problem_idx``, ``problem`` and ``gold``
columns (``export_problems.py`` writes it from the Hugging Face dump). The
held-out indices are never served, so a later evaluation on them measures
generalization rather than memorization.

Environment:
  SAO_PROBLEMS      path to the problems JSONL (required)
  SAO_HOLDOUT       comma-separated problem_idx values to exclude (default: none)
  SAO_POOL          optional comma-separated problem_idx values to train on
  SAO_IN_FLIGHT     concurrent rollouts (default 8; the paper-shaped runs keep at
                    least the recipe batch size in flight)
  SAO_BUDGET        total scored rollouts before the driver stops (default 320)
  SAO_MAX_TOKENS    generation window per rollout (default 61440)
  SAO_RECORDS_PATH  where one JSON line per scored rollout is appended
  SAO_SEED          sampling seed for the problem order (default 0)
  SAO_BATCH         rollouts per optimizer step (the global batch size); the
                    driver waits for BUDGET // SAO_BATCH training snapshots
                    before exiting, so the stack is not torn down mid-step
  SAO_TRAIN_DRAIN_TIMEOUT_S  how long to wait for that drain (default 14400)
  SAO_PROGRESS_FILE  optional file holding the number of optimizer steps done
                    (written by whoever can see the trainer's checkpoints); with
                    it the driver keeps at most SAO_AHEAD batches (default 3)
                    generated beyond the trained ones, so engines do not run
                    far ahead of a slower trainer and pile up stale rollouts
  SAO_STALL_S       seconds without trainer progress before the pacer releases
                    one extra batch (default 2700). Must exceed the step time,
                    or the pacer releases batches the trainer will drop as stale
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from reef_client import ReefClient, ReefClientError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness.grader import answers_equal, extract_answer

SERVICE_URL = "http://127.0.0.1:8900"
TOKEN = "reef-local"
SCENARIO = "sao-smoke"
RECIPE = "sao"

IN_FLIGHT = int(os.environ.get("SAO_IN_FLIGHT", "8"))
BUDGET = int(os.environ.get("SAO_BUDGET", "320"))
MAX_TOKENS = int(os.environ.get("SAO_MAX_TOKENS", "61440"))
RECORDS_PATH = Path(os.environ.get("SAO_RECORDS_PATH", "work/records/stream.jsonl"))
SEED = int(os.environ.get("SAO_SEED", "0"))
BATCH = int(os.environ.get("SAO_BATCH", "1"))
TRAIN_DRAIN_TIMEOUT_S = int(os.environ.get("SAO_TRAIN_DRAIN_TIMEOUT_S", "14400"))
PROGRESS_FILE = os.environ.get("SAO_PROGRESS_FILE")
AHEAD = int(os.environ.get("SAO_AHEAD", "3"))
STALL_S = int(os.environ.get("SAO_STALL_S", "2700"))
MAX_FAILURE_STREAK = 24
FAILURE_PAUSE_S = 60
INSTRUCTION_SUFFIX = "\n\nPut your final answer within \\boxed{}."
#: A failed request, or a completion without the fields the grader reads; the prompt is retried later.
ROLLOUT_FAILURES = (ReefClientError, OSError, KeyError, IndexError, TypeError)

records_lock = threading.Lock()


def load_problems() -> list[dict]:
    path = os.environ.get("SAO_PROBLEMS")
    if not path:
        raise SystemExit("SAO_PROBLEMS must point at the problems JSONL")
    with open(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    holdout = {int(x) for x in os.environ.get("SAO_HOLDOUT", "").split(",") if x.strip()}
    pool_env = os.environ.get("SAO_POOL", "").strip()
    pool = {int(x) for x in pool_env.split(",") if x.strip()} if pool_env else None
    selected = [r for r in rows if r["problem_idx"] not in holdout and (pool is None or r["problem_idx"] in pool)]
    if not selected:
        raise SystemExit("the training pool is empty after applying SAO_HOLDOUT/SAO_POOL")
    return selected


def problem_order(problems: list[dict], budget: int) -> list[dict]:
    """Uniform without replacement within an epoch, reshuffled each epoch."""
    rng = random.Random(SEED)
    order: list[dict] = []
    while len(order) < budget:
        epoch = list(problems)
        rng.shuffle(epoch)
        order.extend(epoch)
    return order[:budget]


def artifacts() -> list[dict] | None:
    """The scenario's artifacts, newest first, or None while the service cannot answer."""
    request = urllib.request.Request(
        f"{SERVICE_URL}/reef/scenarios/{SCENARIO}/artifacts", headers={"Authorization": f"Bearer {TOKEN}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())["artifacts"]
    except (urllib.error.URLError, TimeoutError):
        return None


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
    """The scenario's training steps so far, or None while the service cannot answer."""
    request = urllib.request.Request(f"{SERVICE_URL}/reef/status", headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError):
        return None
    return trained_steps(payload["scenarios"].get(SCENARIO))


def serving_artifact() -> str | None:
    """The active artifact ID observed before submitting a rollout."""
    rows = artifacts()
    return next((str(row["artifact_id"]) for row in rows or () if row["active"]), None)


class TrainerPacer:
    """Hold new submissions while more than AHEAD batches are out beyond the trainer.

    Reef drops rollouts that exceed recipe.samples.max_artifact_lag, and the driver
    cannot see that, so an idle trainer (no progress for STALL_S) releases one
    batch of credit; otherwise a burst of dropped rollouts would deadlock.
    """

    def __init__(self, progress_file: str | None) -> None:
        self.progress_file = progress_file
        self.started_at = time.time()
        self.credit = 0

    def trained_steps(self) -> tuple[int, float] | None:
        """(steps done, seconds since the progress file last changed); None when pacing is off."""
        if not self.progress_file:
            return None
        try:
            with open(self.progress_file) as handle:
                steps = int(handle.read().strip() or 0)
            return steps, time.time() - os.path.getmtime(self.progress_file)
        except (OSError, ValueError):
            return 0, time.time() - self.started_at  # no file yet: pace from zero, count idleness from launch

    def wait(self, completed: int) -> None:
        """Block until one more rollout fits within AHEAD batches of the trainer's progress."""
        while True:
            progress = self.trained_steps()
            if progress is None:
                return
            steps, idle = progress
            if completed < (steps + 1 + AHEAD) * BATCH + self.credit:
                return
            if idle > STALL_S:
                self.credit += BATCH
                print(f"pace: trainer idle {idle:.0f}s at step {steps}; releasing one more batch", flush=True)
                continue
            time.sleep(10)


def wait_for_training(expected: int) -> None:
    """Block until ``expected`` training commits exist, so the last step is not cut off."""
    deadline = time.time() + TRAIN_DRAIN_TIMEOUT_S
    trained = None
    while time.time() < deadline:
        trained = training_step_count()
        if trained is not None and trained >= expected:
            print(f"trained: {trained}/{expected} steps committed", flush=True)
            return
        time.sleep(15)
    raise TimeoutError(f"Only {trained}/{expected} steps trained within {TRAIN_DRAIN_TIMEOUT_S}s")


def one_rollout(client: ReefClient, model: str, problem: dict, position: int) -> dict:
    started = time.time()
    artifact_id = serving_artifact()
    response, receipt = client.inference_with_record(
        SCENARIO,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": problem["problem"] + INSTRUCTION_SUFFIX}],
            "max_tokens": MAX_TOKENS,
            "temperature": 1.0,
            "top_p": 1.0,
        },
    )
    completion = response["choices"][0]["message"]["content"]
    predicted = extract_answer(completion)
    score = 1.0 if answers_equal(str(problem["gold"]), predicted) else 0.0
    client.report(SCENARIO, {"score": score, "references": [receipt]}, recipe=RECIPE)
    record = {
        "position": position,
        "problem_idx": problem["problem_idx"],
        "score": score,
        "predicted": predicted,
        "gold": str(problem["gold"]),
        "serving_artifact_id": artifact_id,
        "agent_record_id": receipt,
        "prompt_tokens": response["usage"]["prompt_tokens"],
        "completion_tokens": response["usage"]["completion_tokens"],
        "finish_reason": response["choices"][0].get("finish_reason"),
        "seconds": round(time.time() - started, 1),
        "recorded_at": time.time(),
    }
    with records_lock:
        RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RECORDS_PATH, "a") as out:
            out.write(json.dumps(record) + "\n")
    print(
        f"[{RECIPE} {position}] idx={problem['problem_idx']} score={score:.0f} "
        f"tokens={record['completion_tokens']} artifact_id={artifact_id} predicted={predicted!r}",
        flush=True,
    )
    return record


def main() -> None:
    problems = load_problems()
    order = problem_order(problems, BUDGET)
    client = ReefClient(SERVICE_URL, token=TOKEN, timeout_s=7200)
    # The inference routes serve only a scenario that exists: create it before the first rollout.
    client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
    model = os.environ.get("SAO_MODEL_NAME", "reef")  # the name run.py sends; Reef's SGLang serves it
    pacer = TrainerPacer(PROGRESS_FILE)
    print(
        f"pool={len(problems)} problems, budget={BUDGET}, in_flight={IN_FLIGHT}, max_tokens={MAX_TOKENS}", flush=True
    )

    done = 0
    failures = 0
    streak = 0
    problems_by_future: dict[Future, dict] = {}

    def settle(futures) -> list[dict]:
        """Count finished rollouts; a failure is retried later rather than spent from the budget."""
        nonlocal done, failures, streak
        retry = []
        for future in futures:
            problem = problems_by_future.pop(future)
            try:
                future.result()
            except ROLLOUT_FAILURES as error:
                failures += 1
                streak += 1
                retry.append(problem)
                print(f"rollout failed: {type(error).__name__}: {error}", flush=True)
            else:
                done += 1
                streak = 0
        if streak >= MAX_FAILURE_STREAK:
            raise SystemExit(f"{streak} rollouts failed in a row; the serving stack is down")
        if retry:
            time.sleep(FAILURE_PAUSE_S)  # give the engine time to come back before re-sending
        return retry

    with ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:
        pending: set[Future] = set()
        queue = list(order)
        position = 0
        while done < BUDGET:
            while len(pending) < IN_FLIGHT and queue:
                pacer.wait(done)  # the in-flight set stays full while the trainer catches up
                problem = queue.pop(0)
                future = pool.submit(one_rollout, client, model, problem, position)
                problems_by_future[future] = problem
                pending.add(future)
                position += 1
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            queue = settle(finished) + queue  # failed prompts go back to the front
    print(f"finished: {done} rollouts, {failures} failures", flush=True)
    wait_for_training(done // BATCH)


if __name__ == "__main__":
    main()
