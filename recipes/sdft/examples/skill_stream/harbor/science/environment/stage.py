"""One stage of the skill stream, run inside the task's container: train the served model on this task.

For each step of ``PROMPTS_PER_STEP`` training prompts, in the order
``skills.wave_schedule`` fixes from the seed:

    ask     — one chat completion per prompt through Reef at temperature 1.0:
              the student's on-policy sample, recorded with its tokens and
              log-probs
    report  — the dataset's demonstration as the report's ``teacher_context`` against
              that sample's receipt
    learn   — a round of the recipe trains one job on the step's reports, one
              optimizer step, and the next round serves the trained artifact;
              the loop waits until it serves, so the next step samples from
              the updated policy

Every ``EVAL_EVERY`` steps, and before the first, the stage submits its step
number to the task's judge, which scores the served model on both skills'
test splits and keeps the score log reef-eval turns into the learning curve.
The final submission, after the last step, is the stage's result.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import skills

TASK = json.loads((Path(__file__).with_name("task.json")).read_text())["task"]
EPOCHS = int(os.environ.get("SDFT_EPOCHS", "2"))
#: job_samples and global-batch-size of config.json, the config of the recipe's run: one step is one job.
PROMPTS_PER_STEP = 32
SEED = int(os.environ.get("SDFT_SEED", "42"))
MAX_TOKENS = int(os.environ.get("SDFT_MAX_TOKENS", "2048"))
EVAL_EVERY = int(os.environ.get("SDFT_EVAL_EVERY", "10"))
#: A ceiling on the steps to run (0 runs the whole schedule); a smoke run sets a few.
STEPS = int(os.environ.get("SDFT_STEPS", "0"))
TRAIN_TIMEOUT_S = float(os.environ.get("SDFT_TRAIN_TIMEOUT_S", "3600"))
JUDGE_URL = os.environ["JUDGE_URL"].rstrip("/")


#: Retries and backoff base when submitting an evaluation request hits a transient 5xx or connection error.
SUBMIT_ATTEMPTS = 3
SUBMIT_RETRY_S = 5.0
TRANSIENT_HTTP_STATUSES = frozenset({500, 502, 503, 504})


def submit(step: int) -> dict:
    """Ask the judge to score the served model now; the judge records the scores.

    Retries transient 5xx responses and connection failures before raising so an unscored step fails the stage.
    """
    body = json.dumps({"task": TASK, "step": step}).encode()
    request = urllib.request.Request(f"{JUDGE_URL}/submit", data=body, headers={"Content-Type": "application/json"})
    attempt = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code not in TRANSIENT_HTTP_STATUSES or attempt + 1 >= SUBMIT_ATTEMPTS:
                raise
            error.close()
        except (OSError, http.client.HTTPException):
            if attempt + 1 >= SUBMIT_ATTEMPTS:
                raise
        time.sleep(SUBMIT_RETRY_S * (2**attempt))
        attempt += 1


def main() -> None:
    examples = skills.training_examples(TASK)
    schedule = skills.wave_schedule(len(examples), EPOCHS, PROMPTS_PER_STEP, SEED)
    if STEPS:
        schedule = schedule[:STEPS]
    client = skills.make_client()
    print(
        f"[{TASK}] {len(examples)} training prompts, {len(schedule)} steps of {PROMPTS_PER_STEP} "
        f"({EPOCHS} epochs, seed {SEED}); service {skills.SERVICE_URL}, scenario {skills.SCENARIO}",
        flush=True,
    )
    serving = skills.wait_for_artifact(None, TRAIN_TIMEOUT_S)
    print(f"[{TASK} step 0] judge: {submit(0)}", flush=True)
    for step, prompt_indices in enumerate(schedule, start=1):
        started = time.time()
        wave = [examples[index] for index in prompt_indices]
        outputs = skills.ask_all(
            client,
            [messages for messages, _ in wave],
            temperature=1.0,
            max_tokens=MAX_TOKENS,
            concurrency=PROMPTS_PER_STEP,
        )
        sampled = time.time()
        for (_, demonstration), (_, receipt, _) in zip(wave, outputs, strict=True):
            client.report(skills.SCENARIO, {"references": [receipt], "metadata": {"teacher_context": demonstration}})
        serving = skills.wait_for_artifact(serving, TRAIN_TIMEOUT_S)
        finished = time.time()
        print(
            json.dumps(
                {
                    "task": TASK,
                    "step": step,
                    "steps": len(schedule),
                    "artifact_id": serving,
                    "mean_completion_tokens": sum(tokens for _, _, tokens in outputs) / len(outputs),
                    "truncated": sum(1 for _, _, tokens in outputs if tokens >= MAX_TOKENS),
                    "sample_s": round(sampled - started, 1),
                    "train_s": round(finished - sampled, 1),
                }
            ),
            flush=True,
        )
        if step == len(schedule) or (EVAL_EVERY and step % EVAL_EVERY == 0):
            print(f"[{TASK} step {step}] judge: {submit(step)}", flush=True)


if __name__ == "__main__":
    main()
