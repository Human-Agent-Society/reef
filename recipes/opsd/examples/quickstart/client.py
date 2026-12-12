"""A client of the OPSD quickstart: the served model attempts tasks, and the client reports each score with a hint.

The model answers each task on its own. The client scores the answer, and reports the answer's receipt with the
score and the hint of the task, which ``write_hints.py`` wrote with a stronger model before the run. After every
eight reports Reef trains one step and serves the new version: a failed attempt distils the model that reads the
hint, and a solved attempt holds the model at the weights of the start. The client prints the loss and the share
of solved attempts of each step.

Run it against ``serve.yaml`` beside this file, once the scenario ``opsd-quickstart`` mounts ``recipe.yaml``
(``reef scenario mount``). ``OPSD_HINTS`` names the hint file, ``work/hints.json`` by default, and ``OPSD_STEPS``
sets the number of steps. Each step saves a checkpoint; the deployment keeps the latest ones.
"""

import json
import os
import time
from pathlib import Path

from reef_client import ReefClient
from tasks import make_tasks, score

SCENARIO = "opsd-quickstart"
STEPS = int(os.environ.get("OPSD_STEPS", "5"))
REPORTS_PER_STEP = 8  # recipe.jobs.job-samples of recipe.yaml
TASKS = make_tasks(64)
HINTS = json.loads(Path(os.environ.get("OPSD_HINTS", "work/hints.json")).read_text(encoding="utf-8"))

client = ReefClient(os.environ.get("REEF_URL", "http://127.0.0.1:8900"), token=os.environ["REEF_TOKEN"], timeout_s=900)


def wait_until_the_model_serves() -> None:
    while client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["state"] != "ready":
        time.sleep(5)


def attempt(question: str) -> tuple[str, str, bool]:
    """One model call through Reef, without a hint; return the answer, the call's receipt, and whether the reply
    ended by itself."""
    request = {
        "model": "active",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 512,
        "temperature": 1.0,
    }
    body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
    choice = body["choices"][0]
    return choice["message"]["content"] or "", receipt, choice.get("finish_reason") == "stop"


def report_attempt(receipt: str, reward: float, hint: str) -> None:
    """Report on the call ``receipt``: its score, and the hint of its task as the report's ``teacher_context``."""
    client.report(SCENARIO, {"score": reward, "metadata": {"teacher_context": hint}}, references=[receipt])


def new_version(after_commit_number: int) -> dict | None:
    """The commit of the version that training made after the commit ``after_commit_number``, when it serves."""
    commits = client.get(f"/reef/scenarios/{SCENARIO}/commits")["commits"]
    made = [
        commit
        for commit in commits
        if commit["operation"] == "training" and commit["activated"] and commit["commit_number"] > after_commit_number
    ]
    return max(made, key=lambda commit: commit["commit_number"]) if made else None


# A scenario holds one workload: its records, its samples and its versions.
client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
wait_until_the_model_serves()

commit_number = 0
attempts = 0
for step in range(STEPS):
    solved = 0.0
    reported = 0
    while reported < REPORTS_PER_STEP:
        task = TASKS[attempts % len(TASKS)]
        attempts += 1
        # 1. The served model attempts the task on its own. The receipt names this call.
        answer, receipt, complete = attempt(task["question"])
        # A reply that the token limit cut trains nothing, and Reef makes no sample of it: the next task takes
        # its place in the step.
        if not complete:
            continue
        # 2. The client scores the attempt. A task that the stronger model did not solve has no hint.
        reward = score(answer, task["answer"])
        solved += reward
        # 3. The report gives the score and the hint. The hint reaches the teacher of a failed attempt only.
        report_attempt(receipt, reward, HINTS.get(task["name"], ""))
        reported += 1
    # 4. Reef trains one step on the eight reports and serves the new version.
    while (commit := new_version(commit_number)) is None:
        time.sleep(10)
    commit_number = commit["commit_number"]
    wait_until_the_model_serves()
    loss = commit["metrics"].get("train/loss")
    print(f"step {step + 1}: commit {commit_number}, loss {loss}, solved {solved / REPORTS_PER_STEP:.0%}")
