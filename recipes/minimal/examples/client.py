"""A client of the minimal recipe: call the served model, report each run with a score, wait for the new version.

Run it against a deployment of the recipe, such as ``examples/slime/serve.yaml`` or ``examples/tinker/serve.yaml``.
See ``docs/user-guide/use-reef.rst``.
"""

import os
import time

from reef_client import ReefClient

SCENARIO = "demo"
RUNS_OF_A_JOB = 4  # recipe.jobs.job-samples of the deployment file
client = ReefClient("http://127.0.0.1:8900", token=os.environ["REEF_TOKEN"], timeout_s=600)


def wait_until_the_model_serves() -> None:
    while client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["state"] != "ready":
        time.sleep(5)


def ask(question: str) -> tuple[str, str]:
    """One model call through Reef; return the answer and the call's receipt."""
    request = {"model": "active", "messages": [{"role": "user", "content": question}], "max_tokens": 64}
    body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
    return body["choices"][0]["message"]["content"], receipt


def report(receipt: str, score: float) -> None:
    """Report on the run that ends with the call ``receipt``: the score of your own check."""
    client.report(SCENARIO, {"score": score}, references=[receipt])


def trained_version() -> dict | None:
    """The commit of the version that training made, once the scenario serves it."""
    commits = client.get(f"/reef/scenarios/{SCENARIO}/commits")["commits"]
    made = [commit for commit in commits if commit["operation"] == "training" and commit["activated"]]
    return made[-1] if made else None


# A scenario holds one workload: its records, its samples and its versions.
client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
wait_until_the_model_serves()

# 1. Call and report. The recipe trains only the runs that score 1, and one job trains four runs.
#    So the client sends runs until four have scored 1.
passed, left = 0, 0
while passed < RUNS_OF_A_JOB:
    answer, receipt = ask(f"What is {left} + 2?")
    score = float(str(left + 2) in answer)
    report(receipt, score)
    print(f"{left} + 2 -> {answer!r}: score {score}")
    passed, left = passed + int(score), left + 1

# 2. Reef trains one job on the four runs, commits the new version and serves it.
while (commit := trained_version()) is None:
    time.sleep(10)
print(f"a new version serves: commit {commit['commit_number']}, train/loss {commit['metrics'].get('train/loss')}")

# 3. The next call gets the new version.
wait_until_the_model_serves()
answer, _ = ask("What is 20 + 2?")
print(f"20 + 2 -> {answer!r}")
