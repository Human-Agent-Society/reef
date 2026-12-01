"""A client of the minimal recipe: call the served model, report each run with a score, wait for the new version.

Run it against a deployment of the recipe, such as ``examples/slime/serve.yaml`` or ``examples/tinker/serve.yaml``.
See ``docs/user-guide/use-reef.rst``.
"""

import os
import time

from reef_client import ReefClient

SCENARIO = "demo"
client = ReefClient("http://127.0.0.1:8900", token=os.environ["REEF_TOKEN"], timeout_s=600)

# A scenario holds one workload: its records, its samples and its versions.
client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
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


def new_version_serves() -> bool:
    """Whether training made a version, and the scenario serves it."""
    commits = client.get(f"/reef/scenarios/{SCENARIO}/commits")["commits"]
    return any(commit["operation"] == "training" and commit["activated"] for commit in commits)


# The whole loop. The recipe trains only the runs that score 1, and one job trains four runs
# (recipe.jobs.job-samples of the deployment file). So the client sends runs until four have scored 1.
RUNS_OF_A_JOB = 4
passed, left = 0, 0
while passed < RUNS_OF_A_JOB:
    answer, receipt = ask(f"What is {left} + 2?")
    score = float(str(left + 2) in answer)
    report(receipt, score)
    print(f"{left} + 2 -> {answer!r}: score {score}")
    passed, left = passed + int(score), left + 1

# Four runs that passed make one job. Wait for the version that the job makes.
while not new_version_serves():
    time.sleep(10)
print("a new version serves")
