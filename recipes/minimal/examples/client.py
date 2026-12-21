"""A client of the minimal recipe: call the served model, report each run with a score, wait for the new version.

Run it against a deployment of the recipe, such as ``examples/slime/serve.yaml`` or ``examples/tinker/serve.yaml``,
after ``reef recipe run demo recipes/minimal/recipe`` started the recipe on the scenario ``demo``.
See ``docs/user-guide/use-reef.rst``.
"""

import os
import time

from reef_client import ReefClient

SCENARIO = "demo"
RUNS_OF_A_JOB = 4  # config.job_samples of recipes/minimal/recipe/recipe.yml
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


def serving_artifact() -> str:
    """The artifact that the scenario serves now."""
    return client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["artifact_id"]


# A scenario holds one workload: its records, its samples and its versions.
client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
wait_until_the_model_serves()
first = serving_artifact()

# 1. Call and report. The recipe trains only the runs that score 1, and one job trains four runs.
#    So the client sends runs until four have scored 1.
passed, left = 0, 0
while passed < RUNS_OF_A_JOB:
    answer, receipt = ask(f"What is {left} + 2?")
    score = float(str(left + 2) in answer)
    report(receipt, score)
    print(f"{left} + 2 -> {answer!r}: score {score}")
    passed, left = passed + int(score), left + 1

# 2. A round of the recipe trains one job on the four runs; the next round serves the new version.
while (served := serving_artifact()) == first:
    time.sleep(10)
print(f"a new version serves: {served}")

# 3. The next call gets the new version.
wait_until_the_model_serves()
answer, _ = ask("What is 20 + 2?")
print(f"20 + 2 -> {answer!r}")
