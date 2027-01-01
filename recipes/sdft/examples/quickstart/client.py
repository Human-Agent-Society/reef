"""A client of the SDFT recipe: the served model answers, and the client reports a demonstration for each answer.

The model answers each question on its own. The client then reports the answer's receipt with a demonstration,
``Answer: <number>``. After every four reports Reef trains one step and serves the new version. The client prints
the loss of each step, and the model's answer to one question before the first step and after the last one.

Run it against ``serve.yaml`` beside this file, once ``reef recipe run`` started the recipe directory
``recipes/sdft/recipe`` on the scenario ``sdft-quickstart``. ``SDFT_STEPS`` sets the number of steps. Each step saves a
checkpoint of about 13 GB.
"""

import os
import time

from reef_client import ReefClient

SCENARIO = "sdft-quickstart"
STEPS = int(os.environ.get("SDFT_STEPS", "5"))
REPORTS_PER_STEP = 4  # config.job_samples of recipes/sdft/recipe/recipe.yml
TEST_QUESTION = "What is 3 + 9?"

client = ReefClient(os.environ.get("REEF_URL", "http://127.0.0.1:8900"), token=os.environ["REEF_TOKEN"], timeout_s=900)


def wait_until_the_model_serves() -> None:
    while client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["state"] != "ready":
        time.sleep(5)


def ask(question: str, temperature: float) -> tuple[str, str]:
    """One model call through Reef; return the answer and the call's receipt."""
    request = {
        "model": "active",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 64,
        "temperature": temperature,
    }
    body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
    return body["choices"][0]["message"]["content"], receipt


def demonstrate(receipt: str, demonstration: str) -> None:
    """Report on the call ``receipt``: a demonstration of the answer, as the report's ``teacher_context``."""
    client.report(SCENARIO, {"metadata": {"teacher_context": demonstration}}, references=[receipt])


def serving_artifact() -> str:
    """The artifact that the scenario serves now."""
    return client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["artifact_id"]


def last_loss() -> float | None:
    """The training loss of the newest training commit that reports one."""
    endpoint = f"/reef/scenarios/{SCENARIO}/commits"
    page = client.get(endpoint)
    loss = None
    while True:
        for commit in page["commits"]:
            reported = (commit["metrics"] or {}).get("train/loss")
            if reported is not None:
                loss = reported
        cursor = page.get("next_after_commit_number")
        if cursor is None:
            return loss
        page = client.get(f"{endpoint}?after_commit_number={cursor}")


# A scenario holds one workload: its records, its samples and its versions.
client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
wait_until_the_model_serves()
print(f"before: {TEST_QUESTION!r} -> {ask(TEST_QUESTION, temperature=0.0)[0]!r}")

for step in range(STEPS):
    served = serving_artifact()
    for index in range(REPORTS_PER_STEP):
        left, right = 10 + step, 30 + 7 * index
        # 1. The served model answers on its own. The receipt names this call.
        _, receipt = ask(f"What is {left} + {right}?", temperature=1.0)
        # 2. The report gives the demonstration for that call.
        demonstrate(receipt, f"Answer: {left + right}")
    # 3. A round of the recipe trains one step on the four reports; the next round serves the new version.
    while serving_artifact() == served:
        time.sleep(10)
    wait_until_the_model_serves()
    print(f"step {step + 1}: {serving_artifact()} serves, loss {last_loss()}")
print(f"after {STEPS} steps: {TEST_QUESTION!r} -> {ask(TEST_QUESTION, temperature=0.0)[0]!r}")
