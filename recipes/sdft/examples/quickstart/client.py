"""A client of the SDFT recipe: teach the served model an answer format from demonstrations.

The model answers each question on its own. The client then reports the answer's receipt with a demonstration:
an answer in the format ``Answer: <number>``. After every four reports Reef trains one step and serves the new
version. The client counts the answers in the format before the first step and after the steps.

Run it against ``serve.yaml`` beside this file. ``SDFT_STEPS`` sets the number of steps.
"""

import os
import time

from reef_client import ReefClient

SCENARIO = "sdft-quickstart"
STEPS = int(os.environ.get("SDFT_STEPS", "20"))
REPORTS_PER_STEP = 4  # recipe.jobs.job-samples of serve.yaml
TEST_QUESTIONS = [f"What is {left} + {right}?" for left, right in ((3, 9), (14, 5), (8, 8), (21, 6), (7, 15), (2, 19))]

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


def answers_in_format() -> int:
    """How many of the test questions the served model answers in the format; the first answer is printed."""
    answers = [ask(question, temperature=0.0)[0] for question in TEST_QUESTIONS]
    print(f"  {TEST_QUESTIONS[0]!r} -> {answers[0]!r}")
    return sum(answer.strip().startswith("Answer:") for answer in answers)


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
print(f"before: {answers_in_format()} of {len(TEST_QUESTIONS)} answers in the format")

commit_number = 0
for step in range(STEPS):
    for index in range(REPORTS_PER_STEP):
        left, right = 10 + step, 30 + 7 * index
        # 1. The served model answers on its own. The receipt names this call.
        _, receipt = ask(f"What is {left} + {right}?", temperature=1.0)
        # 2. The report gives the demonstration for that call.
        demonstrate(receipt, f"Answer: {left + right}")
    # 3. Reef trains one step on the four reports and serves the new version.
    while (commit := new_version(commit_number)) is None:
        time.sleep(10)
    commit_number = commit["commit_number"]
    wait_until_the_model_serves()
    print(f"step {step + 1}: commit {commit_number}, loss {commit['metrics'].get('train/loss')}")
    if (step + 1) % 5 == 0:
        print(f"after {step + 1} steps: {answers_in_format()} of {len(TEST_QUESTIONS)} answers in the format")
