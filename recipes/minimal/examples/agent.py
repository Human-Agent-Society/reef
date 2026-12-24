"""An agent whose run is two model calls, for the minimal recipe: draft an answer, then check it.

A run of several calls gets one report, with the receipt of its last call. Reef finds the earlier calls of the run
from the last one: the request of the last call holds the conversation of the run.

Run it against a deployment of the recipe, in place of ``client.py``. See ``docs/user-guide/use-reef.rst``.
"""

import os
import time

from reef_client import ReefClient

SCENARIO = "demo"
client = ReefClient("http://127.0.0.1:8900", token=os.environ["REEF_TOKEN"], timeout_s=600)

client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
while client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["state"] != "ready":
    time.sleep(5)


def call(messages: list[dict[str, str]]) -> tuple[str, str]:
    """One model call through Reef; return the reply and the call's receipt."""
    request = {"model": "active", "messages": messages, "max_tokens": 64}
    body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
    return body["choices"][0]["message"]["content"], receipt


def run(question: str) -> tuple[str, str]:
    """One run of the agent: two model calls. Return the final answer and the receipt of the last call."""
    messages = [{"role": "user", "content": question}]
    draft, _ = call(messages)
    # The second call continues the conversation of the first.
    messages += [
        {"role": "assistant", "content": draft},
        {"role": "user", "content": "Check your work. Reply with the final number alone."},
    ]
    return call(messages)


def serving_artifact() -> str:
    """The artifact that the scenario serves now."""
    return client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["artifact_id"]


first = serving_artifact()
passed, left = 0, 0
while passed < 4:
    answer, receipt = run(f"What is {left} + 2?")
    score = float(str(left + 2) in answer)
    # One report for the whole run: reference its last call only.
    client.report(SCENARIO, {"score": score}, references=[receipt])
    print(f"{left} + 2 -> {answer!r}: score {score}")
    passed, left = passed + int(score), left + 1

# A round of the recipe trains the four runs, and the next round serves the new version.
while serving_artifact() == first:
    time.sleep(10)
print("a new version serves")
