"""Read the versions of the minimal recipe's scenario, and choose which one serves.

Run it after ``client.py`` made a new version. See ``docs/user-guide/use-reef.rst``.
"""

import os
import time

from reef_client import ReefClient

SCENARIO = "demo"
client = ReefClient("http://127.0.0.1:8900", token=os.environ["REEF_TOKEN"], timeout_s=600)

# 1. Reef keeps every version as an artifact. The list is newest first.
artifacts = client.get(f"/reef/scenarios/{SCENARIO}/artifacts")["artifacts"]
for artifact in artifacts:
    print(artifact["artifact_id"], artifact["operation"], "active" if artifact["active"] else "not active")

# 2. Serve the first version again: it takes 100 percent of the scenario's traffic.
first = artifacts[-1]["artifact_id"]
body, _ = client.post(f"/reef/scenarios/{SCENARIO}/update", SCENARIO, {"served": {first: 100}})
print("served:", body["served"])

# 3. Each model response names the version that answered.
while client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["state"] != "ready":
    time.sleep(5)
request = {"model": "active", "messages": [{"role": "user", "content": "What is 2 + 2?"}], "max_tokens": 16}
_, headers = client.post("/v1/chat/completions", SCENARIO, request)
print("answered by:", headers.get("x-reef-artifact-id"))
