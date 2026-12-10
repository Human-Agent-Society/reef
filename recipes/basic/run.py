"""The whole loop, in the open.

One rollout:

    solve  — reef-eval runs the harbor/ task under our agent; the agent asks
             Reef for the answer (Reef records the exchange, returns a
             receipt)
    verify — Harbor's isolated verifier scores the attempt
    learn  — the agent reports the verifier score against the receipt;
             Reef records it (the scenario mounts no recipe, so nothing
             trains)

``Lab.run`` is reef-eval's one primitive: task in, trusted scored row out.
"""

import asyncio
from pathlib import Path

from reef_eval import Lab

MODEL = "gpt-4o"  # the scenario's model: the provider's, or the model that local-sglang.yaml's engine starts with

HERE = Path(__file__).resolve().parent

lab = Lab(HERE / "work" / "lab")
agent = {"name": "harness:HarborAgent", "model_name": MODEL}
row = asyncio.run(lab.run(str(HERE / "harbor"), agent))
if error := row.tags.get("error"):
    raise RuntimeError(f"Harbor trial failed: {error}")
print(f"rollout reward: {row.rewards}")
