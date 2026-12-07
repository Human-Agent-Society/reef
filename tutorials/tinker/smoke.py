"""Run four short rollouts and one TTTD update against tutorials/tinker/serve.yaml, on a new scenario that mounts
the TTTD recipe of tutorials/tinker/recipe.yaml.

Rewards are synthetic so the update has a nonzero signal. This verifies the
mechanism; it is not a quality evaluation. Running it consumes Tinker credits.
"""

import argparse
import os
import time
import uuid
from pathlib import Path

from reef_client import ReefClient

from reef.deploy.scenario_cli import read_recipe_file

#: The recipe file that the smoke's scenario mounts.
RECIPE_FILE = Path(__file__).resolve().parent / "recipe.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8900")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    client = ReefClient(args.url, token=os.environ["REEF_TOKEN"], timeout_s=args.timeout)
    scenario = f"tinker-smoke-{uuid.uuid4().hex[:8]}"
    # The inference routes serve only a scenario that exists: create it first, with the recipe mounted and the
    # recipe file's model.
    recipe_file = read_recipe_file(RECIPE_FILE)
    client.post(
        "/reef/scenarios", scenario, {"name": scenario, "recipe": recipe_file.recipe, "model": recipe_file.model}
    )
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        startup = client.get(f"/reef/scenarios/{scenario}/inference/status")
        if startup["state"] == "ready":
            break
        if startup["state"] == "failed":
            raise RuntimeError(f"Inference startup failed: {startup['error']}")
        time.sleep(0.2)
    else:
        raise TimeoutError("Inference did not become ready; inspect the inference service logs")
    base_artifact_id = startup["artifact_id"]
    for rollout in range(4):
        response, record = client.inference_with_record(
            scenario,
            "/v1/chat/completions",
            {
                "model": recipe_file.model,
                "messages": [{"role": "user", "content": "Say hello in one sentence."}],
                "max_tokens": 32,
                "temperature": 1,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        print(f"rollout {rollout}: {response['choices'][0]['message']['content']}")
        client.report(
            scenario,
            {
                "score": float(rollout),
                "metadata": {
                    "algorithm": "tttd",
                    "step": 0,
                    "group": 0,
                    "rollout": rollout,
                    "groups_per_step": 1,
                    "rollouts_per_group": 4,
                    "comparison_set": "tttd-step-0-group-0",
                },
            },
            references=[record],
        )
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        status = client.get("/reef/status")
        block = status.get("scenarios", {}).get(scenario) or {}
        if block.get("commit_number", 0) >= 1 and block.get("served_artifact_id") not in (None, base_artifact_id):
            print(f"Committed one Tinker update for {scenario}; it serves as {block['served_artifact_id']}")
            return
        time.sleep(2)
    raise TimeoutError("Reef did not commit the Tinker update; inspect service training status and logs")


if __name__ == "__main__":
    main()
