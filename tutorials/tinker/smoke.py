"""Run four short rollouts and one TTTD update against tutorials/tinker/serve.yaml, on a new scenario that runs the
TTTD recipe directory, recipes/tttd/recipe.

Rewards are synthetic so the update has a nonzero signal. This verifies the
mechanism; it is not a quality evaluation. Running it consumes Tinker credits.
"""

import argparse
import os
import time
import uuid
from pathlib import Path

from reef_client import ReefClient

from reef.deploy.recipe_cli import ReefServer, run_recipe

#: The recipe directory that the smoke's scenario runs.
RECIPE = Path(__file__).resolve().parents[2] / "recipes" / "tttd" / "recipe"
#: The model that the scenario serves and Tinker trains a LoRA of.
MODEL = "Qwen/Qwen3-8B"
#: TTTD's step grid: one group of four rollouts.
GRID = {"groups_per_step": 1, "rollouts_per_group": 4}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8900")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    client = ReefClient(args.url, token=os.environ["REEF_TOKEN"], timeout_s=args.timeout)
    scenario = f"tinker-smoke-{uuid.uuid4().hex[:8]}"
    # Create the scenario with its model, and run the recipe directory on it, as reef recipe run does.
    server = ReefServer(args.url, os.environ["REEF_TOKEN"])
    run_id = run_recipe(server, scenario, RECIPE, model=MODEL, config=GRID)["run_id"]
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
                "model": MODEL,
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
                    **GRID,
                },
            },
            references=[record],
        )
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        run = client.get(f"/reef/scenarios/{scenario}/recipe-runs/{run_id}")
        if run["state"] != "running":
            raise RuntimeError(f"The recipe run ended ({run['state']}): {run['reason']}")
        # The round after the job serves the job's artifact.
        status = client.get("/reef/status")
        block = status.get("scenarios", {}).get(scenario) or {}
        if block.get("commit_number", 0) >= 1 and block.get("served_artifact_id") not in (None, base_artifact_id):
            print(f"Committed one Tinker update for {scenario}; it serves as {block['served_artifact_id']}")
            return
        time.sleep(2)
    raise TimeoutError("Reef did not serve the Tinker update; inspect the service logs and reef recipe status")


if __name__ == "__main__":
    main()
