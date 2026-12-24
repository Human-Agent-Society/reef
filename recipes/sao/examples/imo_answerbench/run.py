"""The continual-learning loop, written out.

For each task, in order:

    solve  — reef-eval runs the task under our agent (six attempts, each an
             inference through Reef)
    verify — Harbor's isolated verifier scores every attempt
    learn  — the agent reports each score against its receipt; Reef's SAO
             recipe trains on the rollouts, and the *next* task is served
             by the updated weights

The ordering is the experiment: task N+1 measures what task N taught. That
only holds if task N's rollouts have actually trained before task N+1
starts, so after each task the loop blocks until one new version served for
each rollout so far that trains (``training_state.py``). A rollout whose reply
reached the token limit does not train. Rollouts are quick at this
model size while a train step also saves a checkpoint and publishes weights,
and its version serves only once the recipe's next round proposes it; without
the barrier the rollout loop finishes ahead of training and the process exit
tears the stack down over a queue of never-trained rollouts.
"""

import asyncio
import json
import urllib.parse
import urllib.request
from pathlib import Path

from reef_eval import Lab
from training_state import TrainingProgress

MODEL = "reef"  # model name the agent sends; Reef's SGLang serves it

HERE = Path(__file__).resolve().parent
TASKS = ["imo-4", "imo-8", "imo-12"]
AGENT = {"name": "harness:HarborAgent", "model_name": MODEL}
#: Ceiling on waiting for one task's training steps, at most six (checkpoint saves,
#: weight publishes and the recipe's rounds included) before failing the run.
TRAIN_DRAIN_TIMEOUT_S = 1800


def trained_rollouts(trial_uri: str) -> int:
    """The rollouts of the trial at ``trial_uri``, a ``file://`` directory, that the recipe trains. The harness writes
    the number to the agent's metadata, and Harbor keeps it in the trial's ``result.json``."""
    trial = Path(urllib.request.url2pathname(urllib.parse.urlparse(trial_uri).path))
    result = json.loads((trial / "result.json").read_text(encoding="utf-8"))
    return result["agent_result"]["metadata"]["reef"]["trained_rollouts"]


async def main():
    # The versions of an earlier start of run.sh do not count.
    progress = TrainingProgress(TRAIN_DRAIN_TIMEOUT_S, poll_s=10)
    lab = Lab(HERE / "work" / "lab")
    expected = 0
    for position, name in enumerate(TASKS):
        row = await lab.run(str(HERE / "harbor" / name), AGENT, tags={"position": position})
        print(f"[{position}] {name}: reward {row.rewards}")
        if row.tags.get("error"):
            raise RuntimeError(f"Harbor trial failed: {row.tags['error']}")
        expected += trained_rollouts(row.uri)
        progress.wait(expected)


if __name__ == "__main__":
    asyncio.run(main())
