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
starts, so after each task the loop blocks until one new version per scored
rollout so far served (``training_state.py``). Rollouts are quick at this
model size while a train step also saves a checkpoint and publishes weights,
and its version serves only once the recipe's next round proposes it; without
the barrier the rollout loop finishes ahead of training and the process exit
tears the stack down over a queue of never-trained rollouts.
"""

import asyncio
from pathlib import Path

from reef_eval import Lab
from training_state import TrainingProgress

MODEL = "reef"  # model name the agent sends; Reef's SGLang serves it

#: The scored rollouts per task. Copied from harness/agent.py rather than imported, because the harness is installed
#: on its own into reef-eval's environment while run.py stays host-side.
ROLLOUTS = 6

HERE = Path(__file__).resolve().parent
TASKS = ["imo-4", "imo-8", "imo-12"]
AGENT = {"name": "harness:HarborAgent", "model_name": MODEL}
#: Ceiling on waiting for one task's six training steps (checkpoint saves,
#: weight publishes and the recipe's rounds included) before failing the run.
TRAIN_DRAIN_TIMEOUT_S = 1800


async def main():
    # The versions of an earlier start of run.sh do not count.
    progress = TrainingProgress(TRAIN_DRAIN_TIMEOUT_S, poll_s=10)
    lab = Lab(HERE / "work" / "lab")
    for position, name in enumerate(TASKS):
        row = await lab.run(str(HERE / "harbor" / name), AGENT, tags={"position": position})
        print(f"[{position}] {name}: reward {row.rewards}")
        progress.wait((position + 1) * ROLLOUTS)


if __name__ == "__main__":
    asyncio.run(main())
