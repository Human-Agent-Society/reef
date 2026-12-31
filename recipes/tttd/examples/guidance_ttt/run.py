"""Run one Harbor trial containing the selected Guidance-TTT trajectory."""

import asyncio
import os

from reef_eval import Lab

from harness.config import TASKS, RunConfig


async def main() -> None:
    config = RunConfig.load()
    # reef-eval 0.1.1 refuses Compose variables that carry defaults unless they are set.
    if not os.environ.get("GUIDANCE_JUDGE_CONTAINER_URL"):
        default_port = 8081 if config.task == TASKS[0] else 8082
        os.environ["GUIDANCE_JUDGE_CONTAINER_URL"] = f"http://host.docker.internal:{default_port}"
    lab = Lab(config.state_dir / "lab")
    row = await lab.run(str(config.task_dir), {"name": "harness:HarborAgent", "model_name": config.model})
    if error := row.tags.get("error"):
        lab.store.delete_prefix(row.key)
        raise RuntimeError(f"Harbor trial failed: {error}")
    if not row.rewards:
        lab.store.delete_prefix(row.key)
        raise RuntimeError(f"Harbor trial returned no rewards: {row.uri}")
    print(f"rollout reward: {row.rewards}")


if __name__ == "__main__":
    asyncio.run(main())
