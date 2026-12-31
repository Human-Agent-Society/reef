"""Run one Harbor trial containing the selected Guidance-TTT trajectory."""

import asyncio
import os
from pathlib import Path

from reef_eval import Lab

from harness.config import TASKS, RunConfig


def dotenv_defines(dotenv: Path, name: str) -> bool:
    """Return whether Compose's ``.env`` file assigns ``name``."""
    if not dotenv.is_file():
        return False
    for raw in dotenv.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        parts = key.split()
        if len(parts) == 2 and parts[0] == "export":
            key = parts[1]
        if key == name:
            return True
    return False


async def main() -> None:
    config = RunConfig.load()
    # reef-eval 0.1.1 refuses Compose variables that carry defaults unless they are set.
    if not os.environ.get("GUIDANCE_JUDGE_CONTAINER_URL") and not dotenv_defines(
        config.task_dir / "environment" / ".env", "GUIDANCE_JUDGE_CONTAINER_URL"
    ):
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
