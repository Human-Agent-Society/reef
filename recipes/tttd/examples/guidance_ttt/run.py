"""Run one Harbor trial containing the selected Guidance-TTT trajectory."""

import asyncio
import os
from pathlib import Path

from reef_eval import Lab

from harness.config import TASKS, RunConfig


def parse_dotenv_value(raw_value: str) -> str:
    """Parse one Compose ``.env`` assignment value with quoting and inline comment rules."""
    value = raw_value.lstrip()
    if not value:
        return ""
    quote = value[0]
    if quote in {"'", '"'}:
        escapes = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
        chars: list[str] = []
        index = 1
        while index < len(value):
            char = value[index]
            if quote == '"' and char == "\\" and index + 1 < len(value):
                nxt = value[index + 1]
                if nxt in escapes:
                    chars.append(escapes[nxt])
                else:
                    chars.extend((char, nxt))
                index += 2
                continue
            if char == quote:
                trailing = value[index + 1 :].lstrip()
                if not trailing or trailing.startswith("#"):
                    return "".join(chars)
                break
            chars.append(char)
            index += 1
        return value.rstrip()
    if value.startswith("#"):
        return ""
    for index, char in enumerate(value):
        if char == "#" and value[index - 1] in {" ", "\t"}:
            return value[:index].rstrip()
    return value.rstrip()


def dotenv_value(dotenv: Path, name: str) -> str | None:
    """Return the last value assigned to ``name`` in Compose's ``.env`` file, or ``None``."""
    if not dotenv.is_file():
        return None
    found: str | None = None
    for raw in dotenv.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        raw_key, raw_value = line.split("=", 1)
        parts = raw_key.strip().split()
        if len(parts) == 2 and parts[0] == "export":
            key = parts[1]
        elif len(parts) == 1:
            key = parts[0]
        else:
            continue
        if key == name:
            found = parse_dotenv_value(raw_value)
    return found


async def main() -> None:
    config = RunConfig.load()
    # reef-eval 0.1.1 refuses Compose variables that carry defaults unless they are set,
    # and ignores ``export`` prefixes in ``.env``. Exporting a non-empty ``.env`` value
    # also prevents an empty shell variable from masking ``.env`` in Compose.
    if not os.environ.get("GUIDANCE_JUDGE_CONTAINER_URL"):
        configured = dotenv_value(config.task_dir / "environment" / ".env", "GUIDANCE_JUDGE_CONTAINER_URL")
        if configured:
            os.environ["GUIDANCE_JUDGE_CONTAINER_URL"] = configured
        else:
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
