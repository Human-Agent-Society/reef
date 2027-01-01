"""Run one Harbor trial containing the selected Guidance-TTT trajectory."""

import asyncio
import os
import re
from collections.abc import Mapping
from pathlib import Path

from reef_eval import Lab

from harness.config import TASKS, RunConfig

VAR_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
BRACED_EXPR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?:(:-|:\+|-|\+)(.*))?", re.DOTALL)


def parse_dotenv_token(raw_value: str) -> tuple[str, bool]:
    """Parse one Compose ``.env`` assignment value and report whether it was single-quoted."""
    value = raw_value.lstrip()
    if not value:
        return "", False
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
                    return "".join(chars), quote == "'"
                break
            chars.append(char)
            index += 1
        return value.rstrip(), False
    if value.startswith("#"):
        return "", False
    for index, char in enumerate(value):
        if char == "#" and value[index - 1] in {" ", "\t"}:
            return value[:index].rstrip(), False
    return value.rstrip(), False


def parse_dotenv_value(raw_value: str) -> str:
    """Parse one Compose ``.env`` assignment value with quoting and inline comment rules."""
    return parse_dotenv_token(raw_value)[0]


def find_closing_brace(value: str, start: int) -> int:
    """Return the index of the ``}`` matching a ``${`` opening before ``start``, or ``-1``."""
    depth = 1
    index = start
    while index < len(value):
        if value[index : index + 2] == "$$":
            index += 2
            continue
        if value[index : index + 2] == "${":
            depth += 1
            index += 2
            continue
        if value[index] == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def expand_dotenv_value(value: str, env: Mapping[str, str]) -> str:
    """Expand Compose ``$VAR``, ``${VAR}``, parameter operators, and ``$$`` escapes."""
    parts: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char != "$":
            parts.append(char)
            index += 1
            continue
        if index + 1 < len(value) and value[index + 1] == "$":
            parts.append("$")
            index += 2
            continue
        if index + 1 < len(value) and value[index + 1] == "{":
            close = find_closing_brace(value, index + 2)
            if close != -1:
                match = BRACED_EXPR_RE.fullmatch(value[index + 2 : close])
                if match is not None:
                    name, operator, word = match.groups()
                    if operator is None:
                        parts.append(env.get(name, ""))
                    elif operator == ":-":
                        parts.append(env[name] if env.get(name) else expand_dotenv_value(word, env))
                    elif operator == "-":
                        parts.append(env[name] if name in env else expand_dotenv_value(word, env))
                    elif operator == ":+":
                        parts.append(expand_dotenv_value(word, env) if env.get(name) else "")
                    elif operator == "+":
                        parts.append(expand_dotenv_value(word, env) if name in env else "")
                    index = close + 1
                    continue
            parts.append("$")
            index += 1
            continue
        match = VAR_NAME_RE.match(value, index + 1)
        if match is not None:
            parts.append(env.get(match.group(0), ""))
            index = match.end()
            continue
        parts.append("$")
        index += 1
    return "".join(parts)


def dotenv_value(dotenv: Path, name: str, env: Mapping[str, str] | None = None) -> str | None:
    """Return the last expanded value assigned to ``name`` in Compose's ``.env`` file, or ``None``."""
    if not dotenv.is_file():
        return None
    process_env = os.environ if env is None else env
    values = dict(process_env)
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
        parsed, single_quoted = parse_dotenv_token(raw_value)
        expanded = parsed if single_quoted else expand_dotenv_value(parsed, values)
        if key == name:
            found = expanded
        if key not in process_env:
            values[key] = expanded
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
