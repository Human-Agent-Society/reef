from pathlib import Path

TOML = """version = "1.0"
[verifier]
timeout_sec = 30.0
[agent]
timeout_sec = 900.0
[environment]
build_timeout_sec = 60.0
"""
# The reward varies with the reply, so that the group's advantages are not all zero.
TEST = """#!/bin/bash
n=$(wc -c < "$ROOT/workspace/answer.txt")
echo "0.$((n % 10))" > "$ROOT/logs/verifier/reward.txt"
"""


def make_tasks(root: Path, count: int, slow: int) -> list[Path]:
    """``count`` tasks named t00 and so on; the one at index ``slow`` is the slow one."""
    made = []
    for index in range(count):
        path = root / (f"t{index:02d}-slow" if index == slow else f"t{index:02d}")
        (path / "environment").mkdir(parents=True, exist_ok=True)
        (path / "tests").mkdir(exist_ok=True)
        (path / "task.toml").write_text(TOML)
        (path / "environment" / "Dockerfile").write_text("FROM scratch\n")
        (path / "instruction.md").write_text("SLOW" if index == slow else f"What is {index + 11} + {index * 7}? Be brief.")
        (path / "tests" / "test.sh").write_text(TEST)
        made.append(path)
    return made
