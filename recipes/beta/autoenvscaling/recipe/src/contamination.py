"""The contamination check: a seed must share no run of words with the instruction of a reference task."""

import re
from collections.abc import Mapping
from pathlib import Path

#: The most characters of a shared run of words in the text of a defect.
SHARED_CHARACTERS = 200
#: Benchmark tasks can carry the same canary string: a line that names a canary says nothing about the task.
CANARY_LINE = re.compile(r"canary", re.IGNORECASE)
WORD = re.compile(r"\w+")


def word_runs(instruction: str, length: int) -> list[str]:
    """Every run of ``length`` consecutive words of ``instruction``, in order. Case, punctuation, whitespace and the
    lines that name a canary do not count."""
    kept = "\n".join(line for line in instruction.splitlines() if not CANARY_LINE.search(line))
    words = WORD.findall(kept.lower())
    return [" ".join(words[start : start + length]) for start in range(len(words) - length + 1)]


def reference_instructions(root: Path) -> dict[str, str]:
    """The text of every ``instruction.md`` below ``root``, by the path of its task. ``SystemExit`` when there is
    none."""
    found = {
        path.parent.relative_to(root).as_posix(): path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(root.rglob("instruction.md"))
    }
    if not found:
        raise SystemExit(f"contamination_tasks holds no instruction.md: {root}")
    return found


class ReferenceTasks:
    """The instructions of the reference tasks, such as the tasks of a benchmark that measures the policy.

    ``index`` maps each run of ``length`` words of an instruction to the first reference task, by name, that holds it.
    ``length`` is at least 1.
    """

    def __init__(self, instructions: Mapping[str, str], length: int) -> None:
        self.length = length
        self.index: dict[str, str] = {}
        for name in sorted(instructions):
            for run in word_runs(instructions[name], length):
                self.index.setdefault(run, name)

    def defect(self, instruction: str) -> str | None:
        """What ``instruction`` first shares with a reference task, or None when it shares nothing."""
        for run in word_runs(instruction, self.length):
            if run in self.index:
                name, shared = self.index[run], run[:SHARED_CHARACTERS]
                return f'instruction.md shares a {self.length}-gram with reference task {name}: "{shared}"'
        return None
