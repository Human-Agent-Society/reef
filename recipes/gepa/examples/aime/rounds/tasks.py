#!/usr/bin/env python3
"""Write the AIME splits of the example as Harbor tasks, for the recipe directory ``recipes/gepa/recipe``.

``load_aime_splits`` downloads the pinned splits and checks their hash. Each split becomes ``OUT/<split>/``, with one
task directory for each problem, and ``OUT/<split>.tar.gz``, which ``POST /reef/namespaces/{owner}/data/tasks`` takes.
The names ``aime-<split>-<nnn>`` keep the order of the split, which the draws of GEPA depend on. The 150 examples of the
test split are 30 problems, five times: each one becomes one task, and an evaluation runs it five times.

A task is ``rounds/task/`` with the problem as ``instruction.md``, the answer as ``tests/answer.txt``, and the solution,
when the split has one, as ``solution/solution.md``. The verifier reads the answer from the agent's last reply.

    python rounds/tasks.py OUT
"""

import argparse
import shutil
import sys
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

TEMPLATE = Path(__file__).with_name("task")


def write_split(name: str, examples: Sequence[Mapping], out: Path) -> Path:
    """Write the problems of ``examples`` below ``out/<name>/``, each once, and return the archive of them."""
    directory = out / name
    directory.mkdir(parents=True)
    distinct = {example["input"]: example for example in examples}
    for number, (problem, example) in enumerate(distinct.items()):
        task = directory / f"aime-{name}-{number:03}"
        shutil.copytree(TEMPLATE, task)
        (task / "instruction.md").write_text(problem, encoding="utf-8")
        (task / "tests" / "answer.txt").write_text(example["answer"], encoding="utf-8")
        solution = example.get("additional_context", {}).get("solution")
        if solution:
            (task / "solution").mkdir()
            (task / "solution" / "solution.md").write_text(solution, encoding="utf-8")
    archive = out / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for task in sorted(directory.iterdir()):
            tar.add(task, arcname=task.name)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the AIME splits as Harbor tasks.")
    parser.add_argument("out", type=Path, help="A directory that this script makes.")
    out = parser.parse_args().out
    # The example's package ``harness`` is beside this directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from harness.aime import load_aime_splits

    for name, examples in zip(("train", "validation", "test"), load_aime_splits(), strict=True):
        print(write_split(name, examples, out))


if __name__ == "__main__":
    main()
