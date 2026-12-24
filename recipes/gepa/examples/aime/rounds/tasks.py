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
import hashlib
import json
import random
import shutil
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

TEMPLATE = Path(__file__).with_name("task")
#: The loader of GEPA's AIME quickstart pins no revision of the datasets. These do, and the hash of the splits catches
#: a change of their content.
TRAIN_REVISION = "13f9e12f613e720c2a2b2f345dd04b998a29494d"
TEST_REVISION = "c94da77eb22bbd6439e62a323bec18493a421302"
SPLIT_SIZES = {"train": 45, "validation": 45, "test": 150}
SPLITS_SHA256 = "74e81306a9a1debadd64c49a4ab3588615f7bb698b695a59c17c65dd3b895185"


def load_aime_splits() -> dict[str, list[dict]]:
    """The splits of upstream's ``examples/aime_math``, each a list of ``{"input", "answer"}``; an example of the train
    and the validation split also has its solution in ``additional_context``. ``RuntimeError`` when they changed."""
    from datasets import load_dataset

    source = [
        {
            "input": item["problem"],
            "additional_context": {"solution": item["solution"]},
            "answer": f"### {item['answer']}",
        }
        for item in load_dataset("AI-MO/aimo-validation-aime", "default", split="train", revision=TRAIN_REVISION)
    ]
    random.Random(0).shuffle(source)
    middle = len(source) // 2
    # The quickstart repeats the 30 problems of AIME 2025 five times.
    test = [
        {"input": item["problem"], "answer": f"### {item['answer']}"}
        for item in load_dataset("MathArena/aime_2025", "default", split="train", revision=TEST_REVISION)
    ] * 5
    splits = {"train": source[:middle], "validation": source[middle:], "test": test}
    sizes = {name: len(examples) for name, examples in splits.items()}
    if sizes != SPLIT_SIZES:
        raise RuntimeError(f"the sizes of the AIME splits changed: {sizes} instead of {SPLIT_SIZES}")
    digest = splits_sha256(splits)
    if digest != SPLITS_SHA256:
        raise RuntimeError(f"the content of the AIME splits changed: SHA-256 {digest} instead of {SPLITS_SHA256}")
    return splits


def splits_sha256(splits: Mapping[str, list[dict]]) -> str:
    return hashlib.sha256((json.dumps(splits, indent=2, sort_keys=True) + "\n").encode()).hexdigest()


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
    for name, examples in load_aime_splits().items():
        print(write_split(name, examples, out))


if __name__ == "__main__":
    main()
