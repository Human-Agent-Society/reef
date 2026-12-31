"""Optional pytest plugin to check order and hash-seed independence of surviving regression cases."""

import csv
import os
import random
import sys
from pathlib import Path

import pytest


def candidates(path: Path, commit: str = "") -> set[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        selections = set()
        for row in rows:
            if commit and not row["commit"].startswith(commit):
                continue
            if not commit and row["signal"] == "other":
                continue
            tests = [t for t in row["replay_candidates"].split() if not t.startswith("tests/smoke/")]
            if os.environ.get("REEF_SAMPLE") and tests:
                tests = [random.Random(row["commit"] + os.environ["REEF_SAMPLE"]).choice(tests)]
            selections.update(tests)
        return selections


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    targets = candidates(Path(os.environ["REEF_HISTORY"]), os.environ.get("REEF_COMMIT", ""))
    kept, omitted = [], []
    for item in items:
        if item.nodeid.split("[", 1)[0] in targets:
            kept.append(item)
        else:
            omitted.append(item)
    config.hook.pytest_deselected(items=omitted)
    random.Random(int(os.environ["PYTHONHASHSEED"])).shuffle(kept)
    items[:] = kept


if __name__ == "__main__":
    files = sorted({node.split("::")[0] for node in candidates(Path(sys.argv[1]), os.environ.get("REEF_COMMIT", ""))})
    if not files:
        raise SystemExit("No surviving tests selected")
    os.environ["REEF_HISTORY"] = sys.argv[1]
    os.environ["PYTHONHASHSEED"] = str(int(sys.argv[2]))
    os.execv(
        sys.executable,
        [sys.executable, "-m", "pytest", "-p", "verification.replay", "-m", "not sandbox", *files, *sys.argv[3:]],
    )
