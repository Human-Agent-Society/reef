#!/usr/bin/env python3
"""Check test ownership directories and the installed-wheel suite selection."""

import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: The owner directories of ``tests/`` and what each one tests. A misplaced test prints them.
TEST_DIRECTORIES = {
    "api": "HTTP contracts and service workflows across components",
    "artifact": "artifact repositories and scenario components",
    "cli": "the behavior of the CLI",
    "contributing": "repository policy, documentation, and checks across the shipped examples",
    "control": "scenario lifecycle, dispatcher coordination, and commit recovery",
    "core": "shared value contracts",
    "deploy": "deployment configuration, process startup, executors, and component selection",
    "evaluation": "candidate evaluation",
    "execution": "worker executors",
    "harness": "harness adapters, trees, and execution",
    "inference": "contracts that all engines share; engines/<engine>/ holds the behavior of one engine",
    "observability": "experiment tracking and traces",
    "packaging": "installed-package verification",
    "plugin_contracts": "plugin boundaries",
    "recipe": "shared recipe contracts and the built-in recipes from reef/control/recipe/",
    "recipes": "tests/recipes/<recipe>/: a cookbook recipe and its examples, also for a beta recipe",
    "reef_client": "the separate reef_client package",
    "routing": "the Semantic Router integration: policy, lifecycle, and the routing deployment",
    "samples": "the samples class of the training pipeline, the samples worker, and the generator",
    "sandbox": "execution in a sandbox: environment contracts, isolation, file transfer, and cleanup",
    "slime_backend": "contracts of the Slime training backend",
    "smoke": "opt-in runs against real harnesses and external services",
    "spindle_backend": "contracts of the Spindle training backend",
    "storage": "record persistence",
    "tinker_backend": "contracts of the Tinker training backend",
    "train": "the training pipeline, for every backend",
}


def is_test_module(path: Path) -> bool:
    return path.suffix == ".py" and (path.name.startswith("test_") or path.name.endswith("_test.py"))


def layout_errors(root: Path, paths: Iterable[Path]) -> list[str]:
    """Validate repository-relative paths, excluding rendered harness fixtures."""
    errors = []
    for path in sorted(paths):
        if path.is_relative_to("tests/harness/data/harness_goldens") or not is_test_module(path):
            continue
        parts = path.parts
        if len(parts) < 3 or parts[0] != "tests" or parts[1] not in TEST_DIRECTORIES:
            errors.append(f"{path}: place it in the directory that owns the behavior: {', '.join(TEST_DIRECTORIES)}")
        elif parts[1] == "recipes" and (
            len(parts) < 4
            or not any((root / location / parts[2]).is_dir() for location in ("recipes", "recipes/beta"))
        ):
            errors.append(f"{path}: use tests/recipes/<recipe>/ for an existing cookbook method")
    return errors


def wheel_errors(root: Path, entries: Iterable[str]) -> list[str]:
    """Reject stale, duplicate, or non-test paths before CI selects the wheel suite."""
    errors = []
    seen: set[str] = set()
    for entry in entries:
        path = Path(entry)
        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.is_relative_to("tests")
            or not is_test_module(path)
            or not (root / path).is_file()
        ):
            errors.append(f"tests/packaging/wheel-tests.txt: invalid test module {entry!r}")
        elif entry in seen:
            errors.append(f"tests/packaging/wheel-tests.txt: duplicate test module {entry!r}")
        seen.add(entry)
    if not seen:
        errors.append("tests/packaging/wheel-tests.txt: the installed-wheel suite must not be empty")
    return errors


def main() -> int:
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "tests"], cwd=ROOT
    ).decode()
    paths = {Path(name) for name in files.split("\0") if name and (ROOT / name).is_file()}
    errors = layout_errors(ROOT, paths)
    entries = (ROOT / "tests/packaging/wheel-tests.txt").read_text().splitlines()
    errors.extend(wheel_errors(ROOT, entries))
    for error in errors:
        print(error)
    if any("owns the behavior" in error for error in errors):
        print("\n".join(f"  tests/{name}/: {purpose}" for name, purpose in TEST_DIRECTORIES.items()))
    if errors:
        return 1
    print("Test placement and installed-wheel selection passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
