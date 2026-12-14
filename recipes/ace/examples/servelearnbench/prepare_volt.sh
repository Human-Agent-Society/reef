#!/usr/bin/env bash
# Build an explicit code bundle; never upload a working tree or its .reef directory.
set -euo pipefail
example_dir="$(cd "$(dirname "$0")" && pwd)"
repo_dir="$(cd "$example_dir/../../../.." && pwd)"
cd "$repo_dir"
export PATH="$repo_dir/.venv/bin:$PATH"
destination="${1:?Usage: prepare_volt.sh NEW_BUNDLE_DIRECTORY}"
mkdir "$destination"
destination="$(cd "$destination" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
uv build --wheel --out-dir "$destination/wheels"
uv build --wheel --out-dir "$destination/wheels" third_party/reef-client
git clone --quiet https://github.com/Infini-AI-Lab/ServeLearnBench "$scratch/benchmark"
git -C "$scratch/benchmark" checkout --quiet 57aa919b5ae71d60c38a7ed559262447406f1e8b
uv build --wheel --out-dir "$destination/wheels" "$scratch/benchmark"
python - "$destination" <<'PY'
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path

destination = Path(sys.argv[1])
paths = subprocess.check_output(
    ["git", "ls-files", "--cached", "-z", "recipes/__init__.py", "recipes/ace"],
).decode().split("\0")
for name in paths:
    if not name:
        continue
    path = Path(name)
    target = destination / path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
constraints = []
for distribution in importlib.metadata.distributions():
    name = distribution.metadata["Name"]
    if name.lower().replace("_", "-") not in {"reef-infra", "reef-client", "servelearnbench"}:
        constraints.append(f"{name}=={distribution.version}")
(destination / "constraints.txt").write_text("\n".join(sorted(constraints)) + "\n")
source = {
    "reef_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "reef_client_commit": subprocess.check_output(
        ["git", "-C", "third_party/reef-client", "rev-parse", "HEAD"], text=True
    ).strip(),
    "benchmark_commit": "57aa919b5ae71d60c38a7ed559262447406f1e8b",
    "working_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD", "--binary"])).hexdigest(),
    "scope": "banking_l1 window 0; fresh Blind and ACE, each workers=1, sequential arms",
}
(destination / "source.json").write_text(json.dumps(source, indent=2) + "\n")
checksums = []
for path in sorted(destination.rglob("*")):
    if path.is_file():
        checksums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(destination)}")
(destination / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
print(f"Prepared {len(checksums)} files in {destination}")
PY
