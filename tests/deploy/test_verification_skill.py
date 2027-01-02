"""The journeys of the verification skill, run as its reader runs them against a real server."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).parents[2]
SKILL = ROOT / ".agents/skills/verify-reef"
FEATURES = sorted(path for path in (SKILL / "features").glob("*.md") if path.name != "README.md")
LAUNCH = re.search(r"```sh\n(.*?)```", (SKILL / "SKILL.md").read_text(encoding="utf-8"), re.DOTALL)


@pytest.mark.integration
@pytest.mark.parametrize("feature", FEATURES, ids=lambda path: path.stem)
def test_the_journey_of_each_mapped_feature_passes_and_keeps_its_exchanges(feature, tmp_path):
    assert LAUNCH is not None
    (journey,) = re.findall(r"```bash\n(.*?)```", feature.read_text(encoding="utf-8"), re.DOTALL)
    script = f"set -euo pipefail\n{LAUNCH[1]}trap '$verify stop \"$D\"' EXIT\n{journey}"
    env = {**os.environ, "TMPDIR": str(tmp_path), "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    done = subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=240)
    logs = "\n".join(path.read_text() for path in tmp_path.glob("*/reef/reef.log"))
    assert done.returncode == 0, done.stdout + done.stderr + logs
    exchanges = [json.loads(path.read_text()) for path in tmp_path.glob("*/reef/exchanges/*.json")]
    assert len(exchanges) == len(re.findall(r"\bcall [a-z]", journey))
    assert all(exchange["passed"] for exchange in exchanges)


@pytest.mark.integration
def test_a_failed_start_leaves_no_process(tmp_path):
    command = [sys.executable, str(SKILL / "instance.py"), "start", str(tmp_path / "reef"), "--", "--no-such-option"]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    instance = json.loads((tmp_path / "reef/instance.json").read_text())
    assert done.returncode != 0
    assert "reef did not become ready" in done.stderr
    assert not psutil.pid_exists(instance["stub"]["pid"])


def test_the_feature_index_lists_every_feature():
    index = (SKILL / "features/README.md").read_text(encoding="utf-8")
    assert FEATURES
    assert sorted(re.findall(r"\]\(([a-z-]+\.md)\)", index)) == [path.name for path in FEATURES]
