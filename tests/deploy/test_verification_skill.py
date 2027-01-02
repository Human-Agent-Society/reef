"""The journeys of the verification skill, run as its reader runs them against a real server."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType

import psutil
import pytest

ROOT = Path(__file__).parents[2]
SKILL = ROOT / ".agents/skills/verify-reef"
FEATURES = sorted(path for path in (SKILL / "features").glob("*.md") if path.name != "README.md")
LAUNCH = re.search(r"```bash\n(.*?)```", (SKILL / "SKILL.md").read_text(encoding="utf-8"), re.DOTALL)


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verification_instance", SKILL / "instance.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture
def instances(tmp_path):
    """A directory whose instances are stopped after the test, also when its command was killed at the timeout."""
    yield tmp_path
    for record in tmp_path.rglob("instance.json"):
        subprocess.run(
            [sys.executable, str(SKILL / "instance.py"), "stop", str(record.parent)], check=True, timeout=90
        )


@pytest.mark.integration
@pytest.mark.parametrize("feature", FEATURES, ids=lambda path: path.stem)
def test_the_journey_of_each_mapped_feature_passes_and_keeps_its_exchanges(feature, instances):
    assert LAUNCH is not None
    (journey,) = re.findall(r"```bash\n(.*?)```", feature.read_text(encoding="utf-8"), re.DOTALL)
    script = f"set -eu\n{LAUNCH[1]}{journey}"
    env = {**os.environ, "TMPDIR": str(instances), "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    done = subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=240)
    logs = "\n".join(path.read_text() for path in instances.glob("*/reef/reef.log"))
    assert done.returncode == 0, done.stdout + done.stderr + logs
    exchanges = [json.loads(path.read_text()) for path in instances.glob("*/reef/exchanges/*.json")]
    assert len(exchanges) == len(re.findall(r"\bcall [a-z]", journey))
    assert all(exchange["passed"] for exchange in exchanges)


@pytest.mark.integration
def test_a_failed_start_leaves_no_process(instances):
    command = [sys.executable, str(SKILL / "instance.py"), "start", str(instances / "reef"), "--", "--no-such-option"]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    instance = json.loads((instances / "reef/instance.json").read_text())
    assert done.returncode != 0
    assert "reef did not become ready" in done.stderr
    assert not psutil.pid_exists(instance["stub"]["pid"])


def test_the_checkout_changes_with_a_new_file_and_with_each_edit_of_it(tmp_path, monkeypatch):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@example.org"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "start"], check=True)
    script = load_script()
    monkeypatch.setattr(script, "ROOT", tmp_path)
    seen = [script.checkout()]
    for text in ("a = 1", "a = 2"):
        (tmp_path / "new.py").write_text(text)
        seen.append(script.checkout())
    assert len(set(seen)) == 3


def test_an_answer_that_is_cut_short_is_a_failed_exchange(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # The request must not go there.
    monkeypatch.setenv("no_proxy", "")
    script = load_script()

    def answer(server: socket.socket) -> None:
        connection, _ = server.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nhalf")

    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(10)
        thread = threading.Thread(target=answer, args=(server,))
        thread.start()
        instance = {"token": "t", "url": f"http://127.0.0.1:{server.getsockname()[1]}"}
        exchange = script.call(instance, "GET", "/")
        thread.join(20)
    assert not thread.is_alive()
    assert exchange["status"] is None
    assert "IncompleteRead" in exchange["body"]


def test_the_feature_index_lists_every_feature():
    index = (SKILL / "features/README.md").read_text(encoding="utf-8")
    assert FEATURES
    assert sorted(re.findall(r"\]\(([a-z-]+\.md)\)", index)) == [path.name for path in FEATURES]
