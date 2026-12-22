"""Finite campaign reporting and shutdown, without a GPU or model endpoint."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from recipes.ace.examples.servelearnbench import campaign


def test_model_probe_starts_with_the_installed_reef_interfaces() -> None:
    # The probe imports the optional benchmark package; without it there is nothing to start.
    pytest.importorskip("servelearnbench")
    subprocess.run(
        [sys.executable, "-m", "recipes.ace.examples.servelearnbench.check_model", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def complete_results(tmp_path: Path) -> Path:
    output = tmp_path / "reference"
    output.mkdir()
    for arm, serving_count in (("blind", 0), ("ace", 84)):
        rows = [{"config": {}}]
        for phase, count in (("serving", serving_count), ("test", 41)):
            rows.extend(
                {"phase": phase, "window": 0, "task_id": f"{phase}-{index}", "reward": 1.0} for index in range(count)
            )
        (output / f"{arm}.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    jobs = output / "reef" / "harness" / ".training" / "jobs"
    for index in range(84):
        path = jobs / str(index)
        path.mkdir(parents=True)
        (path / "outcome.json").write_text(
            json.dumps(
                {"error": None, "metrics": {"model_calls": 2, "model_input_tokens": 10, "model_output_tokens": 5}}
            )
        )
    return output


def test_comparison_requires_all_episodes_updates_and_successful_execution(complete_results: Path) -> None:
    assert campaign.summarize_results(complete_results)["held_out_mean_reward"] is None
    complete = campaign.summarize_results(complete_results, successful=True)
    assert complete["complete"] is True
    assert complete["held_out_mean_reward"] == {"blind": 1.0, "ace": 1.0}
    assert complete["method_usage"] == {"calls": 168, "input_tokens": 840, "output_tokens": 420}
    ace_path = complete_results / "ace.jsonl"
    original = ace_path.read_text()
    ace_path.write_text(original.replace('"test-40"', '"different-test"'))
    assert campaign.summarize_results(complete_results, successful=True)["held_out_mean_reward"] is None
    ace_path.write_text(original)
    (complete_results / "reef" / "harness" / ".training" / "jobs" / "83" / "outcome.json").unlink()
    assert campaign.summarize_results(complete_results, successful=True)["held_out_mean_reward"] is None
    ace_path.write_text('{"config": {}}\n')
    assert campaign.summarize_results(complete_results, successful=True)["complete"] is False


@pytest.mark.parametrize("archive_fails", [False, True], ids=["complete", "archive-error"])
def test_terminal_status_counts_saved_episodes_and_requires_archive(
    tmp_path: Path, complete_results: Path, monkeypatch: pytest.MonkeyPatch, archive_fails: bool
) -> None:
    example = tmp_path / "recipes" / "ace" / "examples" / "servelearnbench"
    example.mkdir(parents=True)
    (example / "serve_model.sh").write_text("#!/bin/bash\nexec sleep 60\n")
    (example / "check_model.py").write_text("raise SystemExit(0)\n")
    (example / "run.sh").write_text('exec "$REEF_TEST_PYTHON" "$REEF_TEST_RUNNER" "$@"\n')
    (example / "runner.py").write_text(
        "import os, shutil, sys\nfrom pathlib import Path\n"
        "arm = sys.argv[sys.argv.index('--method') + 1]\n"
        "reference = Path(os.environ['REEF_TEST_REFERENCE'])\n"
        "work = Path(os.environ['REEF_WORK'])\n"
        "shutil.copy2(reference / f'{arm}.jsonl', work.parent / f'{arm}.jsonl')\n"
        "if arm == 'ace':\n    shutil.copytree(reference / 'reef', work)\n"
    )
    monkeypatch.setenv("REEF_TEST_PYTHON", sys.executable)
    monkeypatch.setenv("REEF_TEST_RUNNER", str(example / "runner.py"))
    monkeypatch.setenv("REEF_TEST_REFERENCE", str(complete_results))
    output = tmp_path / "results"
    monkeypatch.setattr(campaign, "__file__", str(example / "campaign.py"))
    monkeypatch.setattr(campaign.sys, "argv", ["campaign.py", "--out", str(output)])
    monkeypatch.setattr(campaign.signal, "signal", lambda signum, handler: None)
    monkeypatch.setattr(campaign.urllib.request, "urlopen", lambda url, timeout: contextlib.nullcontext())
    if archive_fails:

        def fail_archive(output: Path) -> None:
            raise OSError("archive unavailable")

        monkeypatch.setattr(campaign, "archive_reef_state", fail_archive)
        with pytest.raises(OSError, match="archive unavailable"):
            campaign.main()
    else:
        campaign.main()
    status = json.loads((output / "status.json").read_text())
    assert status["complete"] is not archive_fails
    assert status["state"] == ("failed" if archive_fails else "complete")
    assert status["episode_counts"] == {"blind": 41, "ace": 125}
    assert "saved_episodes" not in status
    assert json.loads((output / "summary.json").read_text())["complete"] is not archive_fails


def test_failed_compatibility_check_reaps_model_and_preserves_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    example = tmp_path / "recipes" / "ace" / "examples" / "servelearnbench"
    example.mkdir(parents=True)
    (example / "serve_model.sh").write_text("#!/bin/bash\necho $$\nexec sleep 60\n")
    (example / "check_model.py").write_text("import time\ntime.sleep(0.2)\nraise SystemExit(7)\n")
    output = tmp_path / "results"
    runtime_config = output / "reef" / "run" / "runtime.yaml"
    runtime_config.parent.mkdir(parents=True)
    runtime_config.write_text("private configuration\n")
    runtime_config.chmod(0o600)
    monkeypatch.setattr(campaign, "__file__", str(example / "campaign.py"))
    monkeypatch.setattr(campaign.sys, "argv", ["campaign.py", "--out", str(output)])
    monkeypatch.setattr(campaign.signal, "signal", lambda signum, handler: None)
    monkeypatch.setattr(campaign.urllib.request, "urlopen", lambda url, timeout: contextlib.nullcontext())
    with pytest.raises(RuntimeError, match="compatibility check failed"):
        campaign.main()
    model_pid = int((output / "model.log").read_text().strip())
    with pytest.raises(ProcessLookupError):
        os.kill(model_pid, 0)
    assert json.loads((output / "status.json").read_text())["state"] == "failed"
    assert json.loads((output / "summary.json").read_text())["held_out_mean_reward"] is None
    assert not (output / "reef").exists()
    with tarfile.open(output / "reef.tar.gz") as archive:
        assert archive.getmember("reef/run/runtime.yaml").mode == 0o600
        archived_config = archive.extractfile("reef/run/runtime.yaml")
        assert archived_config is not None
        assert archived_config.read() == b"private configuration\n"
