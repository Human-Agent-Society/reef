"""Run the fixed banking_l1 window-zero comparison beside the model on Volt.

ProcessScope owns local children and their shutdown. The existing launcher,
native benchmark and harness recipe own serving, episodes and learning.
Volt archives the output directory when this finite job exits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import FrameType

from reef.execution.processes import ProcessRequest, ProcessScope


def archive_reef_state(output: Path) -> None:
    """Keep private file modes inside an archive the Volt uploader can read."""
    work = output / "reef"
    if not work.exists():
        return
    with tarfile.open(output / "reef.tar.gz", "w:gz") as archive:
        archive.add(work, arcname="reef")
    shutil.rmtree(work)


def summarize_results(output: Path, *, successful: bool = False) -> dict[str, object]:
    """Read saved episodes and updates; expose a comparison only for complete arms."""
    arms = {}
    test_tasks: dict[str, set[str]] = {}
    complete = successful
    for arm in ("blind", "ace"):
        path = output / f"{arm}.jsonl"
        phases = {phase: {"episodes": 0, "reward_sum": 0.0} for phase in ("serving", "test")}
        task_ids: set[str] = set()
        test_tasks[arm] = set()
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("result rows must be JSON objects")
                if "config" in row:
                    continue
                phase, reward, task_id = row["phase"], row["reward"], row["task_id"]
                if phase not in phases or row["window"] != 0 or not isinstance(task_id, str):
                    raise ValueError("unexpected phase, window or task ID")
                if isinstance(reward, bool) or not isinstance(reward, int | float) or not math.isfinite(reward):
                    raise ValueError("reward must be finite")
                if task_id in task_ids:
                    raise ValueError("duplicate task in a fresh campaign")
                task_ids.add(task_id)
                if phase == "test":
                    test_tasks[arm].add(task_id)
                phases[phase]["episodes"] += 1
                phases[phase]["reward_sum"] += reward
        expected_serving = 84 if arm == "ace" else 0
        arm_complete = phases["serving"]["episodes"] == expected_serving and phases["test"]["episodes"] == 41
        complete = complete and arm_complete
        arms[arm] = {"complete": arm_complete, "phases": phases}

    updates = list((output / "reef" / "harness" / ".training" / "jobs").glob("*/outcome.json"))
    model_calls, input_tokens, output_tokens = 0, 0, 0
    update_errors = 0
    for path in updates:
        outcome = json.loads(path.read_text())
        update_errors += bool(outcome["error"])
        metrics = outcome["metrics"]
        model_calls += metrics["model_calls"]
        input_tokens += metrics["model_input_tokens"]
        output_tokens += metrics["model_output_tokens"]
    complete = complete and test_tasks["blind"] == test_tasks["ace"] and len(updates) == 84 and update_errors == 0
    comparison = {arm: arms[arm]["phases"]["test"]["reward_sum"] / 41 for arm in arms} if complete else None
    return {
        "complete": complete,
        "arms": arms,
        "held_out_mean_reward": comparison,
        "updates": len(updates),
        "update_errors": update_errors,
        "method_usage": {"calls": model_calls, "input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "status.json").exists() or any(output.glob("*.jsonl")):
        raise ValueError("use a new output directory; interrupted runs cannot resume")
    example = Path(__file__).resolve().parent
    root = example.parents[3]
    environment = dict(os.environ)
    environment.update(
        REEF_UPSTREAM_URL="http://127.0.0.1:8000",
        REEF_MODEL="qwen3-32b",
        REEF_WORK=str(output / "reef"),
        PYTHONUNBUFFERED="1",
    )
    environment.pop("REEF_UPSTREAM_API_KEY", None)
    scope = ProcessScope()
    started = time.monotonic()
    deadline = started + 7 * 3600
    state: dict[str, object] = {"state": "starting_model", "complete": False, "exit_codes": {}}
    exit_codes: dict[str, int] = {}
    completed = False

    def stop(signum: int, frame: FrameType | None) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, stop)

    def request(command: tuple[str, ...], log_name: str) -> ProcessRequest:
        return ProcessRequest(
            argv=("bash", "-c", 'exec "$@" >"$REEF_CHILD_LOG" 2>&1', "reef-command", *command),
            cwd=root,
            env={**environment, "REEF_CHILD_LOG": str(output / log_name)},
            timeout_seconds=max(0.01, deadline - time.monotonic()),
            grace_seconds=20,
            capture_stdout=False,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            print(json.dumps(state), flush=True)
            model = executor.submit(scope.run, request(("bash", str(example / "serve_model.sh")), "model.log"))
            readiness_deadline = min(deadline, started + 1800)
            while True:
                if model.done():
                    raise RuntimeError("model exited during startup; see model.log")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5):
                        break
                except (urllib.error.URLError, TimeoutError) as error:
                    if time.monotonic() >= readiness_deadline:
                        raise TimeoutError("model did not become ready within 30 minutes") from error
                    time.sleep(2)
            check = scope.run(
                request(
                    (
                        sys.executable,
                        str(example / "check_model.py"),
                        "--upstream-url",
                        environment["REEF_UPSTREAM_URL"],
                        "--model",
                        environment["REEF_MODEL"],
                    ),
                    "model-check.log",
                )
            )
            if check.exit_code != 0 or check.reason != "exited":
                raise RuntimeError("model compatibility check failed; see model-check.log")
            for arm in ("blind", "ace"):
                state["state"] = f"running_{arm}"
                print(json.dumps({"stage": state["state"]}), flush=True)
                (output / "stage.txt").write_text(f"running_{arm}\n")
                command = (
                    "bash",
                    str(example / "run.sh"),
                    "--scenario",
                    "banking_l1",
                    "--method",
                    arm,
                    "--reef-scenario",
                    f"volt-{arm}-001",
                    "--reasoning-effort",
                    "default",
                    "--windows",
                    "0",
                    "--out",
                    str(output / f"{arm}.jsonl"),
                )
                runner = executor.submit(scope.run, request(command, f"{arm}.log"))
                next_progress = time.monotonic()
                while not runner.done():
                    if model.done():
                        raise RuntimeError("model exited during the campaign; see model.log")
                    state["elapsed_seconds"] = time.monotonic() - started
                    if time.monotonic() >= next_progress:
                        result_path = output / f"{arm}.jsonl"
                        if result_path.exists():
                            with result_path.open() as result_file:
                                state["saved_episodes"] = max(0, sum(1 for line in result_file) - 1)
                        else:
                            state["saved_episodes"] = 0
                        print(json.dumps(state), flush=True)
                        next_progress = time.monotonic() + 60
                    (output / "status.json").write_text(json.dumps(state, indent=2) + "\n")
                    time.sleep(2)
                result = runner.result()
                service_log = output / "reef" / "reef.log"
                if service_log.exists():
                    shutil.copy2(service_log, output / f"reef-{arm}.log")
                exit_codes[arm] = result.exit_code
                if result.exit_code != 0 or result.reason != "exited":
                    raise RuntimeError(f"{arm} stopped with {result.reason}; see {arm}.log")
                print(json.dumps({"stage": f"finished_{arm}"}), flush=True)
            summary = summarize_results(output, successful=True)
            if not summary["complete"]:
                raise RuntimeError("processes exited but the expected episodes or updates are missing")
            completed = True
        finally:
            scope.request_stop(grace_seconds=20)
            scope.wait_closed(timeout_seconds=30)
            summary = None
            try:
                try:
                    summary = summarize_results(output, successful=completed)
                finally:
                    archive_reef_state(output)
                state["complete"] = completed
            finally:
                state["state"] = "complete" if state["complete"] else "failed"
                state["elapsed_seconds"] = time.monotonic() - started
                state["exit_codes"] = exit_codes
                state.pop("saved_episodes", None)
                if summary is not None:
                    state["episode_counts"] = {
                        arm: sum(phase["episodes"] for phase in result["phases"].values())
                        for arm, result in summary["arms"].items()
                    }
                    if not state["complete"]:
                        summary.update(complete=False, held_out_mean_reward=None)
                    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                (output / "status.json").write_text(json.dumps(state, indent=2) + "\n")
                (output / "stage.txt").write_text(str(state["state"]) + "\n")
            print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
