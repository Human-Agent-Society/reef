"""OPSD on terminal tasks: the served model attempts Harbor tasks, and each step trains a fixed mix of attempts.

The served model attempts tasks with mini-swe-agent (``mini_agent.py``), ``--concurrency`` attempts at a time,
without a hint. The task's own tests score each attempt. A step takes the first ``--failed`` failed attempts and
the first ``--solved`` solved attempts that finish; a further attempt of a kind that is full is left out. For each
attempt of the step, the script reports the score and the hint of the task, then asks Reef for one job on exactly
those samples (the recipe file sets ``training-mode: manual``). While the job trains, the attempts go on with the
version that serves, and they fill the next step: a step can hold attempts of the version before.

A stronger model wrote the hints before the run: ``--hints`` is a JSON object from task name to hint text. The
hint reaches only the teacher of a failed attempt (``reef.samples.distill:HintSamples``).

Run it against ``serve.yaml`` beside this file, once the scenario mounts ``recipe.yaml``:

    python recipes/opsd/examples/terminal/run.py --tasks-root <task directories> --task-list <names, one a line> \\
        --hints <hints.json> --work-dir <directory> --steps 150

The script writes one line for each attempt to ``<work-dir>/attempts.jsonl`` and one for each step to
``<work-dir>/steps.jsonl``. It needs ``REEF_TOKEN``, Docker for the task containers, and the ``mini-swe-agent``
package.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from reef_client import ReefClient, ReefClientError

from reef.harness.harbor.rollouts import TaskRollout, TaskRolloutRunner, task_identity

#: mini-swe-agent in the process of the trial; the runner binds the three placeholders to its capture proxy.
AGENT: Mapping[str, object] = {
    "import_path": "mini_agent:MiniAgent",
    "model_name": "openai/{model}",
    "kwargs": {"api_base": "{base_url}/v1", "api_key": "{api_key}"},
}
#: The metrics of a training commit that a step's line keeps.
STEP_METRICS = ("loss", "opsd", "distill", "grad_norm", "unrenderable", "rollout/", "step_time")


def task_cycle(names: Sequence[str], seed: int) -> Iterator[str]:
    """The task names in a new random order for each pass over them, without end."""
    generator = random.Random(seed)
    while True:
        order = list(names)
        generator.shuffle(order)
        yield from order


def attempt_kind(rollout: TaskRollout, threshold: float) -> str:
    """``solved`` or ``failed`` for a scored attempt with a recorded call; ``unscored`` for any other."""
    if rollout.reward is None or not rollout.receipts:
        return "unscored"
    return "solved" if rollout.reward >= threshold else "failed"


def report_attempt(client: ReefClient, scenario: str, rollout: TaskRollout, hint: str) -> str:
    """Report the attempt's score with the hint of its task; return the ID of the sample that Reef makes of it.

    The report references the last call of the attempt, and Reef finds the earlier calls from it.
    """
    payload = {
        "score": rollout.reward,
        "feedback": f"verifier reward {rollout.reward} on {rollout.name}",
        "metadata": {
            "teacher_context": hint,
            "task": task_identity(rollout.task_path),
            "rollout": {"id": rollout.rollout_id, "trial_uri": rollout.trial_uri},
        },
    }
    answer = client.report(scenario, payload, references=[rollout.receipts[-1]])
    # Reef makes one sample of a report: the scenario, the report's ID and the index 0.
    return f"{scenario}.{answer['agent_record_id']}:0"


def stored_sample_ids(client: ReefClient, scenario: str) -> set[str]:
    """The IDs of every sample that the scenario stores."""
    found: set[str] = set()
    after = 0
    while True:
        page = client.get(f"/reef/scenarios/{scenario}/samples?after={after}&limit=1000")
        found.update(sample["sample_id"] for sample in page["samples"])
        if not page["samples"] or page.get("next") in (None, after):
            return found
        after = page["next"]


def commits_after(client: ReefClient, scenario: str, commit_number: int) -> list[dict]:
    """Every commit of the scenario with a number above ``commit_number``. Reef gives the commits in pages."""
    found: list[dict] = []
    while True:
        page = client.get(f"/reef/scenarios/{scenario}/commits?after_commit_number={commit_number}&limit=100")
        found.extend(page["commits"])
        if page.get("next_after_commit_number") is None:
            return found
        commit_number = page["next_after_commit_number"]


def train_step(client: ReefClient, scenario: str, step: int, sample_ids: Sequence[str], timeout_s: float) -> dict:
    """Ask for one job on ``sample_ids`` and wait until its version serves; return the training commit.

    Reef makes a sample of a report a moment after the report arrives, so the request waits for the samples first.
    A report that the samples class skipped has no sample, and the job trains the others. ``RuntimeError``: the job
    failed, or Reef refused the request and started no job. ``TimeoutError``: no new version serves within
    ``timeout_s``.
    """
    deadline = time.monotonic() + timeout_s
    wanted = set(sample_ids)
    stored = stored_sample_ids(client, scenario)
    while not wanted <= stored and time.monotonic() < deadline - timeout_s + 120:
        time.sleep(5)
        stored = stored_sample_ids(client, scenario)
    samples = [sample_id for sample_id in sample_ids if sample_id in stored]
    head = max((commit["commit_number"] for commit in commits_after(client, scenario, 0)), default=0)
    body = {"text": f"OPSD step {step}", "session": "opsd-terminal", "artifact_id": "", "samples": samples}
    client.post("/reef/train", scenario, body)
    while time.monotonic() < deadline:
        new = commits_after(client, scenario, head)
        served = [commit for commit in new if commit["operation"] == "training" and commit["activated"]]
        # The job's last commit holds the count of the samples that trained.
        finished = [commit for commit in new if job_event(commit) == "finished"]
        if served and finished and client.get(f"/reef/scenarios/{scenario}/inference/status")["state"] == "ready":
            return {
                **served[-1],
                "requested_samples": len(samples),
                "trained_samples": finished[-1]["metrics"].get("samples"),
            }
        failed = [commit for commit in new if job_event(commit) == "failed"]
        if failed:
            raise RuntimeError(f"step {step}: the job failed: {json.dumps(failed[-1]['metrics'])[:2000]}")
        # Reef refused the request before any job started, for example for a batch that the training GPUs
        # cannot share evenly. It commits the reason and starts nothing, so no later commit would end the wait.
        refused = [
            commit for commit in new if isinstance(commit.get("metrics"), Mapping) and commit["metrics"].get("skipped")
        ]
        if refused:
            reason = refused[-1]["metrics"].get("error") or refused[-1]["metrics"]["skipped"]
            raise RuntimeError(f"step {step}: Reef started no job: {str(reason)[:2000]}")
        time.sleep(10)
    raise TimeoutError(f"step {step}: no new version serves after {timeout_s:.0f} s")


def job_event(commit: Mapping[str, object]) -> str:
    """The training job's event that the commit records: ``submitted``, ``checkpoint``, ``finished``, or empty."""
    metrics = commit.get("metrics")
    job = metrics.get("training_job") if isinstance(metrics, Mapping) else None
    return str(job.get("event", "")) if isinstance(job, Mapping) else ""


def write_line(path: Path, line: Mapping[str, object]) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(line) + "\n")


async def run(arguments: argparse.Namespace) -> None:
    names = [line.strip() for line in arguments.task_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    hints: dict[str, str] = json.loads(arguments.hints.read_text(encoding="utf-8"))
    # A task without a hint gives its failed attempts no teacher, so the run leaves it out.
    names = [name for name in names if hints.get(name, "").strip()]
    if not names:
        raise SystemExit("no task of --task-list has a hint in --hints")
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    client = ReefClient(arguments.url, token=os.environ["REEF_TOKEN"], timeout_s=900)
    runner = TaskRolloutRunner(
        reef_url=arguments.url,
        scenario=arguments.scenario,
        model=arguments.model,
        work_dir=arguments.work_dir / "rollouts",
        token=os.environ["REEF_TOKEN"],
        agent=AGENT,
        # The script reports an attempt itself, with the hint, and only when the step takes the attempt.
        is_reporting=False,
    )
    # The scenario's engine loads the model after the recipe mounts: no attempt starts before it serves.
    while client.get(f"/reef/scenarios/{arguments.scenario}/inference/status")["state"] != "ready":
        await asyncio.sleep(5)
    quota = {"failed": arguments.failed, "solved": arguments.solved}
    attempts_log, steps_log = arguments.work_dir / "attempts.jsonl", arguments.work_dir / "steps.jsonl"
    tasks = task_cycle(names, arguments.seed)

    async def attempt(name: str) -> TaskRollout | None:
        """One attempt at the task; None when it fails to run or passes the guard time."""
        try:
            return await asyncio.wait_for(runner.run_async(arguments.tasks_root / name), arguments.attempt_guard_s)
        except Exception as error:
            # One broken attempt must not end the run: its line keeps the reason.
            write_line(attempts_log, {"task": name, "error": f"{type(error).__name__}: {error}"})
            return None

    in_flight: set[asyncio.Task[TaskRollout | None]] = set()
    taken: dict[str, list[str]] = {"failed": [], "solved": []}
    seen = {"failed": 0, "solved": 0, "unscored": 0}
    training: asyncio.Task[dict] | None = None
    step, started = arguments.first_step, time.monotonic()
    while step < arguments.steps:
        is_full = all(len(taken[kind]) >= quota[kind] for kind in quota)
        # 1. Both kinds are full and no job trains: one job trains exactly these samples, and the next step
        #    starts to fill. The last step has no next one.
        if is_full and training is None:
            sample_ids = [*taken["failed"], *taken["solved"]]
            training = asyncio.create_task(
                asyncio.to_thread(train_step, client, arguments.scenario, step, sample_ids, arguments.step_timeout_s)
            )
            finished_attempts = dict(seen)
            taken = {"failed": [], "solved": []}
            seen = {"failed": 0, "solved": 0, "unscored": 0}
            is_full = step + 1 >= arguments.steps
        # 2. New attempts start while the step still needs one. A full step waits for the job that trains.
        while not is_full and len(in_flight) < arguments.concurrency:
            in_flight.add(asyncio.create_task(attempt(next(tasks))))
        waited: set[asyncio.Task] = set(in_flight) if training is None else {*in_flight, training}
        done, _ = await asyncio.wait(waited, return_when=asyncio.FIRST_COMPLETED)
        in_flight -= done
        for finished in done:
            if finished is training:
                continue
            rollout = finished.result()
            if rollout is None:
                continue
            kind = attempt_kind(rollout, arguments.success_reward_threshold)
            seen[kind] += 1
            line: dict[str, object] = {
                "step": step if training is None else step + 1,
                "task": rollout.name,
                "reward": rollout.reward,
                "kind": kind,
                "calls": len(rollout.receipts),
                "failed_calls": rollout.failed_calls,
                "aborted_calls": rollout.aborted_calls,
                "error": rollout.error,
                "trial_uri": rollout.trial_uri,
            }
            # 3. The step takes the attempt when its kind is not full yet. Only then does Reef get a report.
            if kind in quota and len(taken[kind]) < quota[kind]:
                try:
                    sample_id = await asyncio.to_thread(
                        report_attempt, client, arguments.scenario, rollout, hints[rollout.name]
                    )
                except (ReefClientError, OSError) as error:
                    line["error"] = f"report: {error}"
                else:
                    taken[kind].append(sample_id)
                    line["sample_id"] = sample_id
            write_line(attempts_log, line)
        # 4. The job's version serves: the step is done.
        if training is not None and training in done:
            commit = training.result()
            metrics = {
                name: value
                for name, value in (commit.get("metrics") or {}).items()
                if any(part in name for part in STEP_METRICS)
            }
            summary = {
                "step": step,
                "commit": commit["commit_number"],
                "requested_samples": commit["requested_samples"],
                "trained_samples": commit["trained_samples"],
                "finished_attempts": finished_attempts,
                "elapsed_s": round(time.monotonic() - started),
                "metrics": metrics,
            }
            write_line(steps_log, summary)
            print(json.dumps(summary), flush=True)
            training = None
            step += 1
    for remaining in in_flight:
        remaining.cancel()
    await asyncio.gather(*in_flight, return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-root", type=Path, required=True, help="The directory of the Harbor task directories.")
    parser.add_argument("--task-list", type=Path, required=True, help="A file of task directory names, one a line.")
    parser.add_argument("--hints", type=Path, required=True, help="A JSON object from task name to hint text.")
    parser.add_argument("--work-dir", type=Path, required=True, help="Where the trials and the two logs go.")
    parser.add_argument("--url", default=os.environ.get("REEF_URL", "http://127.0.0.1:8900"), help="Reef's URL.")
    parser.add_argument("--scenario", default="opsd-terminal", help="The scenario that mounts recipe.yaml.")
    parser.add_argument("--model", default="active", help="The model name that the agent asks Reef for.")
    parser.add_argument("--steps", type=int, default=150, help="The optimizer steps of the run.")
    parser.add_argument(
        "--first-step",
        type=int,
        default=0,
        help="The number of the first step: the count of steps that an earlier call of the script trained.",
    )
    parser.add_argument("--failed", type=int, default=16, help="The failed attempts of one step.")
    parser.add_argument("--solved", type=int, default=16, help="The solved attempts of one step.")
    parser.add_argument("--concurrency", type=int, default=48, help="The attempts that run at the same time.")
    parser.add_argument("--seed", type=int, default=0, help="The seed of the task order.")
    parser.add_argument("--success-reward-threshold", type=float, default=1.0, help="As in recipe.yaml.")
    parser.add_argument("--attempt-guard-s", type=float, default=1500.0, help="The most seconds of one attempt.")
    parser.add_argument("--step-timeout-s", type=float, default=7200.0, help="The most seconds of one job.")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
