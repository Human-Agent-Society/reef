"""Run sequential OPD batches and held-out AIME'24 evaluation through Reef."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml
from reef_client import ReefClient, ReefClientError


@dataclass(frozen=True)
class Question:
    id: str
    prompt: str
    answer: str = ""


def load_questions(path: Path) -> list[Question]:
    with path.open() as handle:
        return [Question(**json.loads(line)) for line in handle if line.strip()]


def boxed_answer(text: str) -> int | None:
    """Extract the final boxed integer; no answer guessed from intermediate work."""
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    remaining = text[start + len(r"\boxed{") :]
    match = re.match(r"\s*(?:\\text\{)?\s*([0-9]{1,3})\s*\}?\s*\}", remaining)
    return int(match.group(1)) if match else None


def write_json(path: Path, value: Any) -> None:
    """Publish complete metadata so an interrupted write cannot replace good state."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        handle.write(json.dumps(value, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def report_id(scenario: str, receipt: str) -> str:
    """Keep a report retry identical even when its first HTTP response was lost."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"reef:opd:{scenario}:{receipt}").hex


def served_history(artifacts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The artifacts that served, oldest first, of ``artifacts``, one component's rows of the ``/artifacts`` route.

    The last one serves now. The artifact of a training job serves only after the recipe's next round, so the newest
    row may not serve yet: the result leaves it out. ``RuntimeError`` for a history that holds more than one
    unserved update, or that is not a creation followed by training updates.
    """
    rows = list(reversed(artifacts))
    active = [index for index, row in enumerate(rows) if row["active"]]
    if rows and (
        rows[0]["operation"] != "creation"
        or any(row["operation"] != "training" for row in rows[1:])
        or len({row["artifact_id"] for row in rows}) != len(rows)
        or active not in ([len(rows) - 1], [len(rows) - 2])
    ):
        raise RuntimeError("Expected the newest artifact to serve, or one update that waits to serve")
    return rows[: active[0] + 1] if rows else []


def training_commits(
    commits: Sequence[dict[str, Any]], *, before: str, trained: str, reports: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """The commits of the job that trained the artifact ``trained`` on the samples of ``reports``, from ``before``.

    ``submitted`` is the commit that gave the samples to the job, and ``checkpoint`` the one that made the artifact.
    ``RuntimeError`` when ``commits`` do not show exactly this job.
    """
    jobs = [(commit, (commit.get("metrics") or {}).get("training_job") or {}) for commit in commits]
    checkpoints = [
        (commit, job)
        for commit, job in jobs
        if job.get("event") == "checkpoint" and commit["components"]["weights"] == trained
    ]
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected one training job that made {trained}")
    checkpoint, made = checkpoints[0]
    submissions = [
        commit
        for commit, job in jobs
        if job.get("event") == "submitted" and job.get("job_id") and job["job_id"] == made.get("job_id")
    ]
    # The training request names each sample ``recipe-round/<set>/<report>.<index>``, and a report of one call gives the
    # sample 0.
    if (
        len(submissions) != 1
        or submissions[0]["components"]["weights"] != before
        or sorted(name.rsplit("/", 1)[-1] for name in submissions[0]["metrics"]["training_request"]["samples"])
        != sorted(f"{report}.0" for report in reports)
    ):
        raise RuntimeError(
            f"The job that made {trained} did not train exactly the {len(reports)} given reports from {before}"
        )
    return {"submitted": submissions[0], "checkpoint": checkpoint}


def serves(client: ReefClient, scenario: str, artifact_id: str | None = None) -> bool:
    """Whether the engines of ``scenario`` answer with the weights of ``artifact_id``, or of any artifact without one.

    The artifact history may name a new artifact while the engines still answer with the one before it. The route
    answers 503 while Reef cannot read the state of the engines: they count as not ready then.
    """
    try:
        status = client.get(f"/reef/scenarios/{quote(scenario, safe='')}/inference/status")
    except ReefClientError as error:
        if error.status == 503:
            return False
        raise
    return status["state"] == "ready" and (artifact_id is None or status["artifact_id"] == artifact_id)


def check_recipe_run(client: ReefClient, scenario: str) -> None:
    """``RuntimeError`` when no recipe run trains ``scenario``, or when a job of the run failed."""
    path = f"/reef/scenarios/{quote(scenario, safe='')}/recipe-runs"
    runs = client.get(path)["runs"]
    running = [run for run in runs if run["state"] == "running"]
    if not running:
        ended = "; ".join(f"run {run['run_id']} {run['state']}: {run['reason']}" for run in runs)
        raise RuntimeError(f"No recipe run trains {scenario} ({ended or 'it has no run'})")
    for played in client.get(f"{path}/{running[0]['run_id']}")["rounds"]:
        training = played["training"]
        if training is not None and training["state"] == "failed":
            raise RuntimeError(f"Training failed: {training['error']}")


class Campaign:
    """One scenario with synchronous version boundaries and separate evaluation records."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        stack = yaml.safe_load(args.config.read_text())
        job_samples = json.loads(args.recipe_config.read_text())["job_samples"]
        if args.steps and job_samples != args.prompts_per_step * args.samples_per_prompt:
            raise ValueError(
                "The driver's prompts times samples per step must equal job_samples of the recipe's config"
            )
        if int(stack["inference"]["options"]["context-length"]) <= args.eval_tokens:
            raise ValueError("Inference context must fit evaluation tokens plus the prompt")
        self.client = ReefClient(args.url, token=os.environ.get("REEF_TOKEN"), timeout_s=args.timeout)
        self.output = args.output
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        settings.pop("resume", None)
        inputs = {
            name: file_digest(Path(settings[name])) for name in ("config", "recipe_config", "train_data", "eval_data")
        }
        inputs["driver"] = file_digest(Path(__file__))
        if args.resume:
            previous = json.loads((self.output / "config.json").read_text())
            # Parallelism and network timeouts do not change the sampling protocol.
            for key in ("concurrency", "timeout"):
                previous.pop(key, None)
                settings.pop(key, None)
            if previous != settings or json.loads((self.output / "inputs.json").read_text()) != inputs:
                raise ValueError("Resume requires the same protocol, input files, configuration and driver")
        else:
            self.output.mkdir(parents=True, exist_ok=False)
            write_json(self.output / "config.json", settings)
            write_json(self.output / "inputs.json", inputs)

    def artifacts(self) -> list[dict[str, Any]]:
        """The scenario's artifacts, newest first; one per snapshot in this one-component scenario."""
        try:
            result = self.client.get(f"/reef/scenarios/{quote(self.args.scenario, safe='')}/artifacts")
        except ReefClientError as error:
            if error.status == 404:
                return []
            raise
        return result["artifacts"]

    def wait_for_artifact(self, before: int) -> list[dict[str, Any]]:
        deadline = time.monotonic() + self.args.timeout
        while time.monotonic() < deadline:
            rows = self.history()
            count = len(rows) - 1
            if count == before + 1 and serves(self.client, self.args.scenario, rows[-1]["artifact_id"]):
                return rows
            if count > before + 1:
                raise RuntimeError("More than one training update occurred for this batch")
            check_recipe_run(self.client, self.args.scenario)
            time.sleep(2)
        raise TimeoutError(f"No publication after training step {before}")

    def wait_until_serving(self) -> None:
        """Return once the engines answer the scenario: they start after the scenario exists, and refuse calls before.
        ``TimeoutError`` when they do not within the timeout."""
        deadline = time.monotonic() + self.args.timeout
        while not serves(self.client, self.args.scenario):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{self.args.scenario} does not serve")
            time.sleep(2)

    def sample(self, work: tuple[Question, int, bool]) -> dict[str, Any]:
        question, seed, evaluation = work
        prompt = question.prompt
        if evaluation:
            prompt += "\nPlease reason step by step, and put your final answer within \\boxed{}."
        response, headers = self.client.post(
            "/v1/chat/completions",
            self.args.scenario,
            {
                "model": self.args.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 1.0,
                "top_p": 1.0,
                "seed": seed,
                "max_tokens": self.args.eval_tokens if evaluation else self.args.train_tokens,
                **({} if evaluation else {"return_token_ids": True}),
            },
        )
        receipt = headers.get("x-reef-agent-record-id")
        if not receipt:
            raise RuntimeError("Inference did not return a Reef receipt")
        # The persisted receipt identifies the weights used by this inference.
        record = self.client.get(
            f"/reef/scenarios/{quote(self.args.scenario, safe='')}/records/{quote(receipt, safe='')}"
        )
        artifact_id = record.get("artifact_id")
        if record.get("agent_record_id") != receipt or not artifact_id:
            raise RuntimeError("Inference receipt has no identifiable weight artifact")
        choice = response["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        return {
            "question_id": question.id,
            "seed": seed,
            "receipt": receipt,
            "artifact_id": artifact_id,
            "evaluation": evaluation,
            "response": content,
            "reasoning_content": message.get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"),
            "usage": response.get("usage", {}),
            "answer": question.answer if evaluation else None,
            "correct": boxed_answer(content) == int(question.answer) if evaluation else None,
        }

    def history(self) -> list[dict[str, Any]]:
        """The artifacts that served, oldest first; the last one serves (``served_history``)."""
        return served_history(self.artifacts())

    def collect(
        self,
        work: list[tuple[Question, int, bool]],
        filename: str,
        *,
        artifact_id: str | None = None,
        allow_new: bool = True,
    ) -> list[dict[str, Any]]:
        expected = {(question.id, seed): evaluation for question, seed, evaluation in work}
        if len(expected) != len(work) or not work:
            raise ValueError("Each batch needs unique, nonempty question/seed pairs")
        rows: dict[tuple[str, int], dict[str, Any]] = {}
        path = self.output / filename
        if path.exists():
            with path.open("r+b") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        # A killed append may leave only the last record incomplete.
                        handle.truncate(offset)
                        break
                    row = json.loads(line)
                    key = (row["question_id"], row["seed"])
                    if key in rows or key not in expected or row.get("evaluation") is not expected[key]:
                        raise ValueError(f"Unexpected or duplicate sample in {path}: {key}")
                    if not row.get("receipt") or not row.get("artifact_id"):
                        raise ValueError(f"Sample in {path} lacks a receipt or artifact ID")
                    rows[key] = row
        versions = {row["artifact_id"] for row in rows.values()}
        if len(versions) > 1 or (artifact_id is not None and versions - {artifact_id}):
            raise RuntimeError(f"Saved batch does not match expected artifact {artifact_id}: {versions}")
        if artifact_id is None and versions:
            artifact_id = next(iter(versions))
        missing = [item for item in work if (item[0].id, item[1]) not in rows]
        if missing and not allow_new:
            raise RuntimeError(f"Cannot regenerate missing samples from a historical snapshot: {filename}")
        failure: Exception | None = None
        with ThreadPoolExecutor(max_workers=self.args.concurrency) as pool, path.open("ab") as handle:
            futures = [pool.submit(self.sample, item) for item in missing]
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as error:
                    # Drain other completed requests before surfacing this failure.
                    failure = failure or error
                    continue
                if artifact_id is None:
                    artifact_id = row["artifact_id"]
                if row["artifact_id"] != artifact_id:
                    raise RuntimeError("Batch crossed a weight artifact boundary")
                handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                handle.flush()
                os.fsync(handle.fileno())
                rows[(row["question_id"], row["seed"])] = row
        if failure is not None:
            raise failure
        # Reports retain dataset order even though completed requests are saved immediately.
        return [rows[(question.id, seed)] for question, seed, _ in work]

    def evaluate(
        self,
        questions: list[Question],
        step: int,
        *,
        artifact_id: str | None = None,
        allow_new: bool = True,
    ) -> None:
        work = [(q, self.args.seed + repeat, True) for q in questions for repeat in range(self.args.eval_repeats)]
        started = time.monotonic()
        rows = self.collect(work, f"eval-{step:04d}.jsonl", artifact_id=artifact_id, allow_new=allow_new)
        metric = {
            "step": step,
            "artifact_id": rows[0]["artifact_id"],
            "accuracy": sum(row["correct"] for row in rows) / len(rows),
            "samples": len(rows),
            "questions": len(questions),
            "elapsed_s": time.monotonic() - started,
            "elapsed_scope": "completing_attempt",
            "truncated": sum(row["finish_reason"] == "length" for row in rows),
        }
        metric_path = self.output / f"eval-{step:04d}.metrics.json"
        if metric_path.exists():
            saved = json.loads(metric_path.read_text())
            if any(
                saved[key] != metric[key]
                for key in ("step", "artifact_id", "accuracy", "samples", "questions", "truncated")
            ):
                raise ValueError(f"Saved metric does not match predictions at step {step}")
        else:
            write_json(metric_path, metric)
        metrics = [json.loads(path.read_text()) for path in sorted(self.output.glob("eval-*.metrics.json"))]
        temporary = self.output / "metrics.jsonl.tmp"
        with temporary.open("w") as handle:
            handle.writelines(json.dumps(value) + "\n" for value in metrics)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.output / "metrics.jsonl")
        print(json.dumps(metric), flush=True)

    def reuse_baseline(self, questions: list[Question]) -> None:
        """Take step 0 from an earlier campaign's evaluation of the same initial weights, seeds and budget.

        The reused rows keep their own artifact ID, so the baseline artifact stays
        distinct from every trained checkpoint.
        """
        target = self.output / "eval-0000.jsonl"
        metric_path = self.output / "eval-0000.metrics.json"
        if metric_path.exists():
            if json.loads(metric_path.read_text()).get("reused_from") != str(self.args.baseline_eval):
                raise ValueError("eval-0000 was not reused from the configured --baseline-eval")
            return
        # Split on newlines only: a response may contain Unicode line separators that splitlines() would honor.
        with self.args.baseline_eval.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        expected = {(q.id, self.args.seed + repeat) for q in questions for repeat in range(self.args.eval_repeats)}
        if {(row["question_id"], row["seed"]) for row in rows} != expected or len(rows) != len(expected):
            raise ValueError("--baseline-eval does not cover exactly this campaign's evaluation questions and seeds")
        if len({row["artifact_id"] for row in rows}) != 1 or any(not row.get("receipt") for row in rows):
            raise ValueError("--baseline-eval must hold one snapshot's complete, receipted predictions")
        target.write_text("".join(json.dumps(row) + "\n" for row in rows))
        metric = {
            "step": 0,
            "artifact_id": rows[0]["artifact_id"],
            "accuracy": sum(row["correct"] for row in rows) / len(rows),
            "samples": len(rows),
            "questions": len(questions),
            "elapsed_s": 0.0,
            "elapsed_scope": "reused",
            "truncated": sum(row["finish_reason"] == "length" for row in rows),
            "reused_from": str(self.args.baseline_eval),
        }
        write_json(metric_path, metric)
        temporary = self.output / "metrics.jsonl.tmp"
        with temporary.open("w") as handle:
            handle.write(json.dumps(metric) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.output / "metrics.jsonl")
        print(json.dumps(metric), flush=True)

    def commits(self) -> Iterator[dict[str, Any]]:
        """Read the scenario's commits in order, including jobs that span pages."""
        after: int | None = 0
        while after is not None:
            result = self.client.get(
                f"/reef/scenarios/{quote(self.args.scenario, safe='')}/commits?after_commit_number={after}&limit=100"
            )
            yield from result["commits"]
            after = result.get("next_after_commit_number")

    def has_training(self) -> bool:
        """Whether a job was submitted for the scenario, or a round of a recipe run asked for one."""
        if any("training_job" in (commit.get("metrics") or {}) for commit in self.commits()):
            return True
        path = f"/reef/scenarios/{quote(self.args.scenario, safe='')}/recipe-runs"
        return any(
            played["training"] is not None
            for run in self.client.get(path)["runs"]
            for played in self.client.get(f"{path}/{run['run_id']}")["rounds"]
        )

    def verify_update(self, step: int, rows: list[dict[str, Any]], history: list[dict[str, Any]]) -> None:
        """Check that one job trained the artifact of ``step`` on this batch, from the artifact that sampled it, and
        save the job's commits. The driver reports each batch only after the one before it served."""
        commits = training_commits(
            list(self.commits()),
            before=history[step - 1]["artifact_id"],
            trained=history[step]["artifact_id"],
            reports=[report_id(self.args.scenario, row["receipt"]) for row in rows],
        )
        write_json(self.output / f"commit-{step:04d}.json", commits)

    def run(self) -> None:
        with (self.output / ".driver.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another driver is already using this output directory") from error
            self.run_locked()

    def run_locked(self) -> None:
        history = self.history()
        # run.sh makes the scenario when it starts the recipe, so a fresh scenario may have its first artifact.
        # A job that has no artifact yet, or whose artifact does not serve yet, is no part of the history, but it is a
        # training that this campaign did not make.
        if history and not self.args.resume and (len(self.artifacts()) > 1 or self.has_training()):
            raise RuntimeError("Use a fresh scenario, or --resume with its original output directory")
        if len(history) > self.args.steps + 1:
            raise RuntimeError("Scenario has more updates than the declared campaign")
        if self.args.resume and not history:
            saved = [path for path in self.output.glob("*-*.jsonl") if path.stat().st_size]
            if self.args.baseline_eval is not None:
                # The reused baseline belongs to an earlier scenario by design.
                saved = [path for path in saved if path.name != "eval-0000.jsonl"]
            if saved:
                raise RuntimeError("Saved samples exist but their Reef scenario is missing")
        if not history:
            # The inference routes serve only a scenario that exists: create it at its initial snapshot.
            self.client.post("/reef/scenarios", self.args.scenario, {"name": self.args.scenario})
        self.wait_until_serving()
        evaluation = load_questions(self.args.eval_data)
        training = load_questions(self.args.train_data) if self.args.steps else []
        if self.args.steps * self.args.prompts_per_step > len(training):
            raise ValueError("Not enough unique prompts for the requested schedule")
        if self.args.baseline_eval is not None:
            self.reuse_baseline(evaluation)
        else:
            self.evaluate(
                evaluation, 0, artifact_id=history[0]["artifact_id"] if history else None, allow_new=len(history) <= 1
            )
        for step in range(1, self.args.steps + 1):
            history = self.history()
            batch = training[(step - 1) * self.args.prompts_per_step : step * self.args.prompts_per_step]
            work = [
                (q, self.args.seed + step * self.args.samples_per_prompt + sample, False)
                for q in batch
                for sample in range(self.args.samples_per_prompt)
            ]
            if not history and step == 1 and self.args.baseline_eval is not None:
                # The reused baseline made no request, so this batch opens the scenario at its initial snapshot.
                rows = self.collect(work, f"train-{step:04d}.jsonl")
                history = self.history()
                if len(history) != 1 or history[0]["artifact_id"] != rows[0]["artifact_id"]:
                    raise RuntimeError("The first batch did not open the scenario at its initial snapshot")
            else:
                if len(history) < step:
                    raise RuntimeError("Scenario lost a previously completed training snapshot")
                rows = self.collect(
                    work,
                    f"train-{step:04d}.jsonl",
                    artifact_id=history[step - 1]["artifact_id"],
                    allow_new=len(history) == step,
                )
            if len(history) == step:
                for row in rows:
                    self.client.report(
                        self.args.scenario,
                        {
                            "agent_record_id": report_id(self.args.scenario, row["receipt"]),
                            "metadata": {"teacher_context": ""},
                        },
                        references=[row["receipt"]],
                    )
                self.wait_for_artifact(step - 1)
                history = self.history()
                if len(history) != step + 1:
                    raise RuntimeError("Scenario advanced beyond this campaign's batch")
            self.verify_update(step, rows, history)
            artifact_path = self.output / f"releases-{step:04d}.json"
            if artifact_path.exists():
                saved = list(reversed(json.loads(artifact_path.read_text())))
                if [row["artifact_id"] for row in saved] != [row["artifact_id"] for row in history[: len(saved)]]:
                    raise RuntimeError("Saved publication history no longer matches the service")
            else:
                write_json(artifact_path, list(reversed(history)))
            if step % self.args.eval_every == 0 or step == self.args.steps:
                self.evaluate(
                    evaluation, step, artifact_id=history[step]["artifact_id"], allow_new=len(history) == step + 1
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="The deployment file of Reef")
    parser.add_argument("--recipe-config", type=Path, required=True, help="The config of the recipe's run")
    parser.add_argument("--url", default="http://127.0.0.1:28982")
    parser.add_argument("--scenario", default="opd-math")
    parser.add_argument("--model", default="Qwen3.5-9B")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume this driver against the same live Reef scenario")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompts-per-step", type=int, default=512)
    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--train-tokens", type=int, default=16384)
    parser.add_argument("--eval-tokens", type=int, default=64000)
    parser.add_argument("--eval-repeats", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument(
        "--baseline-eval",
        type=Path,
        default=None,
        help="An earlier campaign's eval-0000.jsonl of the same initial weights, seeds and budget; skips the step-0 evaluation",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=14400)
    args = parser.parse_args()
    if (
        args.steps < 0
        or min(
            args.prompts_per_step,
            args.samples_per_prompt,
            args.train_tokens,
            args.eval_tokens,
            args.eval_repeats,
            args.eval_every,
            args.concurrency,
            args.timeout,
        )
        <= 0
    ):
        parser.error("Steps must be nonnegative and batch sizes, budgets and intervals must be positive")
    Campaign(args).run()


if __name__ == "__main__":
    main()
