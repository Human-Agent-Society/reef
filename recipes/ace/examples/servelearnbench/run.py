"""Run ServeLearnBench's agent and scorer against a served ACE harness.

The benchmark owns the task stream. Reef owns records, samples, training jobs,
method state and publication. This host driver only connects their public APIs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from urllib.parse import quote

from reef_client import ReefClient, ReefClientError
from servelearnbench import llm
from servelearnbench.engine.types import Task
from servelearnbench.methods import EpisodeResult, Method
from servelearnbench.runner import Runner

from reef.deploy.scenario_cli import read_recipe_file
from reef.harness.capture import CaptureProxy

BENCHMARK_REVISION = "57aa919b5ae71d60c38a7ed559262447406f1e8b"


class ReefACE(Method):
    """The benchmark's learning hook for one fresh, exclusively owned Reef scenario.

    ``client`` and both capture proxies share one service URL; the proxies name
    distinct, nonempty scenarios. ``model`` is the benchmark's acting LLM.
    ``learns`` is boolean; ``name`` is reef_ace when true and blind otherwise.
    ``block_size`` is a positive integer and ``timeout_seconds`` is finite and
    positive. ``scenario_path`` URL-encodes the serving scenario and ``headers``
    selects it for Reef requests. Construction checks these settings.

    ``sample_sequence`` starts at zero and advances to the last consumed sample.
    ``receipts`` is an initially empty mapping from unique serving task IDs to
    final receipt IDs; update removes each entry after its job settles.
    ``artifact_id`` and ``rules`` start empty; setup and refresh_rules replace
    them with the active snapshot ID and its rules.md text (empty if absent).

    Runner owns the instance and calls setup once, then context, row_extra and
    update serially with workers=1. Context routes a task and returns its frozen
    rules; row_extra records its snapshot and, for learning, its final receipt.
    Update reports serving rewards and consumes their exact samples before
    refreshing rules. Blind has no updates. Config returns only public run
    settings. No hidden benchmark data or method state is retained here.
    """

    def __init__(
        self,
        client: ReefClient,
        proxy: CaptureProxy,
        evaluation_proxy: CaptureProxy,
        model: llm.LLM,
        *,
        learn: bool,
        block_size: int = 1,
        timeout_seconds: float = 900.0,
    ) -> None:
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int | float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        if not isinstance(learn, bool):
            raise ValueError("learn must be boolean")
        if not proxy.scenario or not evaluation_proxy.scenario or proxy.scenario == evaluation_proxy.scenario:
            raise ValueError("serving and test inference require distinct nonempty scenarios")
        if any(capture.upstream.rstrip("/") != client.service_url for capture in (proxy, evaluation_proxy)):
            raise ValueError("both capture proxies must use the client's service URL")
        self.client = client
        self.proxy = proxy
        self.evaluation_proxy = evaluation_proxy
        self.model = model
        self.learns = learn
        self.name = "reef_ace" if learn else "blind"
        self.block_size = block_size
        self.timeout_seconds = timeout_seconds
        self.scenario_path = quote(proxy.scenario, safe="")
        self.headers = {"x-reef-scenario": proxy.scenario}
        self.sample_sequence = 0
        self.receipts: dict[str, str] = {}
        self.artifact_id = ""
        self.rules = ""

    def setup(self, bundle: dict[str, object]) -> None:
        """Read the seed through Reef; the benchmark bundle is not learning input."""
        self.refresh_rules()
        if self.rules.strip():
            raise ValueError("start this comparison from an empty seed harness")
        samples = self.client.get(f"/reef/scenarios/{self.scenario_path}/samples?limit=1")
        if samples["samples"]:
            raise ValueError("use a fresh scenario; resuming a benchmark requires a separate validated protocol")
        for scenario in (self.proxy.scenario, self.evaluation_proxy.scenario):
            deadline = time.monotonic() + self.timeout_seconds
            while True:
                status = self.client.get(f"/reef/scenarios/{quote(scenario, safe='')}/inference/status")
                if status["state"] == "ready":
                    break
                if status["state"] == "failed":
                    raise RuntimeError("Reef inference failed to start; check the service log")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Reef inference did not become ready")
                time.sleep(0.1)

    def refresh_rules(self) -> None:
        """Read the active published source tree; refuse parts this actor cannot read."""
        manifest = self.client.get("/reef/harness?form=source", extra_headers=self.headers)
        files = manifest["files"]
        if set(files) - {"rules.md"}:
            raise ValueError("this example reads ACE rules only; skills need their own retrieval integration")
        self.artifact_id = manifest["artifact_id"]
        self.rules = files.get("rules.md", "")

    def context(self, task: Task, phase: str, window: int) -> str:
        """Route the episode, then return the same frozen rules in both phases."""
        proxy = self.proxy if phase == "serving" and self.learns else self.evaluation_proxy
        proxy.store.clear()
        proxy.tags["task"] = task.task_id
        proxy.tags["harness_artifact_id"] = self.artifact_id
        # The upstream runner has one worker: its client never changes during a call.
        # Keep the benchmark's own streaming, tool loop, retries and usage accounting.
        self.model.client.base_url = f"http://127.0.0.1:{proxy.port}/v1"
        return self.rules

    def row_extra(self, task: Task, phase: str, window: int) -> dict[str, str]:
        """Keep the final receipt after the SDK proxy has drained the entire stream."""
        row = {"harness_artifact_id": self.artifact_id}
        if phase != "serving" or not self.learns:
            return row
        expected = llm.agent_usage()["calls"]
        if expected < 1:
            raise RuntimeError("the model endpoint must return streaming usage; no score was reported")
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            turns = self.proxy.store.snapshot()
            if len(turns) >= expected:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"capture did not finish for {task.task_id}; no score was reported")
            time.sleep(0.05)
        if len(turns) != expected or any(turn["status"] != 200 or not turn["receipt"] for turn in turns):
            raise RuntimeError("incomplete or retried episode capture; start a fresh run before learning")
        # ReportSamples expands the last receipt into its complete trajectory.
        receipt = turns[-1]["receipt"]
        self.receipts[task.task_id] = receipt
        return {**row, "final_receipt": receipt}

    def update(self, results: list[EpisodeResult]) -> None:
        """Report each serving result and request one Reef step for its exact sample."""
        if not self.learns:
            raise ValueError("the frozen baseline must never receive an update")
        source_artifact = self.artifact_id
        for result in results:
            receipt = self.receipts[result.task_id]
            report_id = f"slb-report-{receipt}"
            self.client.report(
                self.proxy.scenario,
                {
                    "agent_record_id": report_id,
                    "score": result.reward,
                    "feedback": f"Score: {result.reward * 100:g}/100.",
                    "metadata": {"task": result.instruction},
                },
                references=[receipt],
            )
            deadline = time.monotonic() + self.timeout_seconds
            while True:
                page = self.client.get(
                    f"/reef/scenarios/{self.scenario_path}/samples?after={self.sample_sequence}&limit=2"
                )
                samples = page["samples"]
                if samples:
                    if len(samples) != 1 or samples[0]["kind"] != "trajectory":
                        raise RuntimeError("expected exactly one episode sample in this exclusively owned scenario")
                    sample = samples[0]
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Reef did not produce a sample for {report_id}")
                time.sleep(0.1)
            request_id = f"slb-train-{receipt}"
            # Keep the record set and add an episode set so the next update cannot replay earlier episodes.
            data = f"/reef/namespaces/{self.scenario_path}/data"
            item = self.client.get(f"{data}/{quote(sample['sample_id'], safe='')}")
            sets = item["metadata"]["trajectory_sets"]
            if request_id not in sets:
                self.client.post(
                    f"{data}/metadata",
                    self.proxy.scenario,
                    {"ids": [item["id"]], "patch": {"trajectory_sets": [*sets, request_id]}},
                )
            self.client.post(
                "/reef/train",
                self.proxy.scenario,
                {
                    "agent_record_id": request_id,
                    "text": "Learn from the attached serving episode.",
                    "session": result.task_id,
                    "artifact_id": source_artifact,
                    "sets": [{"name": request_id, "scenario": self.proxy.scenario}],
                },
            )
            while True:
                progress = self.client.get(
                    f"/reef/harness/requests/{quote(request_id, safe='')}/progress", extra_headers=self.headers
                )
                if progress["settled"]:
                    if progress["state"] not in {"selected", "skipped"}:
                        raise RuntimeError(f"Reef training request {request_id} ended as {progress['state']}")
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Reef did not settle training request {request_id}")
                time.sleep(0.1)
            self.sample_sequence = sample["sequence"]
            self.receipts.pop(result.task_id)
            self.refresh_rules()

    def config(self) -> dict[str, str | int | bool]:
        """Record the learning schedule and destination beside upstream model settings."""
        return {
            "method": self.name,
            "benchmark_revision": BENCHMARK_REVISION,
            "reef_scenario": self.proxy.scenario,
            "test_scenario": self.evaluation_proxy.scenario,
            "block_size": self.block_size,
            "learns": self.learns,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=["banking_l1", "banking_l2", "banking_l3", "retail_l1", "retail_l2", "retail_l3"],
        default="banking_l1",
    )
    parser.add_argument("--method", choices=["blind", "ace"], required=True)
    parser.add_argument("--reef-url", default="http://127.0.0.1:8900")
    parser.add_argument("--reef-scenario", required=True, help="A new scenario owned only by this run.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort", default="high", help="Use 'default' to omit the provider parameter.")
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--windows", type=int, nargs="+", help="Optional diagnostic subset; omit for a full scenario.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists; choose a new run")
    if args.block_size < 1:
        parser.error("--block-size must be positive")
    if args.windows is not None and (min(args.windows) < 0 or args.windows != sorted(set(args.windows))):
        parser.error("--windows must contain distinct non-negative indices in chronological order")
    token = os.environ.get("REEF_TOKEN") or None
    client = ReefClient(args.reef_url, token=token, timeout_s=60)
    scenarios = (args.reef_scenario, f"{args.reef_scenario}-test")
    for scenario in scenarios:
        try:
            client.get(f"/reef/scenarios/{quote(scenario, safe='')}/settings")
        except ReefClientError as exc:
            if exc.status != 404:
                raise
        else:
            parser.error(f"scenario {scenario!r} already exists; choose a new --reef-scenario")
    # Use the CLI model for the actor and both mounted scenarios, overriding a stale shell value.
    os.environ["REEF_MODEL"] = args.model
    recipe_file = read_recipe_file(Path(__file__).with_name("recipe.yaml"))
    for scenario in scenarios:
        client.post(
            "/reef/scenarios", scenario, {"name": scenario, "model": recipe_file.model, "recipe": recipe_file.recipe}
        )
    proxy, evaluation_proxy = (CaptureProxy(args.reef_url, scenario, token) for scenario in scenarios)
    try:
        proxy.start()
        evaluation_proxy.start()
        config = llm.ModelConfig(
            model=args.model,
            base_url=f"http://127.0.0.1:{proxy.port}/v1",
            api_key=token or "reef-local",
            reasoning_effort=None if args.reasoning_effort == "default" else args.reasoning_effort,
        )
        model = llm.LLM(config)
        try:
            method = ReefACE(
                client, proxy, evaluation_proxy, model, learn=args.method == "ace", block_size=args.block_size
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            runner = Runner(args.scenario, method, config, str(args.out), workers=1, model=model, windows=args.windows)
            runner.config.update(windows=runner.windows, workers=1)
            result = runner.run()
            print(json.dumps({"results": result, "harness_artifact_id": method.artifact_id}))
        finally:
            model.client.close()
    finally:
        evaluation_proxy.stop()
        proxy.stop()


if __name__ == "__main__":
    main()
