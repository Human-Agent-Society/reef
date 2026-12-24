"""The generator and its client: proposals, written tasks, checks and rollouts over HTTP."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import os
import stat
import sys
import threading
import time
import types
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from aiohttp.test_utils import TestServer
from reef_client.client import ReefClientError
from tests.support.task_service_stubs import generator_state

from recipes.beta.spade import SpadeTaskGenerator
from reef.config.parsing import service_config_from_mapping
from reef.core.http.generator import (
    WireError,
    designer_request_document,
    rollout_document,
    rollout_from_document,
    source_records_from_document,
)
from reef.core.tasks.harbor import HarborTask, read_harbor_task
from reef.core.work.inference import ACTIVE
from reef.deploy.generator import GeneratorSettings
from reef.deploy.generator_process import generator_server
from reef.deploy.orchestrator import resolve_deployment_config
from reef.execution.sandbox.task_environment import (
    HARBOR_E2B_ENVIRONMENT,
    HARBOR_E2B_NAMES,
    DockerProbe,
    EnvironmentVariableProbe,
    ModuleProbe,
    ReadinessProbe,
)
from reef.harness.harbor.rollouts import ReefEvalLab, TaskRolloutRunner, rewards_of
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples.generator import (
    DesignerRequest,
    OracleResult,
    RolloutTurn,
    TaskGenerationRequest,
    TaskRollout,
)
from reef.samples.generated_tasks.results import TaskRolloutResult
from reef.samples.generator.client import (
    DuplicateTaskError,
    GeneratorError,
    HttpGenerator,
    TaskNameConflictError,
    WrittenTask,
)
from reef.samples.generator.designer import Designer, DesignerAnswer, DesignerError
from reef.samples.generator.harbor import OracleUnavailableError
from reef.samples.generator.server import (
    GeneratorRollouts,
    GeneratorServer,
    HarborChecks,
    HarborProbe,
    ReefGeneratorRollouts,
    TaskChecks,
    readiness_probes,
)
from reef.samples.generator.wire import task_document, task_from_document

pytestmark = pytest.mark.unit

DOCUMENT = {
    "instruction": (
        "A service on this machine writes the port it listens on under /var/run. Find that file and write the "
        "port number, and nothing else, to /workspace/port.txt."
    ),
    "environment": {
        "Dockerfile": "FROM python:3.12-slim\nRUN apt-get update && apt-get install -y tmux && echo 8471 > /var/run/app.port\nWORKDIR /workspace\n"
    },
    "tests": {
        "test.sh": '#!/bin/sh\nmkdir -p /logs/verifier\ntest "$(cat /workspace/port.txt)" = 8471 && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n'
    },
    "solution": {"solve.sh": "#!/bin/sh\ncat /var/run/app.port > /workspace/port.txt\n"},
    "hint": "Look under /var/run for what the service left behind.",
}


def reply_for(port: int) -> str:
    document = json.loads(json.dumps(DOCUMENT).replace("8471", str(port)))
    return "```json\n" + json.dumps(document) + "\n```\n"


class StandInDesigner(Designer):
    def __init__(self, scripted: Sequence[str] = (), *, report_failure: Exception | None = None) -> None:
        self.scripted = list(scripted)
        self.report_failure = report_failure
        self.calls: list[dict[str, object]] = []
        self.reports: list[dict[str, object]] = []

    def answer(self, messages, *, scenario, model, tags) -> DesignerAnswer:
        self.calls.append({"messages": list(messages), "scenario": scenario, "model": model, "tags": dict(tags)})
        text = self.scripted.pop(0) if self.scripted else reply_for(8471 + len(self.calls))
        return DesignerAnswer(text=text, record_id=f"designer-{len(self.calls)}")

    def report(self, record_id, *, scenario, score, metadata) -> str:
        if self.report_failure is not None:
            raise self.report_failure
        self.reports.append({"record_id": record_id, "scenario": scenario, "score": score, "metadata": dict(metadata)})
        return f"report-{len(self.reports)}"


class StandInChecks(TaskChecks):
    def __init__(self, *, is_solvable: bool = True, raises: bool = False, gate: threading.Event | None = None) -> None:
        self.is_solvable = is_solvable
        self.raises = raises
        self.gate = gate
        self.calls: list[Path] = []

    def oracle(self, task_path: Path) -> OracleResult:
        self.calls.append(task_path)
        if self.gate is not None:
            self.gate.wait()
        if self.raises:
            raise OracleUnavailableError("harbor run -a oracle exited 2: docker is not running")
        if not self.is_solvable:
            return OracleResult(is_solvable=False, reason="the oracle scored 0", oracle_reward=0.0)
        return OracleResult(is_solvable=True, reason="", oracle_reward=1.0, nop_reward=0.0)


class StandInRollouts(GeneratorRollouts):
    def __init__(self, reward: float = 0.5) -> None:
        self.reward = reward
        self.calls: list[dict[str, object]] = []

    async def run_rollouts(self, task_path, *, scenario, model, arm, count, extra_instruction_paths, tags):
        self.calls.append(
            {
                "task": task_path.name,
                "scenario": scenario,
                "model": model,
                "arm": arm,
                "count": count,
                "extra": [Path(path) for path in extra_instruction_paths],
                "tags": dict(tags),
            }
        )
        return tuple(
            TaskRollout(
                task_path,
                task_path.name,
                f"e{n}",
                self.reward,
                {"reward": self.reward},
                "",
                ("rec",),
                0,
                ("rep",),
                None,
            )
            for n in range(count)
        )


class GatedRollouts(StandInRollouts):
    """Rollouts that wait for ``gate``, so a test sees what runs beside the rollouts in flight."""

    def __init__(self, gate: threading.Event) -> None:
        super().__init__()
        self.gate = gate
        self.waiting = 0

    async def run_rollouts(self, task_path, **arguments):
        self.waiting += 1
        await asyncio.to_thread(self.gate.wait)
        return await super().run_rollouts(task_path, **arguments)


class StandInProbe(ReadinessProbe):
    def __init__(self, name: str, reason: str = "") -> None:
        self.name = name
        self.reason = reason
        self.calls = 0

    def missing(self) -> str:
        self.calls += 1
        return self.reason


def service(
    tmp_path: Path, **parts: object
) -> tuple[GeneratorServer, StandInDesigner, StandInChecks, StandInRollouts]:
    designer = parts.get("designer") or StandInDesigner()
    checks = parts.get("checks") or StandInChecks()
    rollouts = parts.get("rollouts") or StandInRollouts()
    built = GeneratorServer(
        tasks_root=tmp_path / "tasks",
        designer=designer,  # type: ignore[arg-type]
        checks=checks,  # type: ignore[arg-type]
        rollouts=rollouts,  # type: ignore[arg-type]
        designer_model=parts.get("designer_model"),  # type: ignore[arg-type]
        probes=parts.get("probes"),  # type: ignore[arg-type]
        jobs=parts.get("jobs"),  # type: ignore[arg-type]
    )
    return built, designer, checks, rollouts  # type: ignore[return-value]


def run_with(built: GeneratorServer, body: Callable[[HttpGenerator], Awaitable[object]]) -> object:
    async def run() -> object:
        async with TestServer(built.app()) as server:
            return await body(HttpGenerator(str(server.make_url("")), poll_s=0.01))

    return asyncio.run(run())


def request() -> DesignerRequest:
    return DesignerRequest(
        TaskGenerationRequest((), "shell tasks with hidden state"), skill="inspection", experience_text="LAST TIME: ok"
    )


async def propose_and_write(generator: HttpGenerator) -> tuple[HarborTask, WrittenTask]:
    """Propose the task of generation 1, index 0, and write it under the service's task root."""
    proposed = await generator.propose(request(), scenario="spade", generation=1, index=0, tags={})
    assert proposed.task is not None
    return proposed.task, await generator.write_task(proposed.task)


def test_a_proposal_comes_back_as_a_task_with_the_designers_record_id(tmp_path: Path) -> None:
    built, designer, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> object:
        return await generator.propose(
            request(), scenario="spade", generation=3, index=1, tags={"role": "designer"}, model="m"
        )

    proposed = run_with(built, body)
    assert proposed.task is not None and proposed.refusal == "" and proposed.record_id == "designer-1"
    assert proposed.task.name == "harbor-00003-001-inspection"
    assert (
        proposed.task.source_agent_record_ids == ("designer-1",) and proposed.task.metadata["difficulty"] == "medium"
    )
    assert proposed.task.files["solution/hint.txt"] == DOCUMENT["hint"] + "\n"
    call = designer.calls[0]
    assert call["scenario"] == "spade" and call["model"] == "m" and call["tags"] == {"role": "designer"}
    assert "LAST TIME: ok" in call["messages"][1]["content"] and "inspection" in call["messages"][1]["content"]


def test_a_reply_that_is_no_task_is_a_refusal_with_the_record_id(tmp_path: Path) -> None:
    built, _, _, _ = service(tmp_path, designer=StandInDesigner(scripted=["no json here"]))

    async def body(generator: HttpGenerator) -> object:
        return await generator.propose(request(), scenario="spade", generation=0, index=0, tags={})

    proposed = run_with(built, body)
    assert proposed.task is None and proposed.record_id == "designer-1"
    assert proposed.refusal.startswith("reply refused: the reply holds no ```json block")


def test_a_proposal_without_a_model_asks_for_the_active_model_and_a_blank_model_is_refused(tmp_path: Path) -> None:
    built, designer, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> object:
        return await generator.propose(request(), scenario="spade", generation=0, index=0, tags={})

    async def blank(generator: HttpGenerator) -> object:
        return await generator.propose(request(), scenario="spade", generation=0, index=1, tags={}, model="")

    run_with(built, body)
    assert designer.calls[0]["model"] == ACTIVE
    with pytest.raises(GeneratorError, match=r"refused \(400\).*model must name a model that the scenario serves"):
        run_with(built, blank)


def test_the_spade_example_asks_for_the_model_of_its_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SPADE example names its model in the recipe file, so its deployment names none and sets no served_model."""
    monkeypatch.setenv("REEF_TOKEN", "t")
    monkeypatch.setenv("TINKER_API_KEY", "tinker-test")
    monkeypatch.setenv("REEF_SPADE_STATE_DIR", str(tmp_path))
    example = Path(__file__).parents[2] / "recipes/beta/spade/examples/tinker"
    resolved, _ = resolve_deployment_config(
        yaml.safe_load((example / "serve.yaml").read_text()), None, example / "serve.yaml"
    )
    settings = service_config_from_mapping(resolved)
    assert settings.generator_settings is not None and settings.model_path is None
    built = generator_server(settings, GeneratorSettings.from_config(settings.generator_settings, setting="generator"))
    designer, rollouts = StandInDesigner(), StandInRollouts()
    built.designer, built.rollouts = designer, rollouts
    recipe = yaml.safe_load((example / "recipe.yaml").read_text())
    config = recipe["recipe"]["samples"]["generator"]["config"]
    assert "served_model" not in config

    async def body(generator: HttpGenerator) -> object:
        task_generator = SpadeTaskGenerator.from_config(
            {**config, "generator_url": generator.url, "count": 1},
            scenario="spade",
            environ={},
            state=generator_state(tmp_path / "state", "spade"),
        )
        (task,) = await task_generator.generate(TaskGenerationRequest((), recipe["recipe"]["samples"]["description"]))
        return await task_generator.hint_rewards(task, generation=0)

    assert run_with(built, body) == (0.5, 0.5)
    assert designer.calls[0]["model"] == ACTIVE and rollouts.calls[0]["model"] == ACTIVE


def test_a_generator_with_a_designer_model_asks_the_designer_for_it_whatever_the_body_says(tmp_path: Path) -> None:
    built, designer, _, rollouts = service(tmp_path, designer_model="strong")

    async def body(generator: HttpGenerator) -> object:
        proposed = await generator.propose(request(), scenario="spade", generation=1, index=0, tags={}, model="m")
        await generator.propose(request(), scenario="spade", generation=1, index=1, tags={})
        assert proposed.task is not None
        written = await generator.write_task(proposed.task)
        await generator.run_rollouts(
            written.path,
            scenario="spade",
            arm="bare",
            count=1,
            extra_instruction_files=(),
            tags={},
        )
        return None

    run_with(built, body)
    assert [call["model"] for call in designer.calls] == ["strong", "strong"]
    assert (
        rollouts.calls[0]["model"] == ACTIVE
    ), "the designer model is the Designer's alone; rollouts keep the scenario's model"
    built, designer, _, _ = service(tmp_path / "without")

    async def body_without(generator: HttpGenerator) -> object:
        return await generator.propose(request(), scenario="spade", generation=1, index=0, tags={}, model="m")

    run_with(built, body_without)
    assert designer.calls[0]["model"] == "m"


def test_a_task_is_written_once_and_a_duplicate_or_a_name_conflict_is_refused(tmp_path: Path) -> None:
    built, _, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> object:
        task, written = await propose_and_write(generator)
        assert written.path == tmp_path / "tasks" / task.name and written.digest == task.digest
        assert read_harbor_task(written.path) == task
        again = await generator.write_task(task)
        assert again.path == written.path and written.created and not again.created, "staging again returns it"
        with pytest.raises(DuplicateTaskError, match="duplicate"):
            await generator.write_task(replace(task, name="other-name"))
        # A taken name is a name conflict, told apart from a duplicate.
        with pytest.raises(TaskNameConflictError, match="a different task holds the name harbor-00001-000-inspection"):
            await generator.write_task(
                HarborTask(
                    name=task.name,
                    files={**task.files, "instruction.md": f"{task.files['instruction.md']}Hurry.\n"},
                )
            )
        await generator.delete_task(task.name)
        assert not written.path.exists()
        with pytest.raises(GeneratorError, match=r"refused \(404\)"):
            await generator.delete_task(task.name)
        with pytest.raises(GeneratorError, match=r"refused \(400\).*not a task name"):
            await generator.delete_task("bad name")
        return None

    run_with(built, body)
    assert issubclass(TaskNameConflictError, GeneratorError) and not issubclass(
        TaskNameConflictError, DuplicateTaskError
    )


def test_a_check_runs_the_oracle_on_a_task_under_the_root_only(tmp_path: Path) -> None:
    built, _, checks, _ = service(tmp_path, checks=StandInChecks(is_solvable=False))

    async def body(generator: HttpGenerator) -> object:
        task, written = await propose_and_write(generator)
        result = await generator.check(written.path)
        assert not result.is_solvable and result.reason == "the oracle scored 0" and result.oracle_reward == 0.0
        assert result == await generator.check(Path(task.name)), "a name under the root is the same task"
        with pytest.raises(GeneratorError, match="not a task directory under"):
            await generator.check(tmp_path)
        return None

    run_with(built, body)
    assert checks.calls == [tmp_path / "tasks" / "harbor-00001-000-inspection"] * 2


def test_a_check_that_could_not_run_is_a_failed_job_the_client_raises(tmp_path: Path) -> None:
    built, _, checks, _ = service(tmp_path, checks=StandInChecks(raises=True))
    error = "OracleUnavailableError: harbor run -a oracle exited 2: docker is not running"

    async def body(generator: HttpGenerator) -> object:
        _, written = await propose_and_write(generator)
        submitted = await generator.call("POST", "/checks", body={"path": str(written.path)})
        with pytest.raises(GeneratorError, match=f"job {submitted['job']} failed: {error}"):
            await generator.job_result(submitted)
        job = await generator.call("GET", f"/jobs/{submitted['job']}")
        assert job["state"] == "failed" and job["error"] == error and job["result"] is None
        with pytest.raises(GeneratorError, match=f"failed: {error}"):
            await generator.check(written.path)
        return None

    run_with(built, body)
    assert len(checks.calls) == 2, "the runner went on to the next job after the failed one"


def test_a_job_that_never_finishes_is_given_up_after_the_job_timeout(tmp_path: Path) -> None:
    gate = threading.Event()
    built, _, checks, _ = service(tmp_path, checks=StandInChecks(gate=gate))

    async def body(generator: HttpGenerator) -> object:
        _, written = await propose_and_write(generator)
        impatient = HttpGenerator(generator.url, poll_s=0.01, job_timeout_s=0.05)
        try:
            with pytest.raises(GeneratorError, match=r"check job \w+ is still running after [\d.]+ s"):
                await impatient.check(written.path)
        finally:
            gate.set()
        return None

    run_with(built, body)
    assert len(checks.calls) == 1


def test_a_check_and_a_second_rollout_job_run_while_a_rollout_job_waits(tmp_path: Path) -> None:
    gate = threading.Event()
    rollouts = GatedRollouts(gate)
    built, _, _, _ = service(tmp_path, rollouts=rollouts)

    async def body(generator: HttpGenerator) -> object:
        _, written = await propose_and_write(generator)
        arguments = {"scenario": "spade", "arm": "plain", "count": 1}
        running = [
            asyncio.ensure_future(
                generator.run_rollouts(written.path, extra_instruction_files=(), tags={}, **arguments)
            )
            for _ in range(2)
        ]
        try:
            assert (await generator.check(written.path)).is_solvable, "the check does not wait behind the rollouts"
            deadline = time.monotonic() + 10.0
            while rollouts.waiting < 2 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert rollouts.waiting == 2, "the second rollout job does not wait behind the first"
        finally:
            gate.set()
        return await asyncio.gather(*running)

    first, second = run_with(built, body)  # type: ignore[misc]
    assert len(first) == len(second) == 1


def task_directory(path: Path) -> Path:
    """A Harbor task directory at ``path``: one ``task.toml``, enough for the rollout runner to accept it."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "task.toml").write_text('version = "1.0"\n')
    return path


def test_the_task_rollouts_keep_at_most_concurrency_rollouts_of_all_requests_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_flight = 0
    most_in_flight = 0

    async def rollout(self: TaskRolloutRunner, task_path: Path) -> TaskRollout:
        nonlocal in_flight, most_in_flight
        in_flight += 1
        most_in_flight = max(most_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return TaskRollout(task_path, task_path.name, "e", 1.0, {"reward": 1.0}, "", (), 0, (), None)

    async def build(self: ReefEvalLab, task_path: Path, *, overrides: Mapping[str, object]) -> str:
        return ""

    monkeypatch.setattr(TaskRolloutRunner, "run_async", rollout)
    monkeypatch.setattr(ReefEvalLab, "build_environment", build)
    task_rollouts = ReefGeneratorRollouts(reef_url="http://127.0.0.1:9", work_dir=tmp_path, concurrency=2)
    task_path = task_directory(tmp_path / "t")

    async def two_runs() -> list[tuple[TaskRollout, ...]]:
        arguments = {"scenario": "s", "model": "m", "arm": "plain", "count": 3}
        return await asyncio.gather(
            *(
                task_rollouts.run_rollouts(task_path, extra_instruction_paths=(), tags={}, **arguments)
                for _ in range(2)
            )
        )

    assert [len(ran) for ran in asyncio.run(two_runs())] == [3, 3]
    assert most_in_flight == 2


def test_the_checks_and_the_rollouts_run_in_the_harbor_environment_they_are_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments_path = tmp_path / "arguments.json"
    harbor = tmp_path / "harbor"
    harbor.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(arguments_path)!r}, 'w').write(json.dumps(sys.argv[1:]))\nsys.exit(2)\n"
    )
    harbor.chmod(0o755)
    with pytest.raises(OracleUnavailableError, match="harbor run -a oracle exited 2"):
        HarborChecks(harbor=str(harbor), environment="e2b").oracle(task_directory(tmp_path / "tasks" / "t"))
    harbor_arguments = json.loads(arguments_path.read_text())
    # On e2b, ``-e`` names Reef's E2B class, which deletes the sandbox at its timeout.
    assert harbor_arguments[harbor_arguments.index("-e") + 1] == HARBOR_E2B_ENVIRONMENT
    assert HarborChecks().environment == "docker"
    environments: list[str] = []
    build_environments: list[object] = []

    async def rollout(self: TaskRolloutRunner, task_path: Path) -> TaskRollout:
        environments.append(self.environment)
        return TaskRollout(task_path, task_path.name, "e", 1.0, {"reward": 1.0}, "", (), 0, (), None)

    async def build(self: ReefEvalLab, task_path: Path, *, overrides: Mapping[str, object]) -> str:
        build_environments.append(overrides["environment"])
        return ""

    monkeypatch.setattr(TaskRolloutRunner, "run_async", rollout)
    monkeypatch.setattr(ReefEvalLab, "build_environment", build)
    rollout_arguments = {
        "scenario": "s",
        "model": "m",
        "arm": "plain",
        "count": 2,
        "extra_instruction_paths": (),
        "tags": {},
    }
    task_path = task_directory(tmp_path / "t")
    agent = {"name": "pi", "override_timeout_sec": 7200}
    for generator_rollouts in (
        ReefGeneratorRollouts(reef_url="http://127.0.0.1:9", work_dir=tmp_path),
        ReefGeneratorRollouts(reef_url="http://127.0.0.1:9", work_dir=tmp_path, environment="e2b"),
        ReefGeneratorRollouts(reef_url="http://127.0.0.1:9", work_dir=tmp_path, environment="e2b", agent=agent),
    ):
        asyncio.run(generator_rollouts.run_rollouts(task_path, **rollout_arguments))  # type: ignore[arg-type]
    assert environments == ["docker", "docker", "e2b", "e2b", "e2b", "e2b"]
    # Docker builds one image at a time, so it gets no build first. The task names no time limit. So only the agent
    # with a time limit of its own gives the sandbox a lifetime: Harbor's build and verifier defaults, the agent's
    # limit and an hour.
    e2b_config = {"type": "e2b", "import_path": HARBOR_E2B_ENVIRONMENT}
    assert build_environments == [
        e2b_config,
        {**e2b_config, "kwargs": {"sandbox_timeout_secs": 600 + 7200 + 600 + 3600}},
    ]
    assert HarborChecks(environment="e2b").environment == "e2b"
    # An environment the generator cannot probe is refused.
    for environment in ("", "podman"):
        with pytest.raises(
            ValueError, match=f"the Harbor environment must be docker or e2b or modal, not '{environment}'"
        ):
            HarborChecks(environment=environment)
    for fields, message in (
        ({"environment": ""}, "the Harbor environment must be docker or e2b"),
        ({"environment": "podman"}, "the Harbor environment must be docker or e2b or modal, not 'podman'"),
        ({"concurrency": 0}, "concurrency must be a positive int"),
    ):
        with pytest.raises(ValueError, match=message):
            ReefGeneratorRollouts(reef_url="http://127.0.0.1:9", work_dir=tmp_path, **fields)  # type: ignore[arg-type]


def test_a_rollout_job_runs_the_arm_with_its_files_and_comes_back_as_rollouts(tmp_path: Path) -> None:
    built, _, _, rollouts = service(tmp_path)

    async def body(generator: HttpGenerator) -> object:
        _, written = await propose_and_write(generator)
        ran = await generator.run_rollouts(
            written.path,
            scenario="spade",
            arm="hint",
            count=2,
            extra_instruction_files=("solution/hint.txt",),
            tags={"generation": "1"},
        )
        assert [rollout.reward for rollout in ran] == [0.5, 0.5] and ran[0].report_agent_record_ids == ("rep",)
        with pytest.raises(GeneratorError, match="extra instruction files do not exist"):
            await generator.run_rollouts(
                written.path,
                scenario="spade",
                arm="hint",
                count=1,
                extra_instruction_files=("solution/missing.txt",),
                tags={},
            )
        # The rollout returns the text of each file, so a caller names only files of the task.
        for outside in ("../../outside.txt", "/etc/hosts"):
            with pytest.raises(GeneratorError, match="must be inside the task"):
                await generator.run_rollouts(
                    written.path, scenario="spade", arm="hint", count=1, extra_instruction_files=(outside,), tags={}
                )
        for tags, message in (
            ({"arm": "plain"}, "may not name 'arm'"),
            ({"task": "other"}, "rollout runner's own tag"),
            ({"batch": ""}, "non-empty printable ASCII value"),
        ):
            with pytest.raises(GeneratorError, match=rf"refused \(400\).*{message}"):
                await generator.run_rollouts(
                    written.path,
                    scenario="spade",
                    arm="plain",
                    count=1,
                    extra_instruction_files=(),
                    tags=tags,
                )
        return None

    run_with(built, body)
    assert len(rollouts.calls) == 1, "a rollout request with labels that cannot ride as tags never runs"
    call = rollouts.calls[0]
    assert call["task"] == "harbor-00001-000-inspection" and call["arm"] == "hint" and call["count"] == 2
    assert call["model"] == ACTIVE and call["scenario"] == "spade" and call["tags"] == {"generation": "1"}
    assert call["extra"] == [tmp_path / "tasks" / "harbor-00001-000-inspection" / "solution" / "hint.txt"]


def test_a_proposal_report_reaches_the_designer(tmp_path: Path) -> None:
    built, designer, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> object:
        return await generator.report_proposal("designer-9", scenario="spade", score=0.25, metadata={"regret": 0.25})

    assert run_with(built, body) == "report-1"
    assert designer.reports == [
        {"record_id": "designer-9", "scenario": "spade", "score": 0.25, "metadata": {"regret": 0.25}}
    ]


@pytest.mark.parametrize(
    "failure",
    [
        DesignerError("the designer report was refused (404): no record designer-9"),
        ReefClientError(404, "no record designer-9"),
    ],
    ids=["designer_error", "client_error"],
)
def test_a_refused_proposal_report_answers_with_the_reason(tmp_path: Path, failure: Exception) -> None:
    built, designer, _, _ = service(tmp_path, designer=StandInDesigner(report_failure=failure))

    async def body(generator: HttpGenerator) -> object:
        with pytest.raises(GeneratorError, match=r"refused \(502\).*no record designer-9"):
            await generator.report_proposal("designer-9", scenario="spade", score=0.0, metadata={})
        return None

    run_with(built, body)
    assert designer.reports == []


def test_bad_requests_and_unknown_jobs_are_refused_with_a_reason(tmp_path: Path) -> None:
    built, _, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> object:
        with pytest.raises(GeneratorError, match=r"refused \(400\).*target"):
            await generator.call("POST", "/proposals", body={"scenario": "s", "request": {}})
        with pytest.raises(GeneratorError, match=r"refused \(400\).*scenario"):
            await generator.call("POST", "/proposals", body={"request": {"target": "x"}})
        with pytest.raises(GeneratorError, match=r"refused \(404\).*no such job"):
            await generator.job_result({"job": "nope"})
        with pytest.raises(GeneratorError, match=r"refused \(400\).*not JSON"):
            await generator.call("POST", "/tasks", body=None)
        return None

    run_with(built, body)
    with pytest.raises(GeneratorError, match="did not reach the generator"):
        asyncio.run(HttpGenerator("http://127.0.0.1:9", timeout_s=1.0).delete_task("x"))


def test_healthz_is_503_naming_what_is_missing_and_200_once_every_probe_passes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    harbor = StandInProbe("harbor", "the harbor command line is not on PATH")
    docker = StandInProbe("docker", "docker version exited 1: the daemon is down")
    probes = [StandInProbe("reef_eval"), harbor, docker]
    built, _, _, _ = service(tmp_path, probes=probes)

    async def body(generator: HttpGenerator) -> object:
        return [await generator.request("GET", "/healthz") for _ in range(2)]

    with caplog.at_level(logging.WARNING, logger="reef.samples.generator.server"):
        first, second = run_with(built, body)
    assert (
        first
        == second
        == (
            503,
            {
                "ok": False,
                "missing": ["harbor", "docker"],
                "reasons": {"harbor": harbor.reason, "docker": docker.reason},
                "tasks_root": str(tmp_path / "tasks"),
            },
        )
    )
    assert [probe.calls for probe in probes] == [2, 2, 2], "every probe runs on every call, so a fix is seen"
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == [f"the generator is not ready: harbor: {harbor.reason}; docker: {docker.reason}"]
    harbor.reason = docker.reason = ""
    assert run_with(built, body) == [(200, {"ok": True, "tasks_root": str(tmp_path / "tasks")})] * 2
    assert not caplog.records[len(warnings) :], "a ready generator adds nothing to the log"


def test_the_stack_probes_look_for_reef_eval_harbor_and_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert [probe.name for probe in readiness_probes(harbor="/opt/harbor")] == ["reef_eval", "harbor", "docker"]
    assert ModuleProbe("json").missing() == ""
    reason = ModuleProbe("no_such_module_anywhere", hint="install it").missing()
    assert (
        reason.startswith(f"no_such_module_anywhere does not import under {sys.executable}") and "install it" in reason
    )
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert HarborProbe().missing() == "the harbor command line is not on PATH"
    assert HarborProbe(harbor=str(tmp_path / "harbor")).missing() == f"{tmp_path / 'harbor'} is not an executable"
    assert DockerProbe(docker="docker").missing() == "the docker command line is not on PATH"
    reason = DockerProbe(docker=sys.executable).missing()
    assert reason.startswith(f"{sys.executable} version exited 2:") and "version" in reason
    if os.name != "posix":
        return
    harbor = tmp_path / "harbor"
    harbor.write_text("#!/bin/sh\nexit 0\n")
    harbor.chmod(harbor.stat().st_mode | stat.S_IXUSR)
    assert HarborProbe(harbor=str(harbor)).missing() == ""
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\ntest "$1" = version || exit 3\nexit 0\n')
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    assert DockerProbe(docker=str(docker)).missing() == ""
    docker.write_text("#!/bin/sh\necho 'Cannot connect to the Docker daemon' >&2\nexit 1\n")
    assert (
        DockerProbe(docker=str(docker)).missing() == f"{docker} version exited 1: Cannot connect to the Docker daemon"
    )


KEY_REASON = "E2B_API_KEY is not set; export it before reef serve starts"


def test_an_e2b_generator_waits_for_the_e2b_key_and_package_and_not_for_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes = readiness_probes(harbor="/opt/harbor", environment="e2b")
    assert [probe.name for probe in probes] == ["reef_eval", "harbor", "E2B_API_KEY", "e2b", "dockerfile_parse"]
    assert not any(isinstance(probe, DockerProbe) for probe in probes)
    key, package, parser = probes[2], probes[3], probes[4]
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    assert key.missing() == KEY_REASON
    monkeypatch.setenv("E2B_API_KEY", "")
    assert key.missing() == KEY_REASON, "an empty key is no key"
    monkeypatch.setenv("E2B_API_KEY", "e2b-test-key")
    assert key.missing() == ""
    import_module = importlib.import_module

    def without_e2b(name: str, package: str | None = None) -> types.ModuleType:
        if name == "e2b":
            raise ImportError("No module named 'e2b'")
        return import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", without_e2b)
    reason = package.missing()
    assert reason.startswith(f"e2b does not import under {sys.executable}") and "install reef-infra[e2b]" in reason
    too_old = types.ModuleType("e2b")
    too_old.AsyncSandbox = object  # type: ignore[attr-defined]
    monkeypatch.setattr(importlib, "import_module", lambda name, package=None: too_old)
    reason = package.missing()
    assert reason.startswith(f"e2b under {sys.executable} lacks ALL_TRAFFIC, AsyncTemplate"), reason
    assert "SandboxNetworkOpts" in reason
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, package=None: None)
    reason = parser.missing()
    assert reason.startswith(f"dockerfile_parse does not import under {sys.executable}"), reason
    assert "install reef-infra[e2b]" in reason
    with pytest.raises(ValueError, match="the Harbor environment must be docker or e2b or modal, not 'podman'"):
        readiness_probes(environment="podman")
    with pytest.raises(ValueError, match="non-empty environment variable name"):
        EnvironmentVariableProbe("")


def test_healthz_under_e2b_names_the_missing_key_and_is_ok_once_it_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The test environment may lack reef-eval and the e2b extra; stand in specs and a stand in module make them import.
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: find_spec("json" if name in ("reef_eval", "dockerfile_parse") else name, package),
    )
    e2b = types.ModuleType("e2b")
    for name in HARBOR_E2B_NAMES:
        setattr(e2b, name, object)
    import_module = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name, package=None: e2b if name == "e2b" else import_module(name, package)
    )
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    built, _, _, _ = service(tmp_path, probes=readiness_probes(harbor=sys.executable, environment="e2b"))

    async def body(generator: HttpGenerator) -> object:
        return await generator.request("GET", "/healthz")

    assert run_with(built, body) == (
        503,
        {
            "ok": False,
            "missing": ["E2B_API_KEY"],
            "reasons": {"E2B_API_KEY": KEY_REASON},
            "tasks_root": str(tmp_path / "tasks"),
        },
    )
    monkeypatch.setenv("E2B_API_KEY", "e2b-test-key")
    assert run_with(built, body) == (200, {"ok": True, "tasks_root": str(tmp_path / "tasks")})


def test_the_wire_forms_round_trip(tmp_path: Path) -> None:
    task = HarborTask(
        name="t",
        files={
            "instruction.md": "Do the thing described here in enough words to pass.",
            "tests/test.sh": "echo 1 > /logs/verifier/reward.txt",
            "environment/Dockerfile": "FROM x\nRUN true\n",
            "environment/data.bin": b"\x00\xff",
        },
        config={"agent": {"timeout_sec": 30}},
        metadata={"generation": 1},
        source_agent_record_ids=("d1",),
    )
    assert task_from_document(task_document(task)) == task
    with pytest.raises(ValueError, match="not a Harbor task"):
        task_from_document({**task_document(task), "name": "Not A Name"})
    with pytest.raises(ValueError, match="no valid base64"):
        task_from_document({**task_document(task), "files": {"data.bin": {"base64": "%%"}}})
    with pytest.raises(ValueError, match="must be a JSON object"):
        task_from_document("task")
    rollout = TaskRollout(
        tmp_path / "t", "t", "e1", None, {"score": 0.5}, "the trial raised", (), 2, (), None, aborted_calls=1
    )
    assert rollout_from_document(rollout_document(rollout)) == rollout
    with pytest.raises(WireError, match="aborted_calls"):
        rollout_from_document({**rollout_document(rollout), "aborted_calls": -1})
    hinted = replace(rollout, extra_instructions=("Read the lock file first.",))
    assert rollout_from_document(rollout_document(hinted)) == hinted
    assert "extra_instructions" not in rollout_document(rollout)
    with pytest.raises(WireError, match="extra_instructions"):
        rollout_from_document({**rollout_document(rollout), "extra_instructions": [""]})
    with pytest.raises(ValueError, match="failed_calls"):
        rollout_from_document({**rollout_document(rollout), "failed_calls": "2"})
    with pytest.raises(WireError, match="rewards must map names to numbers"):
        rollout_from_document({**rollout_document(rollout), "rewards": {"score": "high"}})
    with pytest.raises(WireError, match="rewards must map names to numbers"):
        rollout_from_document({**rollout_document(rollout), "rewards": {"score": True}})
    turn = RolloutTurn(request={"messages": []}, response={"training": {"tokens": [1, 2]}})
    rollout = TaskRollout(tmp_path / "t", "t", "e2", 1.0, {"reward": 1.0}, "", (), 0, (), None, turns=(turn,))
    assert rollout_from_document(rollout_document(rollout)) == rollout, "a rollout carries its calls"
    with pytest.raises(WireError, match="turns must be objects"):
        rollout_from_document({**rollout_document(rollout), "turns": [{"request": {}}]})


def test_the_generator_section_is_parsed_in_either_spelling_and_unknown_fields_are_refused() -> None:
    settings = GeneratorSettings.from_config(
        {"tasks-root": "/tmp/t", "designer-timeout-s": 60, "agent": {"name": "terminus-2"}}, setting="generator"
    )
    assert settings.tasks_root == "/tmp/t" and settings.designer_timeout_s == 60.0 and settings.port == 8910
    assert GeneratorSettings.from_config({"tasks_root": "/tmp/t"}, setting="generator").tasks_root == "/tmp/t"
    for section, message in (
        ({}, "tasks_root is required"),
        ({"tasks-root": "/tmp/t", "bogus": 1}, "unknown config fields: bogus"),
        ({"tasks-root": "/tmp/t", "concurrency": 0}, "concurrency must be at least 1"),
        ({"tasks-root": "/tmp/t", "agent": {"kwargs": {}}}, "Harbor agent name"),
        ({"tasks-root": "/tmp/t", "port": 0}, "port must be"),
        ({"tasks-root": "/tmp/t", "tasks_root": "/tmp/u"}, "twice"),
        ({"tasks-root": "/tmp/t", "designer-api": "anthropic"}, "designer-api must be openai or responses"),
        ({"tasks-root": "/tmp/t", "environment": "e2b"}, "environment"),
    ):
        with pytest.raises(ValueError, match=message):
            GeneratorSettings.from_config(section, setting="generator")
    with pytest.raises(ValueError, match="must be an object"):
        GeneratorSettings.from_config("tasks", setting="generator")  # type: ignore[arg-type]


def source_records() -> tuple[AgentRecord, ...]:
    return (
        AgentRecord.create(
            agent_record_id="original-inference",
            scenario="spade",
            request_type=RequestType.INFERENCE,
            payload={"messages": [{"role": "user", "content": "Recover the service port from its state file."}]},
            created_at=123.0,
            artifact_id="artifact-1",
        ),
        AgentRecord.create(
            agent_record_id="original-report",
            scenario="spade",
            request_type=RequestType.REPORT,
            payload={"score": 1, "feedback": "The port was recovered."},
            references=("original-inference",),
            created_at=124.0,
        ),
    )


def spade(generator: HttpGenerator, tmp_path: Path) -> SpadeTaskGenerator:
    return SpadeTaskGenerator(
        scenario="spade", generator_client=generator, state=generator_state(tmp_path / "state", "spade"), count=1
    )


def test_history_and_materials_reach_the_designer_and_feedback_uses_its_receipt(tmp_path: Path) -> None:
    built, designer, checks, rollouts = service(tmp_path)
    material = tmp_path / "selected-snapshot"
    (material / "state").mkdir(parents=True)
    (material / "state" / "app.port").write_text("8472\n")
    sources = source_records()
    generation_request = TaskGenerationRequest(sources, "Rebuild this port recovery task", (material,))

    async def body(generator: HttpGenerator) -> None:
        task_generator = spade(generator, tmp_path)
        (task,) = await task_generator.generate(generation_request)
        assert task.source_agent_record_ids == ("original-inference", "original-report")
        assert task.metadata["designer_record_id"] == "designer-1"
        assert task.name.startswith("harbor-history-")
        assert (await task_generator.validate(task)).is_valid
        # Two rollouts of the staged task, as a training rollout runs them, give the Designer its result.
        written = await generator.write_task(task)
        training = await generator.run_rollouts(
            written.path, scenario="spade", arm="plain", count=2, extra_instruction_files=(), tags={"round": "0"}
        )
        result = TaskRolloutResult(task.name, rewards_of(training))
        assert len(result.rollout_rewards) == 2
        assert read_harbor_task(tmp_path / "tasks" / task.name).source_agent_record_ids == task.source_agent_record_ids
        await task_generator.record_results((result.generated(task),), generation=0)

    run_with(built, body)
    prompt = designer.calls[0]["messages"][1]["content"]
    assert "Recover the service port from its state file." in prompt
    assert "The port was recovered." in prompt
    assert "asset-0/state/app.port" in prompt and "8472" in prompt
    assert str(material) not in prompt
    assert "before the task was solved" in prompt
    assert len(checks.calls) == 1 and len(rollouts.calls) == 2
    assert [report["record_id"] for report in designer.reports] == ["designer-1"]


def test_a_history_proposal_keeps_a_written_loop_task(tmp_path: Path) -> None:
    built, _, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> None:
        task_generator = spade(generator, tmp_path)
        (loop,) = await task_generator.generate(TaskGenerationRequest((), "shell tasks"))
        written = await generator.write_task(loop)

        (history,) = await task_generator.generate(TaskGenerationRequest(source_records(), "rebuild"))

        assert (await task_generator.validate(history)).is_valid and history.name != loop.name
        assert read_harbor_task(written.path).digest == loop.digest

    run_with(built, body)


def test_history_write_refuses_a_name_conflict_without_replacing_the_task(tmp_path: Path) -> None:
    built, _, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> None:
        task_generator = spade(generator, tmp_path)
        (item,) = await task_generator.generate(TaskGenerationRequest(source_records(), "rebuild"))
        written = await task_generator.write(item)
        instruction = f"{item.files['instruction.md']}Use the supplied state file.\n"
        conflicting = replace(item, files={**item.files, "instruction.md": instruction})

        with pytest.raises(TaskNameConflictError):
            await task_generator.write(conflicting)

        assert read_harbor_task(written.path).digest == item.digest

    run_with(built, body)


def test_source_record_wire_roundtrip_preserves_payload_and_version() -> None:
    sources = source_records()
    document = designer_request_document(DesignerRequest(TaskGenerationRequest(sources, "rebuild")))
    assert source_records_from_document(document, scenario="spade") == sources


@pytest.mark.parametrize("invalid", ["cross-scenario", "duplicate", "payload", "timestamp", "asset-path", "size"])
def test_invalid_sources_are_refused_before_the_designer_call(tmp_path: Path, invalid: str) -> None:
    built, designer, _, _ = service(tmp_path)
    fields = designer_request_document(DesignerRequest(TaskGenerationRequest(source_records(), "rebuild")))
    if invalid == "cross-scenario":
        fields["source_records"][0]["scenario"] = "another-scenario"
    elif invalid == "duplicate":
        fields["source_records"].append(fields["source_records"][0])
    elif invalid == "payload":
        fields["source_records"][0]["payload"] = "not an object"
    elif invalid == "timestamp":
        fields["source_records"][0]["created_at"] = "yesterday"
    elif invalid == "asset-path":
        fields["asset_files"] = {"../outside.txt": "text"}
    else:
        fields["source_records"][0]["payload"] = {"text": "x" * (512 * 1024)}

    async def body(generator: HttpGenerator) -> None:
        status, result = await generator.request("POST", "/proposals", body={"scenario": "spade", "request": fields})
        assert status == 400 and result["error"]

    run_with(built, body)
    assert designer.calls == []


def test_source_based_refusal_reports_the_designer_receipt(tmp_path: Path) -> None:
    built, designer, _, _ = service(tmp_path, designer=StandInDesigner(["Missing original input files."]))

    async def body(generator: HttpGenerator) -> None:
        task_generator = spade(generator, tmp_path)
        assert await task_generator.generate(TaskGenerationRequest(source_records(), "rebuild")) == ()
        await task_generator.record_results((), generation=0)

    run_with(built, body)
    assert designer.reports[0]["record_id"] == "designer-1"
    assert designer.reports[0]["score"] == 0


def test_legacy_proposal_without_source_fields_still_works(tmp_path: Path) -> None:
    built, _, _, _ = service(tmp_path)

    async def body(generator: HttpGenerator) -> None:
        result = await generator.job_result(
            await generator.call(
                "POST", "/proposals", body={"scenario": "spade", "request": {"target": "shell inspection"}}
            )
        )
        task = task_from_document(result["task"])
        assert task.source_agent_record_ids == (result["record_id"],)
        assert "designer_record_id" not in task.metadata

    run_with(built, body)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing", "asset"),
        ("binary", "asset"),
        ("symlink", "asset"),
        ("oversized", "asset"),
        # A snapshot with too many files is not partially forwarded.
        ("too-many-files", "128 files"),
    ],
)
def test_invalid_materials_fail_before_proposing(tmp_path: Path, failure: str, message: str) -> None:
    built, designer, _, _ = service(tmp_path)
    material = tmp_path / "material"
    if failure == "binary":
        material.write_bytes(b"\xff\x00")
    elif failure == "symlink":
        material.mkdir()
        (material / "outside").symlink_to(tmp_path, target_is_directory=True)
    elif failure == "oversized":
        material.write_bytes(b"x" * (256 * 1024 + 1))
    elif failure == "too-many-files":
        material.mkdir()
        for index in range(129):
            (material / f"input-{index}.txt").write_text("text")

    async def body(generator: HttpGenerator) -> None:
        with pytest.raises(ValueError, match=message):
            await generator.propose(
                DesignerRequest(TaskGenerationRequest((), "rebuild", (material,))),
                scenario="spade",
                generation=0,
                index=0,
                tags={},
            )

    run_with(built, body)
    assert designer.calls == []


@pytest.mark.parametrize("material_form", ["paths", "contents"])
def test_generator_accepts_the_shared_request_without_a_processor(tmp_path: Path, material_form: str) -> None:
    built, designer, _, _ = service(tmp_path)
    if material_form == "paths":
        material = tmp_path / "state.txt"
        material.write_text("The service port is 8472.")
        inputs = TaskGenerationRequest(source_records(), "Recover the port", (material,))
    else:
        inputs = TaskGenerationRequest(
            source_records(), "Recover the port", asset_files={"state.txt": "The service port is 8472."}
        )

    async def body(generator: HttpGenerator) -> None:
        proposal = await generator.propose(
            DesignerRequest(inputs, difficulty="hard"), scenario="spade", generation=0, index=0, tags={}
        )
        assert proposal.task.source_agent_record_ids == ("original-inference", "original-report")
        assert proposal.task.metadata["difficulty"] == "hard"

    run_with(built, body)
    prompt = designer.calls[0]["messages"][1]["content"]
    assert "The service port is 8472." in prompt
    assert inputs.assets or inputs.asset_files


def test_worker_scope_stops_harbor_without_a_shared_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reef.execution.jobs.CLOSE_GRACE_S", 0.01)
    pid_path = tmp_path / "harbor.pid"
    cleanup_path = tmp_path / "cleaned"
    harbor = tmp_path / "harbor"
    harbor.write_text(
        f"#!{sys.executable}\nimport os, pathlib, signal, sys, time\n"
        f"def stop(*args):\n    pathlib.Path({str(cleanup_path)!r}).touch()\n    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n"
    )
    harbor.chmod(0o755)
    built, _, _, _ = service(tmp_path, checks=HarborChecks(harbor=str(harbor)))

    async def body(generator: HttpGenerator) -> object:
        _, written = await propose_and_write(generator)
        submitted = await generator.call("POST", "/checks", body={"path": str(written.path)})
        deadline = time.monotonic() + 5
        # write_text makes the file before it writes the PID: wait for the PID, not for the file.
        while not (pid_path.exists() and pid_path.read_text()) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert pid_path.exists() and pid_path.read_text()
        return submitted["job"]

    job_id = run_with(built, body)
    assert isinstance(job_id, str)
    assert cleanup_path.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_path.read_text()), 0)
    job = built.jobs.get(job_id)
    assert job is not None and job.state == "failed" and job.result is None
    assert built.jobs.worker.wait_closed(0)


def test_generator_contracts_decode_without_a_task_loader():
    from reef.core.http import generator
    from reef.core.http.generator import task_document
    from reef.protocol.samples.generator import DesignerRequest, TaskGenerationRequest

    request = DesignerRequest(TaskGenerationRequest((), "compare two rows", asset_files={"table.txt": "a"}))
    body = generator.propose_body(request, scenario="s", generation=1, index=2, tags={}, model=None)
    assert generator.designer_request(body) == ("s", request)
    document = task_document("demo", {"binary": b"\xff"}, {}, {}, ())
    assert generator.task_fields(document)["files"] == {"binary": b"\xff"}
    with pytest.raises(generator.WireError, match="valid base64"):
        generator.task_fields({"name": "demo", "files": {"binary": {"base64": "!"}}})


def distinct_task(index: int) -> HarborTask:
    port = 8500 + index
    document = json.loads(json.dumps(DOCUMENT).replace("8471", str(port)))
    return HarborTask(
        name=f"cached-task-{index:03d}",
        files={
            "instruction.md": document["instruction"],
            "environment/Dockerfile": document["environment"]["Dockerfile"],
            "tests/test.sh": document["tests"]["test.sh"],
            "solution/solve.sh": document["solution"]["solve.sh"],
        },
        source_agent_record_ids=(f"designer-{index}",),
    )


def test_writing_many_tasks_caches_hashes_and_delete_evicts_the_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reef.samples.generator.server as server_module

    calls: list[Path] = []
    real_read = server_module.read_harbor_task

    def counted_read(path: Path) -> HarborTask:
        calls.append(path)
        return real_read(path)

    monkeypatch.setattr(server_module, "read_harbor_task", counted_read)
    built, _, _, _ = service(tmp_path)
    tasks = [distinct_task(index) for index in range(20)]

    async def write_twenty(generator: HttpGenerator) -> None:
        for task in tasks:
            written = await generator.write_task(task)
            assert written.created
        # Deleting a task evicts its hash so the same content can be written again under another name.
        with pytest.raises(DuplicateTaskError):
            await generator.write_task(replace(tasks[0], name="duplicate-before-delete"))
        await generator.delete_task(tasks[0].name)
        rewritten = await generator.write_task(replace(tasks[0], name="rewritten-after-delete"))
        assert rewritten.created

    run_with(built, write_twenty)
    # No pre-existing tasks on disk: writing 20 new tasks and rewriting after delete never re-parses the root.
    assert calls == []

    # Add an invalid directory and hydrate a fresh server: existing valid tasks are read once total.
    bad_dir = tmp_path / "tasks" / "broken-task"
    bad_dir.mkdir(parents=True)
    (bad_dir / "task.toml").write_text("not valid toml = [")
    fresh, _, _, _ = service(tmp_path)

    async def write_more_on_fresh(generator: HttpGenerator) -> None:
        assert len(fresh.known_hashes()) == 20
        assert (await generator.write_task(distinct_task(20))).created
        assert (await generator.write_task(distinct_task(21))).created
        assert len(fresh.known_hashes()) == 22

    run_with(fresh, write_more_on_fresh)
    # Each of the 20 valid task directories is read once, when the index loads, not per write. The invalid one is
    # read again on each of the 4 checks of the index, in case it was only unreadable for a time.
    assert len([path for path in calls if path.name != "broken-task"]) == 20
    assert len([path for path in calls if path.name == "broken-task"]) == 4


def test_concurrent_duplicate_writes_accept_only_one_task(tmp_path: Path) -> None:
    built, _, _, _ = service(tmp_path)
    first = distinct_task(0)
    second = replace(first, name="cached-task-duplicate")

    async def body(generator: HttpGenerator) -> list[int]:
        responses = await asyncio.gather(
            generator.request("POST", "/tasks", body=task_document(first)),
            generator.request("POST", "/tasks", body=task_document(second)),
        )
        return sorted(status for status, _ in responses)

    assert run_with(built, body) == [201, 409]


def test_remove_task_evicts_absent_dir_and_keeps_hash_on_failed_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from reef.samples.generator import server as server_module

    built, _, _, _ = service(tmp_path)
    task = distinct_task(0)
    assert built.store_task(task)[0] == 201
    assert len(built.known_hashes()) == 1

    real_rmtree = shutil.rmtree
    target = tmp_path / "tasks" / task.name

    def fail_rmtree(path: Path | str, *args: object, **kwargs: object) -> None:
        if Path(path) == target:
            raise OSError("permission denied")
        real_rmtree(path)

    with monkeypatch.context() as patch:
        patch.setattr(server_module.shutil, "rmtree", fail_rmtree)
        with pytest.raises(OSError, match="permission denied"):
            built.remove_task(task.name)
        assert built.store_task(replace(task, name="duplicate-after-failed-delete"))[0] == 409
        # The route still answers 204, so a recipe that deletes its validated copy keeps the validation outcome.
        assert run_with(built, lambda generator: generator.request("DELETE", f"/tasks/{task.name}"))[0] == 204
        assert built.store_task(replace(task, name="duplicate-after-failed-route-delete"))[0] == 409

    real_rmtree(tmp_path / "tasks" / task.name)
    assert built.remove_task(task.name) is False
    assert built.store_task(replace(task, name="rewritten-after-absent-delete"))[0] == 201


def test_a_task_unreadable_when_the_index_loads_is_read_again_on_the_next_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.core.tasks.harbor import HarborTaskError, write_harbor_task
    from reef.samples.generator import server as server_module

    task = distinct_task(0)
    write_harbor_task(task, tmp_path / "tasks")
    built, _, _, _ = service(tmp_path)
    real_read = server_module.read_harbor_task
    failures = [task.name]

    def read_once_failing(path: Path) -> HarborTask:
        if failures and Path(path).name == failures[0]:
            failures.pop()
            raise HarborTaskError(f"{path} cannot be read: I/O error")
        return real_read(path)

    monkeypatch.setattr(server_module, "read_harbor_task", read_once_failing)
    assert built.known_hashes() == set()
    # The storage recovered: the task is in the index, so the same content under another name is a duplicate.
    assert built.store_task(replace(task, name="duplicate-after-recovery"))[0] == 409


def test_a_delete_of_an_absent_name_does_not_remove_a_task_written_while_it_waits(tmp_path: Path) -> None:
    from reef.core.tasks.harbor import write_harbor_task

    built, _, _, _ = service(tmp_path)
    task = distinct_task(0)

    held, release = threading.Event(), threading.Event()

    def write_under_the_lock() -> None:
        # A write holds the lock when the delete arrives, and writes the name that the delete asks for.
        with built.task_cache_lock:
            held.set()
            release.wait(5)
            write_harbor_task(task, tmp_path / "tasks")

    writer = threading.Thread(target=write_under_the_lock)

    async def body(generator: HttpGenerator) -> int:
        writer.start()
        assert await asyncio.to_thread(held.wait, 5)
        try:
            status, _ = await asyncio.wait_for(generator.request("DELETE", f"/tasks/{task.name}"), timeout=5)
        finally:
            release.set()
            await asyncio.to_thread(writer.join, 5)
        return status

    assert run_with(built, body) == 404
    assert (tmp_path / "tasks" / task.name / "task.toml").is_file()


def test_deleting_an_externally_removed_cached_task_allows_rewriting_its_content(tmp_path: Path) -> None:
    import shutil

    built, _, _, _ = service(tmp_path)
    task = distinct_task(0)

    async def body(generator: HttpGenerator) -> tuple[int, int, int]:
        created, _ = await generator.request("POST", "/tasks", body=task_document(task))
        shutil.rmtree(tmp_path / "tasks" / task.name)
        deleted, _ = await generator.request("DELETE", f"/tasks/{task.name}")
        rewritten, _ = await generator.request(
            "POST", "/tasks", body=task_document(replace(task, name="rewritten-after-external-delete"))
        )
        return created, deleted, rewritten

    assert run_with(built, body) == (201, 404, 201)
