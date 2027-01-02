"""The task rollout runner: an agent's calls through the capture proxy, the verifier reward reported against the receipts."""

from __future__ import annotations

import asyncio
import contextlib
import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from reef_client.serve import CapturedTurn

from reef.core.evaluation.policy import PolicyHarness, PolicyModel, RolloutRequest
from reef.core.http.wire import ROLLOUT_HEADER
from reef.core.tasks.harbor import HarborTask, write_harbor_task
from reef.core.tasks.split import TaskSplit, read_split_manifest
from reef.core.work.images import PreparedImage
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.process import SandboxCapacityError
from reef.execution.sandbox.task_environment import HARBOR_DOCKER_ENVIRONMENT, HARBOR_MODAL_ENVIRONMENT
from reef.execution.sandbox.trial_settings import HARBOR_E2B_ENVIRONMENT
from reef.harness.capture import CaptureObserver, TaggedStore, call_answered
from reef.harness.harbor.capture_mode import call_aborted
from reef.harness.harbor.rollouts import (
    DEFAULT_AGENT,
    ReefEvalLab,
    RolloutRow,
    TaskLab,
    TaskRolloutError,
    TaskRolloutRunner,
    bound_agent,
    main,
    rollout_line,
    rollout_reward,
    task_identity,
)
from reef.protocol.evaluation.scores import RolloutScore
from reef.protocol.samples.generator import TaskRollout
from tests.support.polling import WAIT_SECONDS
from tests.support.provider_streams import STREAMS, events, folded
from tests.support.stand_in_reef import StandInReef
from tests.support.task_split import write_split_manifest

#: The Harbor environment config of an ``e2b`` trial of a task with no agent time limit: no lifetime, so the sandbox
#: keeps Harbor's default.
E2B_CONFIG = {"type": "e2b", "import_path": HARBOR_E2B_ENVIRONMENT}


class StandInLab(TaskLab):
    """Runs by calling the model twice through the api_base the agent was given, then answers with fixed rewards."""

    def __init__(
        self, rewards: Mapping[str, float], error: str = "", turns: int = 2, trial_uri: str | None = None
    ) -> None:
        self.rewards = dict(rewards)
        self.error = error
        self.turns = turns
        self.trial_uri = trial_uri
        self.calls: list[dict[str, object]] = []
        self.builds: list[dict[str, object]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.calls.append(
            {"task_path": task_path, "agent": agent, "key": key, "tags": dict(tags), "overrides": dict(overrides)}
        )
        kwargs = agent["kwargs"]
        for turn in range(self.turns):
            body = json.dumps(
                {"model": agent["model_name"], "messages": [{"role": "user", "content": f"turn {turn}"}]}
            )
            request = urllib.request.Request(
                f"{kwargs['api_base']}/chat/completions",
                data=body.encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer agent-side"},
                method="POST",
            )
            # An agent that is refused keeps going, like terminus after its retries; the rollout still ends.
            with contextlib.suppress(urllib.error.HTTPError), urllib.request.urlopen(request, timeout=60) as response:
                response.read()
        return RolloutRow(
            rewards=self.rewards, error=self.error, trial_uri=self.trial_uri or f"trials/{task_path.name}"
        )

    async def build_environment(self, task_path, *, overrides) -> str:
        self.builds.append({"task_path": task_path, "overrides": dict(overrides)})
        return ""


class TemplateLab(StandInLab):
    """A lab whose environment is one template per task, built at the first start of the task, the way E2B builds.

    A start that finds the task's template building fails, as E2B cancels all but one build of a template.
    ``build_errors`` names the tasks whose build fails, with the error. ``rollout_starts`` holds the task of each
    rollout that started.
    """

    def __init__(self, build_errors: Mapping[str, str] | None = None, *, failing_builds: int = 1_000_000) -> None:
        super().__init__({"reward": 1.0})
        self.build_errors = dict(build_errors or {})
        # The number of times each erroring task's build fails before it succeeds.
        self.failing_builds = failing_builds
        self.failed_builds: dict[str, int] = {}
        self.template_builds: list[str] = []
        self.built: set[str] = set()
        self.building: set[str] = set()
        self.most_building = 0
        self.rollout_starts: list[Path] = []

    async def start(self, task_path: Path) -> str:
        name = task_path.name
        if name in self.building:
            return "build was cancelled"
        if name not in self.built:
            self.template_builds.append(name)
            self.building.add(name)
            self.most_building = max(self.most_building, len(self.building))
            await asyncio.sleep(0.05)
            self.building.discard(name)
            if name in self.build_errors and self.failed_builds.get(name, 0) < self.failing_builds:
                self.failed_builds[name] = self.failed_builds.get(name, 0) + 1
                return self.build_errors[name]
            self.built.add(name)
        return ""

    async def build_environment(self, task_path, *, overrides) -> str:
        await super().build_environment(task_path, overrides=overrides)
        return await self.start(task_path)

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.rollout_starts.append(task_path)
        error = await self.start(task_path)
        if error:
            return RolloutRow(rewards={}, error=error)
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.fixture
def reef():
    with contextlib.closing(StandInReef()) as service:
        yield service


def written_task(root: Path, name: str, record_id: str = "rec-source") -> Path:
    task = HarborTask(
        name=name,
        files={
            "instruction.md": "List the files in the working directory and write their count to /app/count.txt.",
            "tests/test.sh": "#!/bin/sh\nmkdir -p /logs/verifier\necho 1 > /logs/verifier/reward.txt\n",
            "environment/Dockerfile": "FROM python:3.12-slim\nWORKDIR /app\n",
        },
        source_agent_record_ids=(record_id,),
    )
    return write_harbor_task(task, root)


def rollout(reward: float | None, error: str = "") -> TaskRollout:
    """A finished rollout of task ``t`` with ``reward`` and ``error`` and nothing else."""
    return TaskRollout(Path("t"), "t", "e", reward, {}, error, (), 0, (), None)


def command_options(reef: StandInReef, work_dir: Path) -> list[str]:
    """The command's options that name the service, the scenario, the model and the work directory."""
    return ["--reef-url", reef.url, "--scenario", "guess", "--model", "m", "--work-dir", str(work_dir)]


def runner(reef: StandInReef, tmp_path: Path, lab: TaskLab, **overrides: object) -> TaskRolloutRunner:
    fields: dict[str, object] = {
        "reef_url": reef.url,
        "scenario": "guess",
        "model": "qwen3.8:27b",
        "work_dir": tmp_path / "work",
        "token": "tok",
        "lab": lab,
    }
    fields.update(overrides)
    return TaskRolloutRunner(**fields)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------ pure parts


def test_bound_agent_fills_the_placeholders_wherever_they_sit() -> None:
    agent = {
        "name": "claude-code",
        "model_name": "{model}",
        "override_timeout_sec": float("inf"),
        "env": {"ANTHROPIC_BASE_URL": "{base_url}", "ANTHROPIC_API_KEY": "{api_key}"},
        "kwargs": {"flags": ["--model", "{model}"], "retries": 2},
    }
    bound = bound_agent(agent, model="m", base_url="http://127.0.0.1:1", api_key="k")
    assert bound == {
        "name": "claude-code",
        "model_name": "m",
        "override_timeout_sec": float("inf"),
        "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:1", "ANTHROPIC_API_KEY": "k"},
        "kwargs": {"flags": ["--model", "m"], "retries": 2},
    }
    limits = {"override_timeout_sec": 0, "override_setup_timeout_sec": None}
    default = bound_agent({**DEFAULT_AGENT, **limits}, model="m", base_url="http://h:2", api_key="k")
    assert default["model_name"] == "openai/m", "LiteLLM honours api_base only under a provider prefix"
    assert default["kwargs"] == {"api_base": "http://h:2/v1", "llm_kwargs": {"api_key": "k"}}
    assert {name: limit for name, limit in default.items() if name in limits} == limits


@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ({"accuracy": 1}, 1.0),
        ({}, None),
        ({"reward": float("nan")}, None),
        ({"reward": True}, None),
        ({"reward": 10**308}, 1e308),
        ({"reward": 10**309}, None),
        ({"reward": -(10**309)}, None),
    ],
)
def test_rollout_reward_is_the_finite_primary_reward(rewards, expected) -> None:
    assert rollout_reward(rewards) == expected


def test_task_identity_carries_the_reef_digest_only_when_the_task_has_one(tmp_path: Path) -> None:
    written = written_task(tmp_path, "t-written")
    identity = task_identity(written)
    assert identity["name"] == "t-written" and identity["path"] == str(written) and len(identity["digest"]) == 64
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "task.toml").write_text('version = "1.0"\n')
    assert task_identity(foreign) == {"name": "foreign", "path": str(foreign)}


# ------------------------------------------------------------------------------------------------ running


def test_a_scored_rollout_is_reported_against_its_receipts(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    hint = tmp_path / "hint.md"
    hint.write_text("Count with ls | wc -l.\n")
    lab = StandInLab({"reward": 1.0})
    ran = runner(reef, tmp_path, lab, labels={"arm": "hint"}, extra_instruction_paths=[hint]).run(task_path)

    assert ran.reward == 1.0 and ran.receipts == ("rec-1", "rec-2") and ran.error == ""
    assert ran.report_agent_record_ids == ("rep-1",)
    assert ran.trial_uri == "trials/t1" and len(ran.rollout_id) == 32

    call = lab.calls[0]
    assert call["task_path"] == task_path and call["key"] == ran.rollout_id
    assert call["tags"] == {"task": "t1", "rollout": ran.rollout_id, "arm": "hint"}
    assert call["overrides"] == {
        "environment": {"type": "docker", "import_path": HARBOR_DOCKER_ENVIRONMENT},
        "extra_instructions": ["Count with ls | wc -l.\n"],
    }
    agent = call["agent"]
    assert agent["name"] == "terminus-2" and agent["model_name"] == "openai/qwen3.8:27b"
    assert agent["kwargs"]["api_base"].startswith("http://127.0.0.1:") and agent["kwargs"]["api_base"].endswith("/v1")
    assert agent["kwargs"]["llm_kwargs"] == {"api_key": "reef"}, "the proxy injects the token; no trial dir holds it"
    assert ran.failed_calls == 0

    headers = reef.inferences[0]["headers"]
    assert headers["x-reef-scenario"] == "guess" and headers["authorization"] == "Bearer tok"
    assert headers["x-reef-tag-task"] == "t1" and headers["x-reef-tag-arm"] == "hint"
    assert headers["x-reef-tag-rollout"] == ran.rollout_id
    assert ran.extra_instructions == ("Count with ls | wc -l.\n",)

    report = reef.reports[0]
    assert report["headers"]["x-reef-scenario"] == "guess" and report["headers"]["authorization"] == "Bearer tok"
    body = report["body"]
    # The last call ends the rollout's trajectory; Reef expands it to both calls.
    assert body["score"] == 1.0 and body["references"] == ["rec-2"]
    assert body["feedback"] == "verifier reward 1.0 on t1"
    assert body["metadata"]["task"] == task_identity(task_path)
    assert body["metadata"]["rollout"] == {
        "id": ran.rollout_id,
        "agent": "terminus-2",
        "labels": {"arm": "hint"},
        "rewards": {"reward": 1.0},
        "trial_uri": "trials/t1",
        "extra_instructions": ["Count with ls | wc -l.\n"],
    }


def test_a_task_gives_its_own_extra_instructions_after_those_of_the_runner(reef: StandInReef, tmp_path: Path) -> None:
    task_path = tmp_path / "tasks" / "t1"
    task_path.mkdir(parents=True)
    (task_path / "task.toml").write_text('version = "1.0"\n')
    (task_path / "extra_instructions.md").write_text("Read the lock file first.")
    for_all_tasks = tmp_path / "all.md"
    for_all_tasks.write_text("Answer in English.")
    lab = StandInLab({"reward": 1.0})
    ran = runner(reef, tmp_path, lab, extra_instruction_paths=[for_all_tasks]).run(task_path)

    # Harbor gets the texts that the runner read, so the rollout records what its agent received.
    assert lab.calls[0]["overrides"]["extra_instructions"] == ["Answer in English.", "Read the lock file first."]
    assert "extra_instruction_paths" not in lab.calls[0]["overrides"]
    assert ran.extra_instructions == ("Answer in English.", "Read the lock file first.")

    plain = tmp_path / "tasks" / "t2"
    plain.mkdir()
    (plain / "task.toml").write_text('version = "1.0"\n')
    without = runner(reef, tmp_path, StandInLab({"reward": 1.0})).run(plain)
    assert (
        without.extra_instructions == ()
        and "extra_instructions" not in reef.reports[-1]["body"]["metadata"]["rollout"]
    )

    (plain / "extra_instructions.md").write_text("")
    with pytest.raises(TaskRolloutError, match="is empty"):
        runner(reef, tmp_path, StandInLab({"reward": 1.0})).run(plain)


def test_an_unrecorded_rollout_keeps_its_calls_and_reports_nothing(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    ran = runner(reef, tmp_path, StandInLab({"reward": 1.0}), is_reporting=False, is_unrecorded=True).run(task_path)
    assert ran.reward == 1.0 and ran.error == "" and ran.failed_calls == 0
    assert ran.receipts == () and ran.report_agent_record_ids == () and reef.reports == [], (
        "an unrecorded rollout keeps no record"
    )
    assert [turn.request["messages"][0]["content"] for turn in ran.turns] == ["turn 0", "turn 1"]
    assert all(turn.response["choices"][0]["message"]["content"] == "ls" for turn in ran.turns)
    headers = reef.inferences[0]["headers"]
    assert headers[ROLLOUT_HEADER] == "1" and headers["x-reef-scenario"] == "guess"
    with pytest.raises(TaskRolloutError, match="reports nothing"):
        runner(reef, tmp_path, StandInLab({}), is_unrecorded=True)


def test_an_unscored_rollout_is_kept_but_not_reported(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    ran = runner(reef, tmp_path, StandInLab({}, error="the container died")).run(task_path)
    assert ran.reward is None and ran.error == "the container died"
    assert ran.receipts == ("rec-1", "rec-2") and ran.report_agent_record_ids == () and reef.reports == []


def test_a_rollout_whose_verifier_names_no_primary_reward_says_so(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    ran = runner(reef, tmp_path, StandInLab({"correctness": 1.0, "style": 0.0})).run(task_path)
    assert ran.reward is None and ran.error == "the verifier wrote correctness, style and no reward entry"
    assert ran.report_agent_record_ids == () and reef.reports == []


def test_a_verifier_timeout_scores_the_configured_reward_and_is_reported(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    # Harbor names the trial with a file URI, which percent-encodes the space in this work dir.
    trial = tmp_path / "work dir" / "trials" / "t1__abc"
    trial.mkdir(parents=True)
    exception = {"exception_type": "VerifierTimeoutError", "exception_message": "timed out after 900.0 seconds"}
    (trial / "result.json").write_text(json.dumps({"exception_info": exception}))
    lab = StandInLab({}, error="timed out after 900.0 seconds", trial_uri=trial.as_uri())
    assert runner(reef, tmp_path, lab).run(task_path).reward is None, "unscored unless the runner opts in"
    ran = runner(reef, tmp_path, lab, verifier_timeout_reward=0.0).run(task_path)
    assert ran.reward == 0.0 and ran.report_agent_record_ids != () and len(reef.reports) == 1
    (trial / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "AgentTimeoutError"}}))
    assert runner(reef, tmp_path, lab, verifier_timeout_reward=0.0).run(task_path).reward is None
    (trial / "result.json").unlink()
    assert runner(reef, tmp_path, lab, verifier_timeout_reward=0.0).run(task_path).reward is None, "harbor was killed"


def test_a_rollout_without_model_calls_is_not_reported(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    ran = runner(reef, tmp_path, StandInLab({"reward": 1.0}, turns=0)).run(task_path)
    assert ran.reward == 1.0 and ran.receipts == () and ran.report_agent_record_ids == () and reef.reports == []


def test_a_refused_report_is_the_rollouts_error_and_the_rollout_comes_back_unreported(tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    with contextlib.closing(StandInReef(refuse_reports=True)) as reef:
        ran = runner(reef, tmp_path, StandInLab({"reward": 1.0})).run(task_path)
    assert ran.reward == 1.0 and ran.report_agent_record_ids == ()
    assert "the report for t1 was refused (400)" in ran.error


def test_the_agents_own_authorization_passes_through_without_a_token(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    lab = StandInLab({"reward": 1.0})
    ran = runner(reef, tmp_path, lab, token=None).run(task_path)
    assert ran.report_agent_record_ids != ()
    assert lab.calls[0]["agent"]["kwargs"]["llm_kwargs"] == {"api_key": "reef"}
    assert reef.inferences[0]["headers"]["authorization"] == "Bearer agent-side"
    assert "authorization" not in reef.reports[0]["headers"]


def test_a_measurement_run_keeps_its_rollouts_out_of_the_training_data(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    ran = runner(reef, tmp_path, StandInLab({"reward": 1.0}), is_reporting=False).run(task_path)
    assert ran.reward == 1.0 and ran.receipts == ("rec-1", "rec-2")
    assert ran.report_agent_record_ids == () and reef.reports == []


def test_rollouts_of_one_task_start_after_one_build_of_its_environment(reef: StandInReef, tmp_path: Path) -> None:
    paths = {name: written_task(tmp_path / "tasks", name) for name in ("t1", "t2", "t3")}
    lab = TemplateLab()
    running = runner(reef, tmp_path, lab, concurrency=7, environment="e2b")
    names = ["t1", "t2", "t1", "t3", "t2", "t1", "t2"]
    rollouts = running.run_rollouts(
        [RolloutRequest(running.harness, running.policy_model, str(paths[name])) for name in names]
    )
    assert [(rollout.name, rollout.reward, rollout.error) for rollout in rollouts] == [
        (name, 1.0, "") for name in names
    ]
    assert sorted(lab.template_builds) == ["t1", "t2", "t3"], "each task's template is built once"
    assert [build["task_path"] for build in lab.builds] == [paths["t1"], paths["t2"]], "t3 has one rollout"
    assert lab.builds[0]["overrides"] == {"environment": E2B_CONFIG}
    assert lab.most_building == 3, "no task waits for the build of another task"


@pytest.mark.parametrize(
    ("environment", "config"),
    [
        ("e2b", {**E2B_CONFIG, "kwargs": {"sandbox_timeout_secs": 12150}}),
        (
            "modal",
            {
                "type": "modal",
                "import_path": HARBOR_MODAL_ENVIRONMENT,
                "kwargs": {"modal_vm_runtime": True, "sandbox_timeout_secs": 12150},
            },
        ),
    ],
    ids=["e2b", "modal-vm"],
)
def test_a_cloud_task_build_and_its_rollouts_get_the_agents_time_limits(
    reef: StandInReef, tmp_path: Path, environment: str, config: dict[str, object]
) -> None:
    task_path = written_task(tmp_path / "tasks", "t")
    (task_path / "environment" / "docker-compose.yaml").write_text("services:\n  main: {}\n")
    (task_path / "task.toml").write_text("[agent]\ntimeout_sec = 900\n")
    limits = {"override_timeout_sec": "7200", "override_setup_timeout_sec": "150"}
    lab = StandInLab({"reward": 1.0}, turns=0)
    running = runner(reef, tmp_path, lab, concurrency=2, environment=environment, agent={**DEFAULT_AGENT, **limits})

    running.run_rollouts([RolloutRequest(running.harness, running.policy_model, str(task_path))] * 2)

    assert [build["overrides"] for build in lab.builds] == [{"environment": config}]
    assert [call["overrides"]["environment"] for call in lab.calls] == [config, config]
    assert [{name: call["agent"][name] for name in limits} for call in lab.calls] == [limits, limits]


def test_an_agent_time_limit_that_harbor_refuses_is_refused_before_the_trial(
    reef: StandInReef, tmp_path: Path
) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    lab = StandInLab({"reward": 1.0})
    agent = {**DEFAULT_AGENT, "override_timeout_sec": "soon"}
    # Harbor's AgentConfig refuses the value; its error is a ValueError that names the field.
    with pytest.raises(ValueError, match="override_timeout_sec"):
        runner(reef, tmp_path, lab, environment="e2b", agent=agent).run(task_path)
    assert lab.calls == [], "no trial starts with a sandbox that can end before it"


def test_a_build_holds_a_rollout_slot(reef: StandInReef, tmp_path: Path) -> None:
    paths = [written_task(tmp_path / "tasks", name) for name in ("t1", "t2")]
    lab = TemplateLab()
    running = runner(reef, tmp_path, lab, concurrency=1, environment="e2b")
    rollouts = running.run_rollouts(
        [RolloutRequest(running.harness, running.policy_model, str(path)) for path in paths * 2]
    )
    assert [rollout.reward for rollout in rollouts] == [1.0] * 4
    assert lab.most_building == 1, "with one slot, the two builds run one after the other"


def test_a_task_whose_environment_does_not_build_runs_no_rollout(reef: StandInReef, tmp_path: Path) -> None:
    bad, good = written_task(tmp_path / "tasks", "bad"), written_task(tmp_path / "tasks", "good")
    lab = TemplateLab({"bad": "COPY app.py: no such file"})
    running = runner(reef, tmp_path, lab, concurrency=4, environment="e2b")
    rollouts = running.run_rollouts(
        [RolloutRequest(running.harness, running.policy_model, str(path)) for path in (bad, good, bad, good)]
    )
    assert [rollout.reward for rollout in rollouts] == [None, 1.0, None, 1.0]
    assert rollouts[0].error == rollouts[2].error == "the environment of bad did not start: COPY app.py: no such file"
    assert rollouts[0].rollout_id != rollouts[2].rollout_id
    assert [running.rollout_score(rollout) for rollout in rollouts[::2]] == [RolloutScore.failed()] * 2
    assert lab.rollout_starts == [good, good], "no rollout of bad starts"
    assert lab.failed_builds == {"bad": 2}, "the build is tried twice"


def test_a_build_refused_for_want_of_capacity_names_itself_and_fails_only_its_own_task(
    reef: StandInReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Harbor records the refusal on the build's trial and raises nothing.
    trial = tmp_path / "trial"
    trial.mkdir()
    (trial / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "SandboxCapacityError"}}))
    refused, built = (written_task(tmp_path / "tasks", name) for name in ("refused", "built"))

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        if task_path == refused:
            return RolloutRow(rewards={}, error="no node for the sandbox", trial_uri=trial.as_uri())
        return RolloutRow(rewards={"reward": 1.0})

    monkeypatch.setattr(ReefEvalLab, "run", run)
    lab = ReefEvalLab(tmp_path / "lab")
    with pytest.raises(SandboxCapacityError, match="no node for the sandbox"):
        asyncio.run(lab.build_environment(refused, overrides={}))
    running = runner(reef, tmp_path, lab, environment="e2b")
    rollouts = running.run_rollouts(
        [RolloutRequest(running.harness, running.policy_model, str(path)) for path in (refused, refused, built, built)]
    )
    error = "the environment of refused did not start: no node for the sandbox"
    assert [rollout.error for rollout in rollouts] == [error, error, "", ""]


def test_a_refusal_without_a_text_still_fails_the_rollouts_of_its_task(reef: StandInReef, tmp_path: Path) -> None:
    class RefusingLab(StandInLab):
        async def build_environment(self, task_path, *, overrides) -> str:
            raise SandboxCapacityError

    task = written_task(tmp_path / "tasks", "t1")
    lab = RefusingLab({"reward": 1.0})
    running = runner(reef, tmp_path, lab, environment="e2b")
    rollouts = running.run_rollouts([RolloutRequest(running.harness, running.policy_model, str(task))] * 2)
    assert [rollout.error for rollout in rollouts] == ["the environment of t1 did not start: SandboxCapacityError"] * 2
    assert lab.calls == []


def test_a_build_that_fails_once_is_tried_again_and_the_rollouts_run(reef: StandInReef, tmp_path: Path) -> None:
    task = written_task(tmp_path / "tasks", "t1")
    lab = TemplateLab({"t1": "429: rate limit"}, failing_builds=1)
    running = runner(reef, tmp_path, lab, concurrency=4, environment="e2b")
    rollouts = running.run_rollouts([RolloutRequest(running.harness, running.policy_model, str(task))] * 3)
    assert [(rollout.reward, rollout.error) for rollout in rollouts] == [(1.0, "")] * 3
    assert len(lab.builds) == 2 and lab.template_builds == ["t1", "t1"]


def test_docker_rollouts_start_with_no_build_first(reef: StandInReef, tmp_path: Path) -> None:
    task = written_task(tmp_path / "tasks", "t1")
    lab = StandInLab({"reward": 1.0})
    running = runner(reef, tmp_path, lab, concurrency=4, environment="docker")
    rollouts = running.run_rollouts([RolloutRequest(running.harness, running.policy_model, str(task))] * 3)
    assert [rollout.reward for rollout in rollouts] == [1.0] * 3
    assert lab.builds == [], "Harbor builds one Docker image at a time"


#: A synthetic prepared image of a task's environment, by digest.
PREPARED = PreparedImage("environment", None, "registry.example/tasks/t1@sha256:" + "a" * 64, None, None, None)


def test_a_task_with_prepared_images_starts_its_rollouts_from_them_with_no_build_first(
    reef: StandInReef, tmp_path: Path
) -> None:
    prepared, plain = written_task(tmp_path / "tasks", "t1"), written_task(tmp_path / "tasks", "t2")
    lab = StandInLab({"reward": 1.0})
    images = TaskImages({str(prepared): (PREPARED,), str(plain): ()})
    running = runner(reef, tmp_path, lab, concurrency=4, environment="e2b", task_images=images)
    rollouts = running.run_rollouts(
        [RolloutRequest(running.harness, running.policy_model, str(path)) for path in (prepared, plain) * 2]
    )
    assert [rollout.reward for rollout in rollouts] == [1.0] * 4
    # A prepared image needs no build, so its rollouts wait for none; the other task builds once first, as before.
    assert [build["task_path"] for build in lab.builds] == [plain]
    environments = {call["task_path"].name: call["overrides"]["environment"] for call in lab.calls}
    kwargs = {"prepared_images": [PREPARED.to_json()], "task_directory": str(prepared)}
    assert environments == {"t1": {**E2B_CONFIG, "kwargs": kwargs}, "t2": E2B_CONFIG}


def test_a_task_that_the_prepared_images_do_not_list_runs_no_rollout(reef: StandInReef, tmp_path: Path) -> None:
    task = written_task(tmp_path / "tasks", "t1")
    lab = StandInLab({"reward": 1.0})
    # The same task name in another directory is another task.
    images = TaskImages({str(tmp_path / "other" / "t1"): (PREPARED,)})
    running = runner(reef, tmp_path, lab, environment="e2b", task_images=images)
    with pytest.raises(ValueError, match="list no task at"):
        running.run_rollouts([RolloutRequest(running.harness, running.policy_model, str(task))] * 2)
    assert lab.calls == [] and lab.builds == []
    with pytest.raises(TaskRolloutError, match="only an e2b runner starts prepared images"):
        runner(reef, tmp_path, lab, environment="docker", task_images=images)


def test_run_rollouts_refuses_a_directory_without_task_toml_before_any_build(
    reef: StandInReef, tmp_path: Path
) -> None:
    task, empty = written_task(tmp_path / "tasks", "t1"), tmp_path / "empty"
    empty.mkdir()
    lab = StandInLab({"reward": 1.0})
    running = runner(reef, tmp_path, lab)
    with pytest.raises(TaskRolloutError, match="not a Harbor task directory"):
        running.run_rollouts(
            [RolloutRequest(running.harness, running.policy_model, str(path)) for path in (task, task, empty, empty)]
        )
    assert lab.calls == [] and lab.builds == []


def test_the_reef_eval_lab_builds_with_an_install_only_trial_of_the_nop_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The source suite installs no reef-eval; the installed-wheel suite has it.
    pytest.importorskip("reef_eval")
    import reef_eval.lab
    from harbor.models.trial.config import TaskConfig, TrialConfig
    from reef_eval.types import EpisodeResult, EpisodeSpec

    trials: list[TrialConfig] = []

    class TrialConfigExecutor:
        """Validates the trial config the way reef-eval's Harbor executor does, and fails the trial."""

        def __init__(self, trials_dir: Path) -> None:
            self.trials_dir = trials_dir

        async def execute(self, spec: EpisodeSpec) -> EpisodeResult:
            task = TaskConfig.model_validate({"path": Path(spec.task)}).model_dump()
            config = {"task": task, "trials_dir": self.trials_dir, "agent": spec.agent, **spec.overrides}
            trials.append(TrialConfig.model_validate(config))
            return EpisodeResult(rewards={}, error="build was cancelled")

    monkeypatch.setattr(reef_eval.lab, "HarborExecutor", TrialConfigExecutor)
    task_path = written_task(tmp_path / "tasks", "t1")
    lab = ReefEvalLab(tmp_path / "lab")
    error = asyncio.run(lab.build_environment(task_path, overrides={"environment": {"type": "docker"}}))
    assert error == "build was cancelled"
    (trial,) = trials
    assert trial.install_only and trial.verifier.disable, "Harbor starts the environment and runs no agent or verifier"
    assert trial.agent.name == "nop" and trial.environment.type == "docker"


def test_two_runs_are_two_rollouts(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    lab = StandInLab({"reward": 1.0})
    rollout_runner = runner(reef, tmp_path, lab)
    first, second = rollout_runner.run(task_path), rollout_runner.run(task_path)
    assert first.rollout_id != second.rollout_id and lab.calls[0]["key"] != lab.calls[1]["key"]
    assert [report["body"]["references"] for report in reef.reports] == [["rec-2"], ["rec-4"]]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"reef_url": ""}, "reef_url must be a non-empty string"),
        ({"scenario": " "}, "scenario must be a non-empty string"),
        ({"agent": {"kwargs": {}}}, "agent must carry a Harbor agent name or an import_path"),
        (
            {"extra_instruction_paths": [Path("/nowhere/hint.md")]},
            "extra instruction file /nowhere/hint.md does not exist",
        ),
    ],
)
def test_a_runner_refuses_an_incomplete_configuration(reef: StandInReef, tmp_path: Path, overrides, message) -> None:
    with pytest.raises(TaskRolloutError, match=message):
        runner(reef, tmp_path, StandInLab({"reward": 1.0}), **overrides)


def test_a_directory_without_task_toml_is_refused(reef: StandInReef, tmp_path: Path) -> None:
    with pytest.raises(TaskRolloutError, match="not a Harbor task directory"):
        runner(reef, tmp_path, StandInLab({"reward": 1.0})).run(tmp_path)


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ({"my arm": "x"}, "label name 'my arm' must be letters"),
        ({"arm/v2": "x"}, "label name 'arm/v2' must be letters"),
        ({"task": "other"}, "label 'task' is the rollout runner's own tag"),
        ({"arm": "提示"}, "needs a non-empty printable ASCII value"),
        ({"arm": " "}, "needs a non-empty printable ASCII value"),
    ],
)
def test_a_label_that_cannot_ride_as_a_header_is_refused(reef: StandInReef, tmp_path: Path, labels, message) -> None:
    with pytest.raises(TaskRolloutError, match=message):
        runner(reef, tmp_path, StandInLab({"reward": 1.0}), labels=labels)


def test_labels_reach_the_inference_tags_and_the_report_the_way_the_service_stores_tags(
    reef: StandInReef, tmp_path: Path
) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    labels = {"Arm": " Hint ", "batch": "tasks:generated-tasks:1", "task_use": "use-t1-0"}
    ran = runner(reef, tmp_path, StandInLab({"reward": 1.0}), labels=labels).run(task_path)
    stored = {"arm": "Hint", "batch": "tasks:generated-tasks:1", "task_use": "use-t1-0"}
    headers = reef.inferences[0]["headers"]
    assert {name: headers[f"x-reef-tag-{name}"] for name in stored} == stored
    assert reef.reports[0]["body"]["metadata"]["rollout"]["labels"] == stored and ran.report_agent_record_ids != ()


def test_refused_model_calls_are_named_in_the_error_whether_or_not_the_rollout_is_recorded(tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    with contextlib.closing(StandInReef(refuse_inference=True)) as reef:
        ran = runner(reef, tmp_path, StandInLab({"reward": 1.0})).run(task_path)
        unrecorded = runner(reef, tmp_path, StandInLab({"reward": 0.0}), is_reporting=False, is_unrecorded=True)
        unrecorded_ran = unrecorded.run(task_path)
    assert ran.reward == 1.0 and ran.receipts == () and ran.report_agent_record_ids == ()
    assert ran.failed_calls == 2
    assert ran.error == "2 model calls failed; the first answered 401: invalid service token"
    assert rollout_line(ran)["failed_calls"] == 2
    assert unrecorded_ran.turns == () and unrecorded_ran.failed_calls == 2
    assert unrecorded_ran.error.startswith("2 model calls failed; the first answered 401")


@pytest.mark.parametrize("ending", ["complete", "error", "cut", "abort"])
def test_a_streamed_call_that_ends_before_its_last_chunk_is_a_failed_call(tmp_path: Path, ending: str) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    with contextlib.closing(StandInReef(chat_stream=STREAMS["/v1/chat/completions", ending])) as reef:
        recorded = runner(reef, tmp_path, StandInLab({"reward": 1.0})).run(task_path)
        unrecorded = runner(reef, tmp_path, StandInLab({"reward": 1.0}), is_reporting=False, is_unrecorded=True).run(
            task_path
        )
    if ending == "complete":
        assert (recorded.receipts, recorded.failed_calls, recorded.error) == (("rec-1", "rec-2"), 0, "")
        assert len(unrecorded.turns) == 2 and unrecorded.failed_calls == 0
        assert unrecorded.model_calls_answered == (True, True) and unrecorded.aborted_calls == 0
        return
    ending_text = "the engine aborted it" if ending == "abort" else "ended without a complete answer"
    failure = f"2 model calls failed; the first answered 200 and {ending_text}"
    assert (recorded.receipts, recorded.failed_calls, recorded.error) == ((), 2, failure)
    assert recorded.report_agent_record_ids == () and reef.reports == []
    assert (unrecorded.turns, unrecorded.failed_calls, unrecorded.error) == ((), 2, failure)
    assert unrecorded.model_call_statuses == (200, 200) and unrecorded.model_calls_answered == (False, False)
    assert unrecorded.aborted_calls == (2 if ending == "abort" else 0)


ERROR = {"type": "api_error", "message": "the engine stopped"}
CHAT_ANSWER = {"object": "chat.completion", "choices": [{"index": 0, "message": {}, "finish_reason": "stop"}]}
MESSAGE_ANSWER = {"type": "message", "role": "assistant", "content": [], "stop_reason": "end_turn"}
RESPONSE_ANSWER = {"object": "response", "status": "completed", "error": None, "output": []}


@pytest.mark.parametrize(
    ("response", "streamed", "answered"),
    [
        # The answer that a stream folds into when an error event follows its terminal event (StreamFold).
        ({**CHAT_ANSWER, "error": ERROR}, True, False),
        ({**MESSAGE_ANSWER, "error": ERROR}, True, False),
        ({**RESPONSE_ANSWER, "error": ERROR}, True, False),
        # A buffered 200 body keeps the rule of its terminal field.
        ({**CHAT_ANSWER, "error": ERROR}, False, True),
        ({**MESSAGE_ANSWER, "error": ERROR}, False, True),
        ({**RESPONSE_ANSWER, "error": ERROR}, False, True),
        # A Responses body names no error with null.
        (RESPONSE_ANSWER, True, True),
        # Engine aborts: vLLM and SGLang finish a chat choice with abort; Reef's message names it in meta_info.
        ({"choices": [{"index": 0, "message": {}, "finish_reason": "abort"}]}, True, False),
        ({"choices": [{"index": 0, "message": {}, "finish_reason": "abort"}]}, False, False),
        ({**MESSAGE_ANSWER, "meta_info": {"finish_reason": "abort"}}, True, False),
        ({**RESPONSE_ANSWER, "status": "cancelled"}, True, False),
        # A choice that an engine error finished.
        ({"choices": [{"index": 0, "message": {}, "finish_reason": "error"}]}, False, False),
        ({"choices": [{"index": 0, "message": {}, "finish_reason": "error"}]}, True, False),
    ],
)
def test_call_answered_refuses_a_stream_error_an_abort_and_an_error_finish(
    response: dict[str, object], streamed: bool, answered: bool
) -> None:
    assert call_answered(200, response, streamed=streamed) is answered


@pytest.mark.parametrize(
    ("response", "aborted"),
    [
        ({"choices": [{"index": 0, "message": {}, "finish_reason": "abort"}]}, True),
        ({**MESSAGE_ANSWER, "meta_info": {"finish_reason": "abort"}}, True),
        # vLLM ends an aborted OpenAI response with the status cancelled.
        ({**RESPONSE_ANSWER, "status": "cancelled"}, True),
        ({**RESPONSE_ANSWER, "status": "failed"}, False),
        (CHAT_ANSWER, False),
    ],
)
def test_a_call_is_aborted_when_its_response_names_an_engine_abort(response: dict[str, object], aborted: bool) -> None:
    assert call_aborted(response) is aborted


def test_a_chat_stream_with_an_error_event_after_its_last_chunk_is_not_answered() -> None:
    complete = STREAMS["/v1/chat/completions", "complete"]
    stream = complete[: complete.rindex(b"data: ")] + events(("error", {"error": ERROR}))

    assert not call_answered(200, folded(stream), streamed=True)


def test_an_agent_that_ends_before_its_first_call_is_named_with_its_exit_code_and_output(tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "command.json").write_text(json.dumps({"exit_code": 137, "stdout": "", "stderr": "Killed\n"}))
    with contextlib.closing(StandInReef()) as reef:
        ended = runner(reef, tmp_path, StandInLab({"reward": 0.0}, turns=0, trial_uri=trial.as_uri())).run(task_path)
        # A trial that left no command file keeps the error it had: none.
        silent = runner(reef, tmp_path, StandInLab({"reward": 0.0}, turns=0, trial_uri=tmp_path.as_uri())).run(
            task_path
        )
    assert ended.error == "the agent made no model call: its command exited 137: Killed"
    assert silent.error == ""


def test_a_runner_without_a_model_gives_the_agent_as_it_is_and_needs_no_model_call(tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    fields = {"reef_url": None, "model": None, "scenario": "guess", "work_dir": tmp_path / "work"}
    oracle = {"name": "oracle", "kwargs": {}}
    for error in ("", "the sandbox did not start"):
        lab = StandInLab({} if error else {"reward": 1.0}, error=error, turns=0)
        tasks = TaskRolloutRunner(**fields, agent=oracle, is_reporting=False, is_unrecorded=True, lab=lab)
        [rollout] = tasks.run_rollouts([RolloutRequest(PolicyHarness("oracle"), None, str(task_path))])
        assert lab.calls[0]["agent"] == oracle
        assert (rollout.reward, rollout.error, rollout.failed_calls) == (None if error else 1.0, error, 0)
        assert rollout.is_infrastructure_failure is bool(error)
    with pytest.raises(TaskRolloutError, match="without a model is unrecorded"):
        TaskRolloutRunner(**fields, agent=oracle)
    with pytest.raises(TaskRolloutError, match="model must be a non-empty string"):
        TaskRolloutRunner(**{**fields, "reef_url": "http://127.0.0.1:9"}, agent=oracle)


class ObservedCalls(CaptureObserver):
    def __init__(self) -> None:
        self.turns: list[CapturedTurn] = []

    def call_captured(self, turn: CapturedTurn) -> None:
        self.turns.append(turn)


def test_a_capture_observer_gets_every_call_as_it_lands_failed_calls_with_their_error_body(tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    answered, refused = ObservedCalls(), ObservedCalls()
    with contextlib.closing(StandInReef()) as reef:
        runner(reef, tmp_path, StandInLab({"reward": 1.0}), capture_observer=answered).run(task_path)
    with contextlib.closing(StandInReef(refuse_inference=True)) as reef:
        runner(reef, tmp_path, StandInLab({"reward": 1.0}), capture_observer=refused).run(task_path)
    assert [(turn.status, turn.request["messages"][0]["content"]) for turn in answered.turns] == [
        (200, "turn 0"),
        (200, "turn 1"),
    ]
    assert [(turn.status, turn.response) for turn in refused.turns] == [
        (401, {"error": {"message": "invalid service token"}})
    ] * 2


def test_an_unrecorded_rollout_without_turns_keeps_no_call_body_and_its_observer_gets_them_all(
    tmp_path: Path,
) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    observed, refused_observed = ObservedCalls(), ObservedCalls()
    with contextlib.closing(StandInReef()) as reef:
        ran = runner(
            reef,
            tmp_path,
            StandInLab({"reward": 1.0}),
            is_reporting=False,
            is_unrecorded=True,
            keeps_turns=False,
            capture_observer=observed,
        ).run(task_path)
    with contextlib.closing(StandInReef(refuse_inference=True)) as reef:
        refused_ran = runner(
            reef,
            tmp_path,
            StandInLab({"reward": 0.0}),
            is_reporting=False,
            is_unrecorded=True,
            keeps_turns=False,
            capture_observer=refused_observed,
        ).run(task_path)
    assert (ran.reward, ran.error, ran.failed_calls, ran.turns) == (1.0, "", 0, ())
    assert [turn.request["messages"][0]["content"] for turn in observed.turns] == ["turn 0", "turn 1"]
    # A refused call keeps its error body, which names the failure.
    assert refused_ran.failed_calls == 2 and refused_ran.turns == ()
    assert refused_ran.error.startswith("2 model calls failed; the first answered 401")
    assert len(refused_observed.turns) == 2


def test_a_store_without_bodies_keeps_an_error_body_and_gives_the_observer_the_whole_call() -> None:
    observed = ObservedCalls()
    store = TaggedStore({"task": "t1"}, observed, keeps_bodies=False)
    complete = {"choices": [{"message": {"content": "ls"}, "finish_reason": "stop"}]}
    answered = CapturedTurn("s", "/v1/chat/completions", 200, {"messages": ["long"]}, complete, None, False, 1.0)
    refused = CapturedTurn("s", "/v1/chat/completions", 401, {"messages": ["long"]}, {"error": "no"}, None, False, 1.0)
    # A stream that ended before its last chunk answered 200 but is a failed call: its body stays.
    partial = {"choices": [{"message": {"content": "l"}, "finish_reason": None}]}
    cut = CapturedTurn("s", "/v1/chat/completions", 200, {"messages": ["long"]}, partial, None, True, 1.0)
    for turn in (answered, refused, cut):
        store.add(turn)
    assert [(turn["request"], turn["response"]) for turn in store.snapshot()] == [
        (None, None),
        (None, {"error": "no"}),
        (None, partial),
    ]
    assert [
        (turn["status"], turn["request"], turn["response"], turn["tags"], turn["answered"]) for turn in store.drain()
    ] == [
        (200, None, None, {"task": "t1"}, True),
        (401, None, {"error": "no"}, {"task": "t1"}, False),
        (200, None, partial, {"task": "t1"}, False),
    ]
    assert observed.turns == [answered, refused, cut]
    assert store.snapshot() == []


def test_a_drained_capture_holds_the_bodies_of_its_call_and_no_copy_of_them() -> None:
    store = TaggedStore({"task": "t1"})
    call = CapturedTurn("s", "/v1/chat/completions", 200, {"messages": ["long"]}, {"choices": []}, "r", False, 1.0)
    store.add(call)
    [drained] = store.drain()
    assert drained == {**asdict(call), "tags": {"task": "t1"}, "answered": False}
    assert drained["request"] is call.request and drained["response"] is call.response


def test_an_agent_inside_the_container_gets_a_reachable_proxy_address(reef: StandInReef, tmp_path: Path) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    lab = StandInLab({"reward": 1.0})
    ran = runner(reef, tmp_path, lab, agent_host="localhost").run(task_path)
    assert ran.report_agent_record_ids != () and ran.receipts == ("rec-1", "rec-2")
    assert lab.calls[0]["agent"]["kwargs"]["api_base"].startswith("http://localhost:")


def test_a_report_that_does_not_reach_reef_is_the_rollouts_error(
    reef: StandInReef, tmp_path: Path, monkeypatch
) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    running = runner(reef, tmp_path, StandInLab({"reward": 1.0}))

    def refused(*args: object, **kwargs: object) -> dict[str, object]:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(running.client, "report", refused)
    ran = running.run(task_path)
    assert ran.report_agent_record_ids == () and "the report for t1 did not reach" in ran.error


# ------------------------------------------------------------------------------------------------ the command


def test_main_runs_one_side_of_a_manifest_and_prints_a_line_per_task(
    reef: StandInReef, tmp_path: Path, capsys, monkeypatch
) -> None:
    root = tmp_path / "tasks"
    for name, record in (("t1", "r1"), ("t2", "r2"), ("t3", "r3"), ("t4", "r4")):
        written_task(root, name, record)
    split = TaskSplit(train=("t1", "t3"), eval=("t2", "t4"), seed=3, eval_fraction=0.5)
    manifest = tmp_path / "manifest.json"
    write_split_manifest(manifest, split)
    train_names = list(read_split_manifest(manifest).train)
    monkeypatch.setenv("REEF_TOKEN", "env-token")
    lab = StandInLab({"reward": 1.0})
    arguments = ["--manifest", str(manifest), "--tasks-root", str(root), "--side", "train", "--label", "arm=plain"]
    status = main([*arguments, *command_options(reef, tmp_path / "work")], lab=lab)
    assert status == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["task"] for line in lines] == train_names and len(train_names) == 2
    assert all(line["reward"] == 1.0 and line["receipts"] == 2 and len(line["reports"]) == 1 for line in lines)
    assert reef.inferences[0]["headers"]["authorization"] == "Bearer env-token"
    assert reef.reports[0]["body"]["metadata"]["rollout"]["labels"] == {"arm": "plain"}
    assert [call["task_path"] for call in lab.calls] == [root / name for name in train_names]


def test_main_returns_one_when_a_task_was_not_reported(reef: StandInReef, tmp_path: Path, capsys) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    status = main([str(task_path), *command_options(reef, tmp_path / "w")], lab=StandInLab({}, error="no verifier"))
    assert status == 1
    line = json.loads(capsys.readouterr().out.strip())
    assert line == {
        "task": "t1",
        "reward": None,
        "receipts": 2,
        "failed_calls": 0,
        "reports": [],
        "error": "no verifier",
    }


def test_main_prints_each_line_as_it_finishes_and_keeps_going_after_a_refused_report(tmp_path: Path, capsys) -> None:
    tasks = [str(written_task(tmp_path / "tasks", name)) for name in ("t1", "t2")]
    lab = StandInLab({"reward": 1.0})
    with contextlib.closing(StandInReef(refuse_reports=True)) as reef:
        status = main([*tasks, *command_options(reef, tmp_path / "w")], lab=lab)
    assert status == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["task"] for line in lines] == ["t1", "t2"] and len(lab.calls) == 2
    assert all(line["error"].startswith("the report for t") for line in lines)


def test_main_checks_every_task_directory_before_the_first_rollout(reef: StandInReef, tmp_path: Path, capsys) -> None:
    task_path = written_task(tmp_path / "tasks", "t1")
    lab = StandInLab({"reward": 1.0})
    with pytest.raises(SystemExit):
        main(
            [str(task_path), str(tmp_path / "nope"), "--reef-url", reef.url, "--scenario", "s", "--model", "m"],
            lab=lab,
        )
    assert lab.calls == [] and "not a Harbor task directory" in capsys.readouterr().err


def test_main_refuses_a_manifest_beside_task_directories(reef: StandInReef, tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--manifest", str(tmp_path / "m.json"), *command_options(reef, tmp_path / "w")])
    assert "--manifest goes with --tasks-root and no task directories" in capsys.readouterr().err


def test_a_rollout_that_could_not_run_fails_and_one_without_a_reward_scores_zero(
    reef: StandInReef, tmp_path: Path
) -> None:
    scorer = runner(reef, tmp_path, StandInLab({}))
    assert scorer.rollout_score(rollout(None, "the sandbox is gone")) == RolloutScore.failed()
    assert scorer.rollout_score(rollout(None)) == RolloutScore.scored(0.0)
    assert scorer.rollout_score(rollout(0.5, "a late error")) == RolloutScore.scored(0.5)
    with pytest.raises(TaskRolloutError, match="concurrency"):
        runner(reef, tmp_path, StandInLab({}), concurrency=0)


def test_run_rollouts_refuses_a_harness_a_model_or_a_record_dir_it_cannot_use(
    reef: StandInReef, tmp_path: Path
) -> None:
    task = str(written_task(tmp_path / "tasks", "t1"))
    lab = StandInLab({"reward": 1.0})
    running = runner(reef, tmp_path, lab, model_adapter="tinker://start/sampler")
    assert running.policy_model.kind == "model_adapter" and running.harness.kind == "harness"
    refused = (
        (
            RolloutRequest(PolicyHarness(running.agent_name, {"AGENTS.md": "hint"}), running.policy_model, task),
            "agent",
        ),
        (RolloutRequest(running.harness, PolicyModel(running.model), task), "serves"),
        (RolloutRequest(running.harness, running.policy_model, task, tmp_path / "keep"), "work_dir"),
    )
    for request, message in refused:
        with pytest.raises(ValueError, match=message):
            running.run_rollouts([RolloutRequest(running.harness, running.policy_model, task), request])
    assert lab.calls == [], "a refused request runs no rollout"


def test_run_rollouts_async_respects_larger_external_semaphore(
    reef: StandInReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    task = str(written_task(tmp_path / "tasks", "t1"))
    lab = StandInLab({"reward": 1.0})
    running = runner(reef, tmp_path, lab, concurrency=1)
    req = RolloutRequest(running.harness, running.policy_model, task)
    active = 0
    peak = 0
    both_started = asyncio.Event()

    async def fake_run_async(task_path: Path, *, inference_url: str | None = None) -> TaskRollout:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=60.0)
        active -= 1
        return TaskRollout(
            task_path=task_path,
            name=task_path.name,
            rollout_id="r",
            reward=1.0,
            rewards={"reward": 1.0},
            error=None,
            receipts=(),
            failed_calls=0,
            report_agent_record_ids=(),
            trial_uri=None,
        )

    monkeypatch.setattr(running, "run_async", fake_run_async)

    async def run() -> None:
        results = await running.run_rollouts_async([req, req], asyncio.Semaphore(2))
        assert len(results) == 2
        assert peak == 2

    asyncio.run(run())


def test_cached_task_identity_reuses_result_until_task_toml_changes(tmp_path: Path, monkeypatch) -> None:
    import reef.harness.harbor.rollouts as rollouts_module

    task_dir = tmp_path / "sample-task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    runner = TaskRolloutRunner(
        reef_url="http://127.0.0.1:1",
        scenario="math",
        model="model",
        work_dir=tmp_path / "work",
        agent={"name": "terminus-2"},
        lab=StandInLab({}),
    )
    calls = 0
    digest = {"digest": "d"}

    def fake_identity(path: Path) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"name": path.name, "path": str(path), **digest}

    monkeypatch.setattr(rollouts_module, "task_identity", fake_identity)
    assert runner.cached_task_identity(task_dir) == runner.cached_task_identity(task_dir)
    assert calls == 1

    # Symlink alias keeps a separate cache entry and requested path name.
    alias = tmp_path / "alias-task"
    alias.symlink_to(task_dir)
    assert runner.cached_task_identity(alias) == {"name": "alias-task", "path": str(alias), "digest": "d"}
    assert calls == 2

    # Editing another file in the task directory invalidates the cached identity.
    (task_dir / "instruction.md").write_text("updated prompt\n", encoding="utf-8")
    runner.cached_task_identity(task_dir)
    assert calls == 3

    # Adding and removing an empty subdirectory each invalidate the cached identity.
    empty_dir = task_dir / "empty"
    empty_dir.mkdir()
    runner.cached_task_identity(task_dir)
    assert calls == 4
    empty_dir.rmdir()
    runner.cached_task_identity(task_dir)
    assert calls == 5

    # A read that failed gives no digest. The next report reads again, although the directory stays as it is.
    (task_dir / "instruction.md").write_text("a prompt of another length\n", encoding="utf-8")
    digest.clear()
    assert "digest" not in runner.cached_task_identity(task_dir)
    digest["digest"] = "d"
    assert runner.cached_task_identity(task_dir)["digest"] == "d"
    assert calls == 7


def test_concurrent_rollouts_share_one_capture_proxy_port_with_isolated_receipts(
    reef: StandInReef, tmp_path: Path
) -> None:
    from urllib.parse import urlparse

    paths = [written_task(tmp_path / "tasks", name) for name in ("t1", "t2", "t3")]
    lab = StandInLab({"reward": 1.0})
    running = runner(reef, tmp_path, lab, concurrency=3)
    rollouts = running.run_rollouts(
        [RolloutRequest(running.harness, running.policy_model, str(path)) for path in paths]
    )
    api_bases = [call["agent"]["kwargs"]["api_base"] for call in lab.calls]
    assert len({urlparse(url).port for url in api_bases}) == 1
    assert len({urlparse(url).path for url in api_bases}) == 3
    assert [rollout.name for rollout in rollouts] == ["t1", "t2", "t3"]
    assert len({rollout.rollout_id for rollout in rollouts}) == 3 and len(reef.reports) == 3
    assert all(rollout.report_agent_record_ids for rollout in rollouts)
    # Each rollout has the receipts of its own calls, and no other rollout has them.
    assert sorted(receipt for rollout in rollouts for receipt in rollout.receipts) == [f"rec-{n}" for n in range(1, 7)]
    assert running.shared_proxy is None


class CleaningLab(TemplateLab):
    """A ``TemplateLab`` whose first trial raises, and whose later trials run until they are cancelled and then take a
    moment to stop their sandbox. ``stopping`` is set when such a stop begins; ``stopped`` counts the ones that ended.
    """

    def __init__(self) -> None:
        super().__init__()
        self.trials = 0
        self.started = asyncio.Event()
        self.stopping = asyncio.Event()
        self.release = asyncio.Event()
        self.stopped = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.trials += 1
        if self.trials == 1:
            await self.started.wait()
            raise RuntimeError("the lab is gone")
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.stopping.set()
            await self.release.wait()
            self.stopped += 1


def batch_of(run: TaskRolloutRunner, tmp_path: Path, count: int) -> list[RolloutRequest]:
    """``count`` requests for one new task."""
    task_path = tmp_path / "batch-task"
    task_path.mkdir()
    (task_path / "task.toml").write_text("")
    return [RolloutRequest(run.harness, run.policy_model, str(task_path))] * count


def test_a_failed_trial_starts_no_queued_trials(tmp_path, monkeypatch):
    started = []

    async def fail(task_path):
        started.append(task_path)
        await asyncio.sleep(0)
        raise RuntimeError("the lab is gone")

    run = TaskRolloutRunner(
        scenario="s", model=None, reef_url=None, work_dir=tmp_path, is_unrecorded=True, is_reporting=False
    )
    monkeypatch.setattr(run, "run_async", fail)
    with pytest.raises(RuntimeError, match="the lab is gone"):
        asyncio.run(run.run_rollouts_async(batch_of(run, tmp_path, 8), asyncio.BoundedSemaphore(1)))
    assert started == [tmp_path / "batch-task"]


@pytest.mark.parametrize("blocked_on", ["slot", "build", "retry"])
def test_waking_a_waiter_as_the_batch_is_cancelled_starts_no_trial(tmp_path, blocked_on):
    waiting = asyncio.Event()
    built = asyncio.Event()

    class Slots(asyncio.BoundedSemaphore):
        async def acquire(self):
            if self.locked():
                waiting.set()
            return await super().acquire()

    class Lab(StandInLab):
        async def build_environment(self, task_path, *, overrides):
            self.builds.append({"task": task_path})
            waiting.set()
            await built.wait()
            return "transient" if blocked_on == "retry" else ""

    lab = Lab({"reward": 1}, turns=0)
    run = TaskRolloutRunner(
        scenario="s",
        model=None,
        reef_url=None,
        work_dir=tmp_path,
        is_unrecorded=True,
        is_reporting=False,
        environment="docker" if blocked_on == "slot" else "e2b",
        lab=lab,
    )

    async def cancel():
        slots = Slots(1)
        if blocked_on == "slot":
            await slots.acquire()
        batch = asyncio.create_task(run.run_rollouts_async(batch_of(run, tmp_path, 2), slots, admit_next=lambda: True))
        await asyncio.wait_for(waiting.wait(), timeout=10)
        if blocked_on == "slot":
            slots.release()
        else:
            built.set()
        batch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await batch
        assert not slots.locked()

    asyncio.run(cancel())
    assert lab.calls == []
    assert len(lab.builds) == (0 if blocked_on == "slot" else 1)


def test_a_batch_that_closes_admission_has_bounded_waiters_and_releases_the_slot(tmp_path):
    class Slots(asyncio.BoundedSemaphore):
        acquisitions = 0

        async def acquire(self):
            self.acquisitions += 1
            return await super().acquire()

    run = TaskRolloutRunner(
        scenario="s",
        model=None,
        reef_url=None,
        work_dir=tmp_path,
        is_unrecorded=True,
        is_reporting=False,
        lab=StandInLab({"reward": 1}, turns=0),
    )
    slots = Slots(1)
    batch = batch_of(run, tmp_path, 1000)
    result = asyncio.run(run.run_rollouts_async(batch, slots, group_size=2, admit_next=lambda: False))
    assert [row.reward for row in result] == [1, 1]
    assert not slots.locked()
    assert slots.acquisitions == 3  # The admitted group and the first request of the refused group.


def test_a_failed_batch_waits_until_its_other_rollouts_stopped_also_when_it_is_cancelled(reef, tmp_path) -> None:
    async def fail(is_cancelled: bool, work_dir: Path) -> int:
        lab = CleaningLab()
        run = runner(reef, work_dir, lab)
        batch = asyncio.ensure_future(run.run_rollouts_async(batch_of(run, work_dir, 2), asyncio.Semaphore(2)))
        await asyncio.wait_for(lab.stopping.wait(), timeout=WAIT_SECONDS)
        if is_cancelled:
            # Deliver two distinct cancellations while the sibling is still in its cleanup.
            batch.cancel()
            await asyncio.sleep(0)
            batch.cancel()
            await asyncio.sleep(0)
        lab.release.set()
        with pytest.raises(asyncio.CancelledError if is_cancelled else RuntimeError):
            await batch
        return lab.stopped

    for is_cancelled in (False, True):
        work_dir = tmp_path / str(is_cancelled)
        work_dir.mkdir()
        assert asyncio.run(fail(is_cancelled, work_dir)) == 1


class SlowStopLab(TemplateLab):
    """A ``TemplateLab`` whose trials run until they are cancelled, and then take 20 ms times their number to stop
    their sandbox. ``started`` is set once the second trial runs; ``stopped`` counts the stops that ended."""

    def __init__(self) -> None:
        super().__init__()
        self.trials = 0
        self.started = asyncio.Event()
        self.stopped = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.trials += 1
        number = self.trials
        if number == 2:
            self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.02 * number)
            self.stopped += 1
        return RolloutRow(rewards={"reward": 1.0})


def test_a_cancelled_batch_lets_each_rollout_end_the_stop_of_its_sandbox(reef, tmp_path) -> None:
    # The cancel reaches each rollout once. The first rollout that stops ends the wait of the batch, and a second
    # cancel of the slower rollout would cut the stop of its sandbox.
    async def cancel() -> int:
        lab = SlowStopLab()
        run = runner(reef, tmp_path, lab)
        batch = asyncio.ensure_future(run.run_rollouts_async(batch_of(run, tmp_path, 2), asyncio.Semaphore(2)))
        await lab.started.wait()
        batch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await batch
        return lab.stopped

    assert asyncio.run(cancel()) == 2


class StoppingBuildLab(TemplateLab):
    """A ``TemplateLab`` whose environment build runs until it is cancelled and then takes a moment to stop its
    sandbox, and whose trials raise once that build runs. ``build_stopped`` tells whether that stop ended."""

    def __init__(self) -> None:
        super().__init__()
        self.build_started = asyncio.Event()
        self.build_stopped = False

    async def build_environment(self, task_path, *, overrides) -> str:
        self.build_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.05)
            self.build_stopped = True
        return ""

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        await self.build_started.wait()
        raise RuntimeError("the lab is gone")


def test_a_failed_batch_waits_until_its_environment_builds_stopped(reef, tmp_path) -> None:
    lab = StoppingBuildLab()
    run = runner(reef, tmp_path, lab, environment="e2b")
    # Two rollouts of one task wait for one build of its environment; the rollout of the other task fails meanwhile.
    built = batch_of(run, tmp_path, 2)
    other = tmp_path / "other-task"
    other.mkdir()
    (other / "task.toml").write_text("")

    async def batch() -> bool:
        with pytest.raises(RuntimeError, match="the lab is gone"):
            await run.run_rollouts_async([*built, replace(built[0], task=str(other))], asyncio.Semaphore(2))
        return lab.build_stopped

    assert asyncio.run(batch())


def test_a_batch_whose_capture_proxy_does_not_start_builds_no_environment(reef, tmp_path, monkeypatch) -> None:
    @contextlib.contextmanager
    def no_proxy(self):
        raise OSError("no free port")
        yield

    monkeypatch.setattr(TaskRolloutRunner, "shared_capture_proxy", no_proxy)
    lab = TemplateLab()
    run = runner(reef, tmp_path, lab, environment="e2b")

    async def batch() -> None:
        with pytest.raises(OSError, match="no free port"):
            await run.run_rollouts_async(batch_of(run, tmp_path, 2), asyncio.Semaphore(2))
        await asyncio.sleep(0.05)

    asyncio.run(batch())
    assert lab.template_builds == [] and lab.builds == []
