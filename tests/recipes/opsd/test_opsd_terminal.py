"""The OPSD terminal example: what Reef makes of a whole attempt at a task, and the driver's own steps, without a
GPU and without Docker."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from tests.support.config_helpers import offline_pipeline

from reef.testing import OfflinePipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
TERMINAL = REPO_ROOT / "recipes" / "opsd" / "examples" / "terminal"
# mini-swe-agent's first user message: the task, then the agent's own instructions.
AGENT_RULES = "You can execute bash commands and edit files to implement the necessary changes.\n\n## Rules"
TASK = "Please solve this issue: make the build pass."
HINT = "Read the compiler's first error before you change a file."
TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}]


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> OfflinePipeline:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    return offline_pipeline(TERMINAL / "serve.yaml")


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The example's ``run`` module, imported as the script runs: from its own directory."""
    pytest.importorskip("reef_client")
    pytest.importorskip("harbor")
    monkeypatch.syspath_prepend(str(TERMINAL))
    monkeypatch.delitem(sys.modules, "run", raising=False)
    module = importlib.import_module("run")
    # The name leaves the process with the test, so no other test imports this directory's module.
    monkeypatch.setitem(sys.modules, "run", module)
    return module


def tool_call_reply(call_id: str, command: str) -> dict:
    """A chat completion whose assistant message thinks, speaks and calls the bash tool once."""
    message = {
        "role": "assistant",
        "content": f"I run {command}.",
        "reasoning_content": f"The next command is {command}.",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "bash", "arguments": f'{{"command": "{command}"}}'},
            }
        ],
    }
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


def reported_attempt(pipeline: OfflinePipeline, score: float, task: str = TASK) -> None:
    """One attempt of two calls: the second request holds the first, its reply and the command's result."""
    first = [
        {"role": "system", "content": "You are a helpful assistant that can interact with a computer."},
        {"role": "user", "content": f"{task}\n\n{AGENT_RULES}"},
    ]
    first_reply = tool_call_reply("call_1", "make")
    pipeline.call(first, response=first_reply, tools=TOOLS)
    second = [
        *first,
        first_reply["choices"][0]["message"],
        {"role": "tool", "tool_call_id": "call_1", "content": "main.c:3: error: missing ';'"},
    ]
    receipt = pipeline.call(second, response=tool_call_reply("call_2", "echo done"), tools=TOOLS)
    # The report references the last call only, as run.py does.
    pipeline.report([receipt], score=score, metadata={"teacher_context": HINT})


def stored_samples(pipeline: OfflinePipeline) -> list:
    """The samples that the recipe made of the reports so far. In ``manual`` training mode none of them waits for
    an automatic job, so the test reads them from the store, as a training request does."""
    assert pipeline.samples() == ()
    return [stored.sample for stored in pipeline.pipeline.store.page(after_sequence=0, limit=100)]


@pytest.mark.unit
def test_a_whole_attempt_is_one_sample_and_the_hint_follows_the_task(pipeline) -> None:
    reported_attempt(pipeline, score=0.0)
    reported_attempt(pipeline, score=1.0, task="Please solve this issue: make the tests pass.")
    failed, solved = stored_samples(pipeline)

    for sample in (failed, solved):
        # Both replies of the attempt train, each with its thinking.
        agent_steps = [step for step in sample.trajectory["steps"] if step["source"] == "agent"]
        assert [step["reasoning_content"] for step in agent_steps] == [
            "The next command is make.",
            "The next command is echo done.",
        ]
    # The failed attempt: the teacher reads the task, then the hint, then the agent's own instructions.
    teacher_message = failed.metadata["teacher"]["messages"][1]["content"]
    assert teacher_message.startswith(f"{TASK}\n\n=== Reference notes (private) ===\n{HINT}\n")
    assert teacher_message.endswith(f"these were your own considerations.\n\n{AGENT_RULES}")
    assert failed.metadata["teacher"]["tools"] == TOOLS
    assert failed.training["distill_sample_weight"] == 1.0
    # The solved attempt: the weights of the start score the student's own sequence.
    assert solved.metadata["teacher"]["messages"] is None
    assert solved.training["distill_sample_weight"] == 0.1


@pytest.mark.unit
def test_reports_start_no_job_by_themselves(pipeline) -> None:
    for index in range(40):
        reported_attempt(pipeline, score=float(index % 2), task=f"Please solve this issue: fix bug {index}.")
    # run.py asks for each job and names its samples: 16 failed and 16 solved attempts.
    assert pipeline.next_job() is None


@pytest.mark.unit
def test_the_tasks_come_in_a_new_order_for_each_pass(driver) -> None:
    names = [f"task-{index}" for index in range(6)]
    cycle = driver.task_cycle(names, seed=3)
    first, second = [next(cycle) for _ in names], [next(cycle) for _ in names]
    assert sorted(first) == sorted(second) == names
    assert first != second
    again = driver.task_cycle(names, seed=3)
    assert [next(again) for _ in names] == first


@pytest.mark.unit
def test_the_score_names_the_kind_of_an_attempt(driver) -> None:
    def rollout(reward, receipts):
        return SimpleNamespace(reward=reward, receipts=receipts)

    assert driver.attempt_kind(rollout(1.0, ["r1"]), threshold=1.0) == "solved"
    assert driver.attempt_kind(rollout(0.5, ["r1"]), threshold=1.0) == "failed"
    # An attempt without a score, or without a recorded call, trains nothing.
    assert driver.attempt_kind(rollout(None, ["r1"]), threshold=1.0) == "unscored"
    assert driver.attempt_kind(rollout(1.0, []), threshold=1.0) == "unscored"


class StepClient:
    """Reef as ``train_step`` sees it: the stored samples, the commits, and the training requests."""

    def __init__(self, stored: list[str], earlier_commits: int = 1, page_size: int = 100) -> None:
        self.stored = stored
        self.page_size = page_size
        self.commits: list[dict] = [
            {"commit_number": number + 1, "operation": "mount", "activated": True, "metrics": {}}
            for number in range(earlier_commits)
        ]
        self.requests: list[dict] = []

    def get(self, path: str) -> dict:
        if "/samples" in path:
            return {"samples": [{"sample_id": sample_id} for sample_id in self.stored], "next": None}
        if "/commits?" in path:
            # As Reef: the commits above a number, a page at a time.
            after = int(path.split("after_commit_number=")[1].split("&")[0])
            above = [commit for commit in self.commits if commit["commit_number"] > after]
            page = above[: self.page_size]
            more = len(above) > self.page_size
            return {"commits": page, "next_after_commit_number": page[-1]["commit_number"] if more else None}
        return {"state": "ready"}

    def post(self, path: str, scenario: str, body: dict) -> dict:
        self.requests.append({"path": path, "scenario": scenario, **body})
        # The job's commits: it starts, its version serves, and it ends with the count of trained samples.
        events = (
            ("submitted", False, {}),
            ("checkpoint", True, {"train/loss": 0.5}),
            ("finished", False, {"samples": 2}),
        )
        for event, activated, metrics in events:
            self.commits.append(
                {
                    "commit_number": len(self.commits) + 1,
                    "operation": "training",
                    "activated": activated,
                    "metrics": {**metrics, "training_job": {"event": event}},
                }
            )
        return {}


@pytest.mark.unit
def test_a_step_trains_the_stored_samples_of_its_attempts_and_waits_for_the_new_version(driver) -> None:
    client = StepClient(stored=["s.a:0", "s.b:0", "s.other:0"])

    commit = driver.train_step(client, "s", step=4, sample_ids=["s.a:0", "s.b:0"], timeout_s=600)

    assert client.requests == [
        {
            "path": "/reef/train",
            "scenario": "s",
            "text": "OPSD step 4",
            "session": "opsd-terminal",
            "artifact_id": "",
            "samples": ["s.a:0", "s.b:0"],
        }
    ]
    assert (commit["commit_number"], commit["metrics"]["train/loss"]) == (3, 0.5)
    assert (commit["requested_samples"], commit["trained_samples"]) == (2, 2)


class RefusingClient(StepClient):
    """Reef that refuses each training request: it commits the reason and starts no job."""

    def post(self, path: str, scenario: str, body: dict) -> dict:
        self.requests.append({"path": path, "scenario": scenario, **body})
        metrics = {"skipped": "request failed", "error": "ValueError: Slime refused the arguments: batch of 32"}
        self.commits.append(
            {"commit_number": len(self.commits) + 1, "operation": "training", "activated": False, "metrics": metrics}
        )
        return {}


@pytest.mark.unit
def test_a_step_ends_at_once_when_reef_refuses_its_request(driver) -> None:
    client = RefusingClient(stored=["s.a:0"])
    with pytest.raises(RuntimeError, match="step 3: Reef started no job: ValueError: Slime refused the arguments"):
        driver.train_step(client, "s", step=3, sample_ids=["s.a:0"], timeout_s=600)
    assert len(client.requests) == 1


@pytest.mark.unit
def test_a_step_sees_the_commits_of_its_job_after_the_first_page_of_commits(driver) -> None:
    client = StepClient(stored=["s.a:0", "s.b:0"], earlier_commits=7, page_size=3)

    commit = driver.train_step(client, "s", step=4, sample_ids=["s.a:0", "s.b:0"], timeout_s=600)

    assert (commit["commit_number"], commit["trained_samples"]) == (9, 2)


@pytest.mark.unit
def test_the_report_of_an_attempt_holds_the_hint_and_names_its_sample(driver) -> None:
    reports: list[tuple] = []

    class ReportClient:
        def report(self, scenario, payload, references):
            reports.append((scenario, payload, references))
            return {"agent_record_id": "report-1"}

    rollout = SimpleNamespace(
        reward=0.0,
        receipts=["call-1", "call-2"],
        name="task-a",
        task_path=Path("/tasks/task-a"),
        rollout_id="rollout-1",
        trial_uri="file:///trials/task-a",
    )

    assert driver.report_attempt(ReportClient(), "s", rollout, HINT) == "s.report-1:0"
    (scenario, payload, references) = reports[0]
    # The last call of the attempt stands for all of it, and the hint reaches Reef as teacher_context.
    assert (scenario, references, payload["score"]) == ("s", ["call-2"], 0.0)
    assert payload["metadata"]["teacher_context"] == HINT
    assert payload["metadata"]["task"]["name"] == "task-a"
