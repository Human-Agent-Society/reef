"""Shared fakes, constants, and helpers for the ``test_artifact_evaluations*`` test modules."""

from __future__ import annotations

import asyncio
import io
import json
import math
import tarfile
import threading
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode

from aiohttp.test_utils import TestClient, TestServer
from tests.support.harbor_tasks import task_for
from tests.support.polling import async_wait_for_value

from reef.artifact.artifact import Artifact
from reef.artifact.sources import DirectorySource
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.artifact_evaluations import ArtifactEvaluations
from reef.core.evaluation.policy import PolicyModel
from reef.core.serving import ServedArtifact
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE
from reef.core.work.queue import WorkItem
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.harness.harbor.agent import TreeAgent
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.tree.tree import HarnessTree
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.startup import serving_evaluation
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.items import NewItem

TOKEN = "artifact-evaluation-test-token"

AUTH = {"Authorization": f"Bearer {TOKEN}"}


class ArtifactHandler(InferenceHandler):
    """Answers every chat call, and records the artifact that it was asked to answer from."""

    def __init__(self) -> None:
        self.artifact_ids: list[str] = []
        self.models: list[str] = []

    async def inference(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.artifact_ids.append(artifact.artifact_id)
        self.models.append(payload["model"])
        return {"choices": [{"message": {"role": "assistant", "content": "ls"}, "finish_reason": "stop"}]}


class ArtifactRuntime(InferenceRuntime):
    """A runtime that answers each call from the snapshot that the call names, as a sampler for each checkpoint.

    Its engine serves every scenario under one model name, so control writes the ``served_models`` rows that the
    inference routes answer from."""

    def __init__(self, *, any_artifact: bool = True) -> None:
        super().__init__(base_url="http://runtime.invalid")
        self.handler = ArtifactHandler()
        self.served: list[str] = []
        #: The scenario of each served artifact, and each serving config that inference applied.
        self.serve_scenarios: list[str] = []
        self.applied: list[str] = []
        self.serve_configs: list[dict] = []
        self.evaluations: list[tuple[str, str] | None] = []
        self.serve_error: str | None = None
        self.any_artifact = any_artifact

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.handler

    @property
    def served_weight_kind(self):
        return "model_adapter"

    def served_model_name(self, scenario: str) -> str:
        return "base"

    @property
    def serves_any_artifact(self) -> bool:
        return self.any_artifact

    def artifact_model(self, artifact: Artifact) -> PolicyModel:
        return PolicyModel("base", f"sampler:{artifact.artifact_id}")

    def apply_serving_config(self, scenario, override):
        self.applied.append(scenario)

    def serve_artifact(self, artifact: Artifact, *, scenario: str, serving_config) -> ServedArtifact:
        self.served.append(artifact.artifact_id)
        self.serve_configs.append(dict(serving_config))
        self.evaluations.append(serving_evaluation())
        self.serve_scenarios.append(scenario)
        if self.serve_error is not None:
            raise ValueError(self.serve_error)
        return ServedArtifact(artifact.artifact_id, self.base_url, f"engine:{artifact.artifact_id}")

    def activate_checkpoint(self, artifact, *, scenario=None):
        return "load-0"

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact:
        """The test binding: the test engine answers every scenario's active artifact under ``base``."""
        return ServedArtifact(artifact_id, self.base_url, self.served_model_name(scenario))


class LoadingRuntime(ArtifactRuntime):
    """An ``ArtifactRuntime`` that answers for the artifacts that it loaded, whose loads a test holds and fails.

    A load waits while ``loads`` is not set, and then raises ``load_error``, unless that is None."""

    def __init__(self) -> None:
        super().__init__(any_artifact=False)
        self.loads = threading.Event()
        self.loads.set()
        self.load_error: Exception | None = None

    @property
    def served_artifact_capacity(self) -> int | None:
        return None

    def activate_checkpoint(self, artifact, *, scenario=None):
        assert self.loads.wait(30)
        if self.load_error is not None:
            raise self.load_error
        return super().activate_checkpoint(artifact, scenario=scenario)

    def serve_artifact(self, artifact: Artifact, *, scenario: str, serving_config) -> ServedArtifact:
        assert self.loads.wait(30)
        return super().serve_artifact(artifact, scenario=scenario, serving_config=serving_config)


def imported_weights(dispatcher: Dispatcher, root: Path, text: str) -> str:
    """Import weights that hold ``text`` into ``s``, serving nothing new, and return their artifact ID."""
    files, staged = root / "files", root / "staged"
    files.mkdir(parents=True)
    staged.mkdir()
    (files / "config.json").write_text("{}")
    (files / "model.safetensors").write_text(text)
    return dispatcher.artifacts.import_artifact(
        "s",
        DirectorySource(files, source_version="", link=False),
        "weights",
        source={"uri": files.as_uri(), "version": ""},
        directory=staged,
    ).artifact_id


class ModelCallingLab(TaskLab):
    """Calls the model once through the agent's api_base, then scores the rollout with the task's reward."""

    def __init__(self, rewards: dict[str, float], failing: frozenset[str] = frozenset()) -> None:
        self.rewards = rewards
        self.failing = failing

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        if task_path.name in self.failing:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": f"solve {task_path.name}"}]})
        request = urllib.request.Request(
            f"{agent['kwargs']['api_base']}/chat/completions",
            data=body.encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=10).read())
        return RolloutRow(rewards={"reward": self.rewards[task_path.name]})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def archive(root: Path, *names: str) -> bytes:
    """A tar.gz of one Harbor task directory for each name."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for port, name in enumerate(names, start=9000):
            tar.add(write_harbor_task(task_for(name, "record-1", port), root / str(port)), arcname=name)
    return buffer.getvalue()


def evaluating_server(dispatcher: Dispatcher, lab: TaskLab, **options: Any) -> tuple[TestServer, ArtifactEvaluations]:
    """The service and its evaluations. As in one process, the evaluation workers serve each candidate themselves;
    ``options`` go to ``ArtifactEvaluations``."""
    evaluations = assemble_evaluations(dispatcher, **options)
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.coordination.work_queue,
            LocalCandidateEndpoints(dispatcher.lifecycle.candidates, sources=options.get("sources")),
            worker_id="evaluation-test",
            lab=lab,
        )
    )
    return TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations)), evaluations


async def finished(client: TestClient, evaluation_id: str) -> dict[str, Any]:
    for _ in range(600):
        answer = await (await client.get(f"/reef/scenarios/s/evaluations/{evaluation_id}", headers=AUTH)).json()
        if answer["state"] not in ("queued", "running"):
            return answer
        await asyncio.sleep(0.05)
    raise AssertionError("the evaluation did not end")


async def created(
    client: TestClient, tmp_path: Path, *names: str, owner: str | None = None, scenario_name: str = "s"
) -> str:
    """Create ``scenario_name`` with eval tasks ``names`` in the data of ``owner`` (None: the scenario's own name),
    and return its active artifact."""
    scenario: dict[str, str] = {"name": scenario_name} if owner is None else {"name": scenario_name, "owner": owner}
    await client.post("/reef/scenarios", headers=AUTH, json=scenario)
    metadata = urlencode({"metadata": json.dumps({"scenarios": {scenario_name: "eval"}})})
    upload = await client.post(
        f"/reef/namespaces/{owner or scenario_name}/data/tasks?{metadata}",
        headers={**AUTH, "Content-Type": "application/gzip"},
        data=archive(tmp_path, *names),
    )
    assert upload.status == 201, await upload.text()
    artifacts = await (await client.get(f"/reef/scenarios/{scenario_name}/artifacts", headers=AUTH)).json()
    return next(row["artifact_id"] for row in artifacts["artifacts"] if row["active"])


async def taken(queue: WorkQueue, worker_id: str = "w", kind: str = EVALUATION_ROLLOUT_KIND) -> WorkItem:
    """The next item of ``kind`` that ``worker_id`` takes from the evaluations queue. A rollout enters the queue when
    the results thread settles its evaluation, so the take waits for it."""

    async def take() -> WorkItem | None:
        return queue.take(EVALUATIONS_QUEUE, worker_id, [kind])

    return await async_wait_for_value(take, message=f"no {kind} item entered the queue")


async def open_items(queue: WorkQueue, count: int, kind: str | None = None) -> list[WorkItem]:
    """The items of the scenario ``s`` in the evaluations queue that are not final, by ID, once there are ``count``.
    ``kind`` limits them to one kind."""

    async def read() -> list[WorkItem] | None:
        items = [item for item in queue.items(EVALUATIONS_QUEUE, scenario="s", kind=kind) if not item.final]
        return sorted(items, key=lambda item: item.id) if len(items) == count else None

    return await async_wait_for_value(read, message=f"the queue did not hold {count} items that are not final")


class JudgingLab(ModelCallingLab):
    """As ``ModelCallingLab``, and the verifier of each trial writes two judge calls, a trajectory, and four
    lines that are no call: one is no JSON, and three have a label that is no string of 1 to 200 characters."""

    def __init__(self, rewards: dict[str, float], trials: Path) -> None:
        super().__init__(rewards)
        self.trials = trials

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        judge = self.trials / key / "verifier" / "judge"
        judge.mkdir(parents=True)
        asked = [{"role": "user", "content": "rate the answer"}]
        lines = [
            {
                "request": {"model": "judge", "messages": asked},
                "response": {"choices": [{"message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]},
                "started_at": 5.0,
                "duration_s": 0.5,
                "label": "judge:quality",
            },
            {"request": {"model": "judge", "messages": asked}, "response": {"error": "busy"}, "status": 429,
             "started_at": 6.0, "duration_s": 0.1},
        ]  # fmt: skip
        refused = [{**lines[0], "label": label} for label in ("", "x" * 201, 7)]
        (judge / "calls.jsonl").write_text("\n".join([*map(json.dumps, [*lines, *refused]), "not json"]) + "\n")
        document = {"schema_version": "ATIF-v1.4", "agent": {"name": "judge"}, "steps": [{"source": "user"}]}
        (judge / "trajectory.json").write_text(json.dumps(document))
        rewards = {**row.rewards, "rule": 1.0, "judge": 0.5, "unbounded": math.inf}
        return replace(row, rewards=rewards, trial_uri=(self.trials / key).as_uri())


class OwnerTemplates(TaskTemplateBuilder):
    """A builder that finds a task's image by owner and task name, as a registry builder does: it keeps
    ``(owner, scenario, task_name)`` of each build in ``builds`` and builds nothing."""

    def __init__(self) -> None:
        self.builds: list[tuple[str | None, str, str]] = []

    async def build_for_version(
        self, owner: str | None, scenario: str, task_name: str, task_directory: Path, *, task_digest: str | None
    ) -> None:
        assert (task_directory / "task.toml").is_file()
        self.builds.append((owner, scenario, task_name))


class EnvironmentCallingLab(ModelCallingLab):
    """A ``ModelCallingLab`` that keeps the task name and the Harbor environment config of each trial in ``trials``."""

    def __init__(self, rewards: dict[str, float]) -> None:
        super().__init__(rewards)
        self.trials: list[tuple[str, Mapping[str, Any]]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.trials.append((task_path.name, overrides["environment"]))
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


class PayloadReads:
    """The ``payload`` flag of each ``items`` read of the evaluations in ``queue`` since the wrap, in ``flags``. Each
    rollout's payload repeats the evaluation's harness, so a read of all the rollouts with payloads grows with the
    harness size. The other queues do not count: a training worker of the same process can read its requests at any
    time."""

    def __init__(self, queue: Any) -> None:
        self.flags: list[bool] = []
        read = queue.items

        def items(queue_name: str, *args: Any, payload: bool = True, **kwargs: Any) -> Any:
            if queue_name == EVALUATIONS_QUEUE:
                self.flags.append(payload)
            return read(queue_name, *args, payload=payload, **kwargs)

        queue.items = items


class RolloutMeanActivation(EvaluatedActivation):
    """A deployment plugin that inherits the legacy rollout-mean rule."""


class TreeCallingLab(TaskLab):
    """Builds the agent as Harbor does, keeps what it rendered, and calls the model with the rendered binding."""

    def __init__(self, logs: Path) -> None:
        self.logs = logs
        self.rendered: dict[str, str] = {}
        self.overrides: Mapping[str, object] = {}
        self.agent: TreeAgent | None = None

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        from harbor.agents.factory import AgentFactory
        from harbor.models.trial.config import AgentConfig

        kwargs = cast(dict[str, Any], agent["kwargs"])
        self.overrides = overrides
        built = AgentFactory.create_agent_from_config(AgentConfig.model_validate(agent), self.logs)
        assert isinstance(built, TreeAgent)
        self.agent = built
        files = Path(kwargs["files_dir"])
        self.rendered = {str(path.relative_to(files)): path.read_text() for path in files.rglob("*") if path.is_file()}
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "solve"}]}).encode()
        request = urllib.request.Request(
            f"{kwargs['base_url']}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=10).read())
        return RolloutRow(rewards={"reward": 1.0})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def harness_tree(root: Path) -> str:
    """The URI of a directory that holds a harness tree for pi, whose skill holds the text of a placeholder."""
    HarnessTree({"skills/check/SKILL.md": "---\nname: check\ndescription: Check.\n---\nCall {model} once.\n"}).write(
        root
    )
    return f"file://{root}/"


def tree_item(
    dispatcher: Dispatcher,
    uri: str | None,
    *,
    kind: str = "harness",
    adapter: str | None = "pi",
    owner: str | None = None,
) -> str:
    """Store an artifact item of a harness in the data of ``owner`` (None: the owner of ``s``), and return its ID."""
    item_id = f"other/artifact:{uuid.uuid4().hex}"
    metadata = {
        "kind": "artifact",
        "origin": {"scenario": "other", "artifact_id": item_id.removeprefix("other/")},
        **({"adapter": adapter} if adapter else {}),
    }
    content = {"source_uri": uri, "kind": kind, "component": "harness"}
    owner = owner or cast(str, dispatcher.settings.scenario_owner("s"))
    dispatcher.data.require_store().create(owner, [NewItem(item_id, content, metadata)])
    return item_id


class NoCallLab(TaskLab):
    """A trial whose verifier writes a reward, though the agent reached no model: the endpoint went away."""

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        return RolloutRow(rewards={"reward": 0.0})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


async def settings_of(client: TestClient) -> dict[str, Any]:
    response = await client.get("/reef/scenarios/s/settings", headers=AUTH)
    assert response.status == 200, await response.text()
    return await response.json()


async def until(client: TestClient, done) -> list[dict[str, Any]]:
    for _ in range(200):
        listing = (await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json())["evaluations"]
        if done(listing):
            return listing
        await asyncio.sleep(0.05)
    raise AssertionError("the evaluations did not reach the expected state")
