"""The Tinker component's own rollouts: a task job's rollouts sampled on Tinker, then trained."""

from __future__ import annotations

import json
import math
import time
import urllib.request
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.errors import UpstreamStatusError
from reef.core.trajectory.atif import trajectory_reward
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.integration.tinker.sampling import SampleResult, TinkerSampler
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData, trajectories
from reef.storage.data.job_data import JobDataReader, JobDataRef
from reef.storage.data.training_job import TrainingJob
from reef.train.local_jobs import CHECKPOINTS_FILE
from reef.train.objectives import TrainingSignal
from reef.train.task_rollouts import (
    ChatEndpoint,
    RolloutSettings,
    RolloutTokens,
    TaskJobRollouts,
    TooManyRolloutsFailedError,
    run_train_tasks,
    task_rollout_settings,
)
from reef.train.tinker_backend import component as component_module
from reef.train.tinker_backend.checkpoints import TinkerCheckpoint
from reef.train.tinker_backend.client import SingleModelClients, TinkerClient
from reef.train.tinker_backend.component import ROLLOUTS_FILE, TinkerTrainingComponent
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss
from reef.train.tinker_backend.rollouts import SamplerChat
from reef.train.tinker_backend.settings import TinkerSettings
from tests.support.chat_templates import CharTemplate
from tests.support.job_data import job_data_ref

MODEL = "Qwen/Qwen3-8B"
ROLLOUT = {"rollouts_per_task": 2, "concurrency": 2}


class Sampler(TinkerSampler):
    """Renders every conversation to three prompt tokens and samples two tokens."""

    def __init__(self) -> None:
        self.paths: list[str | None] = []

    def render(self, messages, *, template_kwargs):
        return [1, 2, 3]

    def decode(self, tokens, *, skip_special_tokens=True):
        return "done"

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        self.paths.append(sampler_path)
        return SampleResult((7, 8), (-0.1, -0.2), "stop")

    def close(self):
        return


class AgentLab(TaskLab):
    """Calls the model once through the agent's api_base, then scores the rollout with the task's reward."""

    def __init__(
        self, rewards: dict[str, float], failing: frozenset[str] = frozenset(), *, stream: bool = False
    ) -> None:
        self.rewards = rewards
        self.failing = failing
        self.stream = stream
        self.responses: list[tuple[str, str]] = []
        self.builds: list[str] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        if task_path.name in self.failing:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        body = json.dumps(
            {"model": "m", "stream": self.stream, "messages": [{"role": "user", "content": f"solve {task_path.name}"}]}
        )
        request = urllib.request.Request(
            f"{agent['kwargs']['api_base']}/chat/completions",
            data=body.encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # A blocking agent: the sampler endpoint runs on its own threads.
        with urllib.request.urlopen(request, timeout=60) as response:
            self.responses.append((response.headers["Content-Type"], response.read().decode()))
        return RolloutRow(rewards={"reward": self.rewards[task_path.name]} if task_path.name in self.rewards else {})

    async def build_environment(self, task_path, *, overrides) -> str:
        self.builds.append(task_path.name)
        return ""


def harbor_task(root: Path, name: str) -> TaskSample:
    path = root / name
    path.mkdir(parents=True)
    (path / "task.toml").write_text('version = "1.0"\n')
    return TaskSample(path, metadata={"task": {"name": name}})


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_task_groups_keep_private_captures_out_of_agent_responses(tmp_path, stream):
    tasks = tuple(harbor_task(tmp_path, name) for name in ("add", "sort", "broken", "unscored"))
    sampler = Sampler()
    lab = AgentLab({"add": 1.0, "sort": 0.0}, failing=frozenset({"broken"}), stream=stream)

    rollouts = run_train_tasks(
        tasks,
        task_rollout_settings({"rollout": ROLLOUT}, "rollout", RolloutSettings),
        SamplerChat(sampler, "tinker://start/sampler", model=MODEL, runtime_load_id="tinker:start", topk_logprobs=0),
        model=MODEL,
        work_dir=tmp_path / "work",
        start="tinker://start",
        model_adapter="tinker://start/sampler",
        lab=lab,
    )

    # This runner runs on Docker, which builds one image at a time, so no build comes before the rollouts.
    assert lab.builds == []
    assert sampler.paths == ["tinker://start/sampler"] * 6
    # Each task's two rollouts form its group; the task whose sandbox failed has none.
    assert [sample.group_id for sample in rollouts.samples] == ["add", "add", "sort", "sort"]
    assert rollouts.rewards() == {"add": (1.0, 1.0), "sort": (0.0, 0.0), "broken": (), "unscored": ()}
    # The sandbox of "broken" did not start: its rollouts failed, which is not the policy's failure.
    assert rollouts.scores.to_json() == [
        {"task": "add", "scores": [1.0, 1.0]},
        {"task": "sort", "scores": [0.0, 0.0]},
        {"task": "broken", "scores": ["failed", "failed"]},
        {"task": "unscored", "scores": ["failed", "failed"]},
    ]
    metrics = rollouts.metrics()
    assert (metrics["removed_rollouts"], metrics["failed_rollouts"], metrics["scored_share"]) == (4, 4, 0.5)
    assert len(lab.responses) == 6
    for content_type, body in lab.responses:
        assert "training" not in body and "log_probs" not in body
        if stream:
            assert content_type == "text/event-stream" and '"content": "done"' in body and body.endswith("[DONE]\n\n")
        else:
            assert json.loads(body)["choices"][0]["message"]["content"] == "done"
    for sample in rollouts.samples:
        training = sample.training
        assert (training["tokens"], training["rollout_log_probs"]) == ([1, 2, 3, 7, 8], [-0.1, -0.2])
        assert training["artifact_id"] == "tinker://start"
        assert trajectory_reward(sample) == lab.rewards[sample.group_id]


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.integers(2, 4), st.integers(1, 3), st.sampled_from(["below", "exact", "above"]))
@example(2, 1, None)
@example(2, 1, 0.5)
@example(2, 1, 1 / 3)
@example(2, 1, 0.25)
def test_failure_threshold_is_inclusive_and_only_refused_jobs_drop_training_metrics(repeats, missing, boundary):
    ratio = missing / (missing + 2)
    limits = {"below": math.nextafter(ratio, 0.0), "exact": ratio, "above": math.nextafter(ratio, 1.0)}
    limit = limits.get(boundary, boundary)
    broken = ["broken", *[f"failure-{i}" for i in range(1, missing)]]
    lab = AgentLab({"add": 1.0, "sort": 0.0}, failing=frozenset(broken))
    config = task_rollout_settings(
        {"rollout": {**ROLLOUT, "rollouts_per_task": repeats, "max_failed_fraction": limit}},
        "rollout",
        RolloutSettings,
    )
    with TemporaryDirectory() as directory:
        root = Path(directory)
        tasks = tuple(harbor_task(root, name) for name in ("add", "sort", *broken))
        chat = SamplerChat(Sampler(), None, model=MODEL, runtime_load_id="tinker:start", topk_logprobs=0)

        def run():
            return run_train_tasks(tasks, config, chat, model=MODEL, work_dir=root / "work", start="s", lab=lab)

        if limit is not None and limit < ratio:
            with pytest.raises(TooManyRolloutsFailedError) as refused:
                run()
            assert (
                str(refused.value)
                == f"too many rollouts failed: {missing * repeats} of {len(tasks) * repeats} ({ratio:.0%}), over the limit of {limit:.0%}"
            )
            metrics = refused.value.metrics
            assert not metrics.keys() & {"rollout_samples", "rollout_tokens", "rollout_trained_tokens"}
        else:
            metrics = run().metrics()
            assert metrics["rollout_samples"] == 2 * repeats
        assert metrics["failed_rollouts"] == missing * repeats
        assert metrics["rollout_rewards"] == {
            "add": [1.0] * repeats,
            "sort": [0.0] * repeats,
            **{task: [] for task in broken},
        }


class ScaffoldSampler(Sampler):
    """Renders each message one token per character, an assistant message as its two sampled tokens, and ends each
    prompt with the scaffold 99, which the history of the next prompt drops."""

    def render(self, messages, *, template_kwargs):
        rendered = [
            [7, 8] if message["role"] == "assistant" else [ord(c) for c in message["content"]] for message in messages
        ]
        return [token for tokens in rendered for token in tokens] + [99]


class TwoCallLab(AgentLab):
    """Calls the model twice, the second time with the first call in its history. The second rollout of ``half``
    rewrites its first message, so that rollout trains as two rows."""

    def __init__(self, rewards: dict[str, float]) -> None:
        super().__init__(rewards)
        self.runs: dict[str, int] = {}

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.runs[task_path.name] = self.runs.get(task_path.name, 0) + 1
        first = f"solve {task_path.name}"
        rewritten = "rewritten task" if task_path.name == "half" and self.runs["half"] == 2 else first
        for messages in (
            [{"role": "user", "content": first}],
            [
                {"role": "user", "content": rewritten},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "go on"},
            ],
        ):
            request = urllib.request.Request(
                f"{agent['kwargs']['api_base']}/chat/completions",
                data=json.dumps({"model": "m", "messages": messages}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                response.read()
        return RolloutRow(rewards={"reward": self.rewards[task_path.name]})


@pytest.mark.integration
def test_assembled_token_counts_change_only_when_the_target_window_is_crossed(tmp_path):
    tasks = (harbor_task(tmp_path, "add"), harbor_task(tmp_path, "half"))

    def run(selected, limit=None):
        return run_train_tasks(
            selected,
            task_rollout_settings({"rollout": {"rollouts_per_task": 2, "concurrency": 1}}, "rollout", RolloutSettings),
            SamplerChat(ScaffoldSampler(), None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=0),
            model=MODEL,
            max_tokens=limit,
            work_dir=tmp_path / "work",
            start="tinker://start",
            lab=TwoCallLab({"add": 1.0, "half": 0.0}),
        )

    rollouts = run(tasks)
    # Each rollout sampled two calls of two tokens. Both calls of an "add" rollout train although the second prompt
    # dropped the first prompt's scaffold. The second rollout of "half" rewrote its history, so each of its calls
    # trains in a row of its own.
    assert [sample.group_id for sample in rollouts.samples] == ["add", "add", "half", "half", "half"]
    assert [sample.training.get("segment") for sample in rollouts.samples] == [
        None,
        None,
        None,
        {"index": 0, "count": 2},
        {"index": 1, "count": 2},
    ]
    assert rollouts.tokens == (
        RolloutTokens("add", 4, 4, assembled=True),
        RolloutTokens("add", 4, 4, assembled=True),
        RolloutTokens("half", 4, 4, assembled=True),
        RolloutTokens("half", 4, 4, assembled=True),
    )
    metrics = rollouts.metrics()
    assert metrics["rollout_tokens"] == {
        "add": [{"response_tokens": 4, "trained_tokens": 4}] * 2,
        "half": [{"response_tokens": 4, "trained_tokens": 4}] * 2,
    }
    assert (metrics["rollout_response_tokens"], metrics["rollout_trained_tokens"]) == (16, 16)
    assert (metrics["rollout_samples"], metrics["rollout_rows"], metrics["multi_row_rollouts"]) == (4, 5, 1)
    assert metrics["removed_rollouts"] == 0
    # A rollout is left out whole when one of its rows is over the limit, and then its group has one rollout.
    longest = max(len(row.training["tokens"]) for row in rollouts.samples[3:]) - 1
    half = run(tasks[1:], longest - 1)
    assert half.samples == () and not any(item.trained_tokens for item in half.tokens)

    # Every token but the first counts towards the model limit.
    bound = len(rollouts.samples[0].training["tokens"]) - 1
    fitting = run(tasks[:1], bound)
    assert fitting.tokens == rollouts.tokens[:2]
    assert [row.training for row in fitting.samples] == [row.training for row in rollouts.samples[:2]]
    for limit in (1, bound - 1):
        clipped = run(tasks[:1], limit)
        assert clipped.samples == ()
        assert clipped.tokens == (RolloutTokens("add", 4, 0, assembled=True),) * 2
        metrics = clipped.metrics()
        assert (metrics["rollout_samples"], metrics["rollout_trained_tokens"], metrics["unrenderable_samples"]) == (
            0,
            0,
            2,
        )
        assert metrics["rollout_response_tokens"] == 8


class EnvironmentAgentLab(AgentLab):
    """An ``AgentLab`` that keeps the Harbor environment config of each rollout in ``environments``."""

    def __init__(self, rewards: dict[str, float]) -> None:
        super().__init__(rewards)
        self.environments: dict[str, list[dict]] = {}

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.environments.setdefault(task_path.name, []).append(overrides["environment"])
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.integration
def test_resubmitted_e2b_job_uses_each_tasks_repaired_image_binding(tmp_path, monkeypatch):
    task = harbor_task(tmp_path / "tasks", "add")
    image = {
        "directory": "environment",
        "source_image": None,
        "image": "registry.example/tasks/add@sha256:" + "b" * 64,
        "template_id": None,
        "start": None,
        "ready": None,
    }
    images_file = tmp_path / "private" / "task-images.json"
    images_file.parent.mkdir()
    # The deployment names the task by the path that the job reads; a redundant part of the path does not count.
    images_file.write_text(json.dumps({f"{task.task_path.parent}/./add": [image]}))
    monkeypatch.setenv("REEF_TASK_IMAGES", str(images_file))
    settings = replace(task_rollout_settings({"rollout": ROLLOUT}, "rollout", RolloutSettings), sandbox="e2b")
    lab = EnvironmentAgentLab({"add": 1.0, "sort": 0.0})

    def run(tasks: tuple[TaskSample, ...]) -> TaskJobRollouts:
        chat = SamplerChat(Sampler(), None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=0)
        return run_train_tasks(tasks, settings, chat, model=MODEL, work_dir=tmp_path / "work", start="s", lab=lab)

    assert run((task,)).rewards() == {"add": (1.0, 1.0)}
    # A prepared task needs no build before its rollouts, and each trial gets its task's image.
    assert lab.builds == []
    assert [environment["kwargs"]["prepared_images"] for environment in lab.environments["add"]] == [[image]] * 2
    # A task that the file does not list runs no rollout: the deployment lists each task of the job.
    other = harbor_task(tmp_path / "tasks", "sort")
    with pytest.raises(ValueError, match="list no task at"):
        run((other,))
    assert list(lab.environments) == ["add"] and len(lab.environments["add"]) == 2
    second = {**image, "image": "registry.example/tasks/sort@sha256:" + "d" * 64}
    images_file.write_text(json.dumps({str(task.task_path): [image], str(other.task_path): [second]}))
    assert run((other, task)).rewards() == {"sort": (0.0, 0.0), "add": (1.0, 1.0)}
    assert [env["kwargs"]["prepared_images"] for env in lab.environments["sort"]] == [[second]] * 2
    assert [env["kwargs"]["prepared_images"] for env in lab.environments["add"]] == [[image]] * 4
    assert not lab.builds


@pytest.mark.integration
def test_one_sampler_endpoint_recovers_across_invalid_request_and_upstream_failures():
    class Recovering(Sampler):
        error: Exception | None = None

        def sample(self, *args, **kwargs):
            if self.error is not None:
                raise self.error
            return super().sample(*args, **kwargs)

    def post(url: str, body: bytes) -> tuple[int, str]:
        request = urllib.request.Request(f"{url}/v1/chat/completions", data=body, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    chat = {"messages": [{"role": "user", "content": "hi"}]}
    unsupported = {**chat, "tools": [{"type": "function"}]}

    sampler = Recovering()
    with ChatEndpoint(
        SamplerChat(sampler, None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=0)
    ) as endpoint:
        assert post(endpoint.url, b"{not json")[0] == 400
        assert post(endpoint.url, json.dumps(unsupported).encode())[0] == 400
        assert not sampler.paths
        payload = json.dumps(chat).encode()
        sampler.error = ValueError("Tinker returned non-finite sampled log probabilities")
        status, body = post(endpoint.url, payload)
        assert status == 502 and "non-finite" in body
        for code, expected, message in (
            (402, 402, "billing required"),
            (403, 403, "forbidden key"),
            (418, 400, "unexpected client status"),
            (503, 502, "service unavailable"),
            (504, 502, "request timed out"),
        ):
            sampler.error = UpstreamStatusError(message, status=code)
            status, body = post(endpoint.url, payload)
            assert status == expected and message in body
            sampler.error = None
            status, body = post(endpoint.url, payload)
            assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "done"
        assert sampler.paths == [None] * 5


@pytest.mark.property
@pytest.mark.parametrize(
    ("rollout", "message"),
    [
        (None, "needs the rollout parameter"),
        ({"rollouts_per_task": 1}, "rollouts_per_task must be an int of at least 2"),
        ({"rollouts_per_task": 2, "concurrency": 0}, "concurrency must be an int of at least 1"),
        ({"rollouts_per_task": 2, "max_failed_fraction": 1}, "max_failed_fraction must be a number between 0 and 1"),
        ({"rollouts_per_task": 2, "max_failed_fraction": True}, "max_failed_fraction must be a number between"),
        ({"rollouts_per_task": 2, "provider": "docker"}, r"takes no \['provider'\]"),
        ({}, "incomplete"),
    ],
)
def test_the_rollout_parameter_is_checked(rollout, message):
    for extra in ({}, {"learning_rate": 1e-5}, {"batch_size": 4}):
        parameters = dict(extra)
        if rollout is not None:
            parameters["rollout"] = rollout
        with pytest.raises(ValueError, match=message):
            task_rollout_settings(parameters, "rollout", RolloutSettings)


class Client(TinkerClient):
    def __init__(self) -> None:
        self.trained: list[int] = []
        self.updates: list[tuple] = []

    def initialize(self):
        return TinkerCheckpoint(MODEL, 32, "tinker://base/state", "tinker://base/sampler")

    def train(self, checkpoint, batches, loss, learning_rates, *, kl_coef):
        self.trained.append(sum(len(batch) for batch in batches))
        self.updates.append(tuple((row.tokens, row.advantage) for batch in batches for row in batch))
        return TinkerCheckpoint(MODEL, 32, "tinker://update/state", "tinker://update/sampler"), {"loss": 0.5}

    def chat_template(self, template_kwargs):
        return CharTemplate()

    def check_remote(self, checkpoint):
        raise AssertionError("no import")

    def close(self):
        return


def finished(component, job_id):
    deadline = time.monotonic() + 60
    while (status := component.status(job_id)).state == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return status


def grouped() -> TaskJobRollouts:
    def sample(name: str, reward: float) -> TrajectorySample:
        training = {"tokens": [1, 2, 3, 7, 8], "loss_mask": [1, 1], "rollout_log_probs": [-0.1, -0.2]}
        trajectory = {
            "schema_version": "ATIF-v1.6",
            "agent": {"name": "a"},
            "steps": [{"step_id": 1}],
            "extra": {"reef": {"training": training, "reward": reward}},
        }
        return TrajectorySample(trajectory, group_id=name)

    scores = RolloutScores((("add", (RolloutScore.scored(1.0), RolloutScore.scored(0.0))),))
    tokens = (RolloutTokens("add", 2, 2, assembled=True), RolloutTokens("add", 3, 2, assembled=True))
    return TaskJobRollouts((sample("add", 1.0), sample("add", 0.0)), scores, tokens, left_out=1)


class RewardObjective(ImportanceSamplingLoss):
    """A method that a deployment provides: each rollout's reward is its advantage."""

    name = "test-reward-objective"

    def prepare_job(self, data, state):
        return TrainingSignal("train", {}, {}, tuple(trajectory_reward(item) for item in trajectories(data)))


TASK_OBJECTIVE = f"{__name__}:RewardObjective"


class CountingReader(JobDataReader):
    """The reader of ``ref`` that keeps the name of each local copy that a component asked for."""

    def __init__(self, ref: JobDataRef) -> None:
        self.reader = ref.reader
        self.copies: list[str] = []

    def job_directory(self, uri):
        self.copies.append("job data")
        return self.reader.job_directory(uri)

    def job_task_paths(self, directory):
        self.copies.append("tasks")
        return self.reader.job_task_paths(directory)


def task_component(root, client, sampler):
    return TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(root / "state")), SingleModelClients(MODEL, client, sampler)
    )


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from([None, "one", "two", "add", "three"]), min_size=1, max_size=5))
@example(["one", "add"])
@example([None, None])
@example(["add", None])
def test_distinct_task_names_resolve_fallbacks_without_copying_task_files(names):
    client, sampler = Client(), Sampler()
    with TemporaryDirectory() as directory, closing(task_component(Path(directory), client, sampler)) as component:
        tasks = tuple(
            replace(
                harbor_task(Path(directory) / str(i), "add"), metadata={} if name is None else {"task": {"name": name}}
            )
            for i, name in enumerate(names)
        )
        ref = job_data_ref(JobData("d", tasks))
        reader = CountingReader(ref)
        params = {"objective": TASK_OBJECTIVE, "rollout": ROLLOUT}
        job = TrainingJob("job", "tinker", component.base_start, replace(ref, reader=reader), params, scenario="s")
        if len({name or "add" for name in names}) != len(names):
            with pytest.raises(ValueError, match="distinct names"):
                component.check_job(job)
        else:
            component.check_job(job)
        assert reader.copies == ["job data"] and client.trained == [] and sampler.paths == []


class ColdSampler(Sampler):
    """Times out on its first ``cold`` samples, as a sampler that is still starting does."""

    def __init__(self, cold: int) -> None:
        super().__init__()
        self.cold = cold
        self.requests: list[tuple[str | None, dict]] = []

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        self.requests.append((sampler_path, dict(params)))
        if self.cold:
            self.cold -= 1
            raise TimeoutError("the sampler is starting")
        return super().sample(sampler_path, prompt, params, topk_logprobs=topk_logprobs)


@pytest.mark.integration
def test_restart_uses_the_exact_saved_rollouts_without_rewarming_or_reloading_tasks(tmp_path, monkeypatch):
    sampler = ColdSampler(cold=2)
    client = Client()
    calls = []

    def roll_out(tasks, settings, chat, **kwargs):
        calls.append((tuple(t.task_path.name for t in tasks), chat.sampler_path, len(sampler.requests)))
        return grouped()

    monkeypatch.setattr(component_module, "run_train_tasks", roll_out)
    with closing(task_component(tmp_path, client, sampler)) as component:
        ref = job_data_ref(JobData("d", (harbor_task(tmp_path, "add"),)))
        reader = CountingReader(ref)
        parameters = {"objective": TASK_OBJECTIVE, "rollout": ROLLOUT, "batch_size": 2}
        job = TrainingJob(
            "job-0", "tinker", component.base_start, replace(ref, reader=reader), parameters, scenario="s"
        )
        directory = component.job_directory(job.job_id)
        first = component.run(job, directory)
        assert calls == [(("add",), None, 3)]
        assert client.trained == [2] and reader.copies == ["job data", "tasks"]
        assert sampler.requests == [(None, {"max_tokens": 1})] * 3
        assert first["rollout_rewards"] == {"add": [1.0, 0.0]}
        assert first["rollout_tokens"] == {
            "add": [{"response_tokens": 2, "trained_tokens": 2}, {"response_tokens": 3, "trained_tokens": 2}]
        }
        assert (first["rollout_response_tokens"], first["rollout_trained_tokens"], first["removed_rollouts"]) == (
            5,
            4,
            0,
        )
        kept = json.loads((directory / ROLLOUTS_FILE).read_text())
        assert kept["scores"] == [{"task": "add", "scores": [1.0, 0.0]}]
        (directory / CHECKPOINTS_FILE).unlink()

    with closing(task_component(tmp_path, client, sampler)) as resumed:
        assert resumed.run(job, directory) == first
        assert reader.copies == ["job data", "tasks"] and client.trained == [2, 2]
        assert client.updates[0] == client.updates[1]
        settings = resumed.job_parameters(parameters).rollout
        assert resumed.task_rollouts(job, directory, resumed.job_start(job), settings) == grouped()
        resumed.start_jobs()
        resumed.submit(job)
        status = finished(resumed, job.job_id)
        assert status.state == "finished" and len(status.checkpoints) == 1, status.error
        assert status.metrics == {**first, "trained_steps": 1}
        assert client.trained == [2, 2] and len(calls) == 1 and len(sampler.requests) == 3


@pytest.mark.integration
def test_refused_task_submissions_leave_the_id_available_for_a_corrected_job(tmp_path, monkeypatch):
    task = harbor_task(tmp_path, "add")
    trajectory = grouped().samples[0]
    method = {"objective": TASK_OBJECTIVE}
    valid = {**method, "rollout": ROLLOUT}
    client = Client()
    with closing(task_component(tmp_path, client, None)) as missing:
        missing.start_jobs()
        job = TrainingJob("j", "tinker", missing.base_start, job_data_ref(JobData("d", (task,))), valid, scenario="s")
        with pytest.raises(ValueError, match="no sampler"):
            missing.submit(job)
        assert not missing.job_directory("j").exists()
    cold = ColdSampler(cold=2)
    with closing(task_component(tmp_path, client, cold)) as component:
        component.start_jobs()
        with pytest.raises(ValueError, match="needs the objective parameter"):
            component.check_task_jobs({"rollout": ROLLOUT})
        component.check_task_jobs(valid)
        for items, parameters, message in (
            ((task,), method, "needs the rollout parameter"),
            ((task, trajectory), valid, "both trajectories and tasks"),
            ((trajectory,), valid, "applies only to a job of tasks"),
        ):
            with pytest.raises(ValueError, match=message):
                component.submit(replace(job, data=job_data_ref(JobData("d", items)), parameters=parameters))
        assert not component.job_directory("j").exists() and not client.trained

        def capture(*args, **kwargs):
            assert cold.requests == [(None, {"max_tokens": 1})] * 3
            return grouped()

        monkeypatch.setattr(component_module, "run_train_tasks", capture)
        component.submit(job)
        assert finished(component, "j").state == "finished"
        assert client.trained == [2]


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.integers(1, 8))
@example(5)
def test_warmup_deadline_limits_each_attempt_and_recovery_uses_the_requested_sampler(cold):
    sampler = ColdSampler(cold)
    checkpoint = "tinker://base/sampler"
    with TemporaryDirectory() as directory, closing(task_component(Path(directory), Client(), sampler)) as component:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(component_module, "SAMPLER_WARM_TIMEOUT_S", 0.0)
            with pytest.raises(TimeoutError, match="starting"):
                component.warm_sampler(MODEL, checkpoint)
            assert sampler.requests == [(checkpoint, {"max_tokens": 1})]
        component.warm_sampler(MODEL, checkpoint)
        assert sampler.requests == [(checkpoint, {"max_tokens": 1})] * (cold + 1)
        assert sampler.paths == [checkpoint]
