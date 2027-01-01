"""The Tinker component's own rollouts: a task job's rollouts sampled on Tinker, then trained."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.job_data import job_data_ref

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

    def __init__(self, rewards: dict[str, float], failing: frozenset[str] = frozenset()) -> None:
        self.rewards = rewards
        self.failing = failing
        self.builds: list[str] = []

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
        # A blocking agent: the sampler endpoint runs on its own threads.
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()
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
def test_a_rollout_samples_each_task_on_the_start_sampler_and_groups_its_samples(tmp_path):
    tasks = tuple(harbor_task(tmp_path, name) for name in ("add", "sort", "broken", "unscored"))
    sampler = Sampler()
    lab = AgentLab({"add": 1.0, "sort": 0.0}, failing=frozenset({"broken"}))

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
    training = rollouts.samples[0].training
    assert (training["tokens"], training["rollout_log_probs"]) == ([1, 2, 3, 7, 8], [-0.1, -0.2])
    # Every call sampled the job's start, so the sample names it as the policy that produced its tokens.
    assert training["artifact_id"] == "tinker://start"
    assert trajectory_reward(rollouts.samples[0]) == 1.0


@pytest.mark.integration
@pytest.mark.parametrize(("limit", "fails"), [(None, False), (0.5, False), (1 / 3, False), (0.25, True)])
def test_a_task_job_fails_when_more_rollouts_fail_than_its_limit_allows(tmp_path, limit, fails):
    # The sandbox of "broken" does not start, so 2 of the 6 rollouts fail: a third, which a limit of a third allows.
    tasks = tuple(harbor_task(tmp_path, name) for name in ("add", "sort", "broken"))
    settings = task_rollout_settings(
        {"rollout": {**ROLLOUT, "max_failed_fraction": limit}}, "rollout", RolloutSettings
    )
    lab = AgentLab({"add": 1.0, "sort": 0.0}, failing=frozenset({"broken"}))

    def run() -> TaskJobRollouts:
        chat = SamplerChat(Sampler(), None, model=MODEL, runtime_load_id="tinker:start", topk_logprobs=0)
        return run_train_tasks(tasks, settings, chat, model=MODEL, work_dir=tmp_path / "work", start="s", lab=lab)

    if fails:
        with pytest.raises(TooManyRolloutsFailedError) as refused:
            run()
        # The error names no rollout's error, which belongs to the task "broken" only.
        assert str(refused.value) == "too many rollouts failed: 2 of 6 (33%), over the limit of 25%"
        # The job reports each task's rewards, so the tasks whose rollouts have a score keep them; it trained nothing.
        metrics = refused.value.metrics
        assert metrics["rollout_rewards"] == {"add": [1.0, 1.0], "sort": [0.0, 0.0], "broken": []}
        assert not metrics.keys() & {"rollout_samples", "rollout_tokens", "rollout_trained_tokens"}
    else:
        assert run().metrics()["failed_rollouts"] == 2


class StreamingAgentLab(AgentLab):
    """``AgentLab`` whose agent asks for a stream, and keeps what it received in ``streams``."""

    def __init__(self, rewards: dict[str, float]) -> None:
        super().__init__(rewards)
        self.streams: list[tuple[str, str]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        body = {"model": "m", "messages": [{"role": "user", "content": f"solve {task_path.name}"}], "stream": True}
        request = urllib.request.Request(
            f"{agent['kwargs']['api_base']}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            self.streams.append((response.headers["Content-Type"], response.read().decode()))
        return RolloutRow(rewards={"reward": self.rewards[task_path.name]})


@pytest.mark.integration
def test_a_streaming_agent_gets_a_stream_and_its_rollout_trains_the_same_tokens(tmp_path):
    lab = StreamingAgentLab({"add": 1.0})

    rollouts = run_train_tasks(
        (harbor_task(tmp_path, "add"),),
        task_rollout_settings({"rollout": ROLLOUT}, "rollout", RolloutSettings),
        SamplerChat(Sampler(), "tinker://start/sampler", model=MODEL, runtime_load_id="tinker:start", topk_logprobs=0),
        model=MODEL,
        work_dir=tmp_path / "work",
        start="tinker://start",
        model_adapter="tinker://start/sampler",
        lab=lab,
    )

    # The chat endpoint made the stream, and the rollout's proxy passed it on: the agent read a Chat Completions
    # stream, without the private training capture.
    content_type, stream = lab.streams[0]
    assert content_type == "text/event-stream" and '"content": "done"' in stream and stream.endswith("[DONE]\n\n")
    assert "training" not in stream and "log_probs" not in stream
    training = rollouts.samples[0].training
    assert (training["tokens"], training["rollout_log_probs"]) == ([1, 2, 3, 7, 8], [-0.1, -0.2])
    assert training["artifact_id"] == "tinker://start"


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
    rewrites its first message, so that rollout does not assemble."""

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
def test_a_rollout_counts_its_response_tokens_and_the_tokens_that_train(tmp_path):
    tasks = (harbor_task(tmp_path, "add"), harbor_task(tmp_path, "half"))

    rollouts = run_train_tasks(
        tasks,
        task_rollout_settings({"rollout": {"rollouts_per_task": 2, "concurrency": 1}}, "rollout", RolloutSettings),
        SamplerChat(ScaffoldSampler(), None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=0),
        model=MODEL,
        work_dir=tmp_path / "work",
        start="tinker://start",
        lab=TwoCallLab({"add": 1.0, "half": 0.0}),
    )

    # Each rollout sampled two calls of two tokens. Both calls of an "add" rollout train although the second prompt
    # dropped the first prompt's scaffold. "half" has one sample, so its group does not train, and one rollout that
    # does not assemble.
    assert [sample.group_id for sample in rollouts.samples] == ["add", "add"]
    assert rollouts.tokens == (
        RolloutTokens("add", 4, 4, assembled=True),
        RolloutTokens("add", 4, 4, assembled=True),
        RolloutTokens("half", 4, 0, assembled=True),
        RolloutTokens("half", 4, 0, assembled=False),
    )
    metrics = rollouts.metrics()
    assert metrics["rollout_tokens"] == {
        "add": [{"response_tokens": 4, "trained_tokens": 4}] * 2,
        "half": [{"response_tokens": 4, "trained_tokens": 0}] * 2,
    }
    assert (metrics["rollout_response_tokens"], metrics["rollout_trained_tokens"]) == (16, 8)
    assert (metrics["rollout_samples"], metrics["removed_rollouts"]) == (2, 1)


@pytest.mark.integration
def test_a_sample_longer_than_max_tokens_is_left_out_before_its_group_forms(tmp_path):
    rollouts = run_train_tasks(
        (harbor_task(tmp_path, "add"),),
        task_rollout_settings({"rollout": {"rollouts_per_task": 2, "concurrency": 1}}, "rollout", RolloutSettings),
        SamplerChat(ScaffoldSampler(), None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=0),
        model=MODEL,
        work_dir=tmp_path / "work",
        start="tinker://start",
        lab=TwoCallLab({"add": 1.0}),
        max_tokens=1,
    )

    # Both samples are longer than the bound, so the group has none to compare and no token counts as trained.
    assert rollouts.samples == ()
    assert rollouts.tokens == (RolloutTokens("add", 4, 0, assembled=True),) * 2
    metrics = rollouts.metrics()
    assert (metrics["rollout_samples"], metrics["rollout_trained_tokens"], metrics["unrenderable_samples"]) == (
        0,
        0,
        2,
    )


class EnvironmentAgentLab(AgentLab):
    """An ``AgentLab`` that keeps the Harbor environment config of each rollout in ``environments``."""

    def __init__(self, rewards: dict[str, float]) -> None:
        super().__init__(rewards)
        self.environments: list[dict[str, object]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.environments.append(overrides["environment"])
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.integration
def test_rollouts_on_e2b_start_the_prepared_images_of_the_deployments_file(tmp_path, monkeypatch):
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
    assert [environment["kwargs"]["prepared_images"] for environment in lab.environments] == [[image]] * 2
    # A task that the file does not list runs no rollout: the deployment lists each task of the job.
    with pytest.raises(ValueError, match="list no task at"):
        run((harbor_task(tmp_path / "tasks", "sort"),))
    assert len(lab.environments) == 2


@pytest.mark.integration
def test_the_sampler_chat_answers_a_bad_request_and_a_sampler_failure_with_their_status():
    class Failing(Sampler):
        def sample(self, sampler_path, prompt, params, *, topk_logprobs):
            raise ValueError("Tinker returned non-finite sampled log probabilities")

    def post(url: str, body: bytes) -> tuple[int, str]:
        request = urllib.request.Request(f"{url}/v1/chat/completions", data=body, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    chat = {"messages": [{"role": "user", "content": "hi"}]}
    unsupported = {**chat, "tools": [{"type": "function"}]}
    with ChatEndpoint(
        SamplerChat(Failing(), None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=0)
    ) as endpoint:
        assert post(endpoint.url, b"{not json")[0] == 400
        assert post(endpoint.url, json.dumps(unsupported).encode())[0] == 400
        status, body = post(endpoint.url, json.dumps(chat).encode())
    assert status == 502 and "non-finite" in body


@pytest.mark.integration
@pytest.mark.parametrize(
    ("error_status", "expected_status", "message"),
    [
        (402, 402, "billing required"),
        (403, 403, "forbidden key"),
        (418, 400, "unexpected client status"),
        (503, 502, "service unavailable"),
        (504, 502, "request timed out"),
    ],
)
def test_the_sampler_chat_maps_upstream_status_errors_without_closing_the_connection(
    error_status, expected_status, message
):
    from reef.core.errors import UpstreamStatusError

    class Failing(Sampler):
        def sample(self, sampler_path, prompt, params, *, topk_logprobs):
            raise UpstreamStatusError(message, status=error_status)

    chat = {"messages": [{"role": "user", "content": "hi"}]}
    with ChatEndpoint(
        SamplerChat(Failing(), None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=0)
    ) as endpoint:
        request = urllib.request.Request(
            f"{endpoint.url}/v1/chat/completions", data=json.dumps(chat).encode(), method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=60)
    assert raised.value.code == expected_status
    assert message in raised.value.read().decode()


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

    def initialize(self):
        return TinkerCheckpoint(MODEL, 32, "tinker://base/state", "tinker://base/sampler")

    def train(self, checkpoint, batches, loss, learning_rates, *, kl_coef):
        self.trained.append(sum(len(batch) for batch in batches))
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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("names", "is_refused"),
    [
        (("one", "add"), False),
        # A task without a generated name has the name of its directory, "add".
        ((None, None), True),
        (("add", None), True),
    ],
)
def test_a_task_job_is_checked_for_distinct_names_without_its_task_directories(tmp_path, names, is_refused):
    component = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "state")), SingleModelClients(MODEL, Client(), Sampler())
    )
    tasks = tuple(
        replace(harbor_task(tmp_path / str(index), "add"), metadata={} if name is None else {"task": {"name": name}})
        for index, name in enumerate(names)
    )
    ref = job_data_ref(JobData("d", tasks))
    reader = CountingReader(ref)
    parameters = {"objective": TASK_OBJECTIVE, "rollout": ROLLOUT}
    job = TrainingJob("job-0", "tinker", component.base_start, replace(ref, reader=reader), parameters, scenario="s")
    try:
        if is_refused:
            with pytest.raises(ValueError, match="distinct names"):
                component.check_job(job)
        else:
            component.check_job(job)
    finally:
        component.close()
    assert reader.copies == ["job data"]


@pytest.mark.integration
def test_a_task_job_reads_its_data_once_and_a_resumed_job_not_at_all(tmp_path, monkeypatch):
    monkeypatch.setattr(component_module, "run_train_tasks", lambda *args, **options: grouped())
    client = Client()
    component = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "state")), SingleModelClients(MODEL, client, Sampler())
    )
    ref = job_data_ref(JobData("d", (harbor_task(tmp_path, "add"),)))
    reader = CountingReader(ref)
    parameters = {"objective": TASK_OBJECTIVE, "rollout": ROLLOUT, "batch_size": 2}
    job = TrainingJob("job-0", "tinker", component.base_start, replace(ref, reader=reader), parameters, scenario="s")
    directory = tmp_path / "job"
    try:
        metrics = component.run(job, directory)
        assert client.trained == [2] and reader.copies == ["job data", "tasks"]
        # A restart after the rollouts and before the first checkpoint: the kept rollouts are all that the job reads.
        (directory / CHECKPOINTS_FILE).unlink()
        assert component.run(job, directory) == metrics
        assert client.trained == [2, 2] and reader.copies == ["job data", "tasks"]
    finally:
        component.close()


@pytest.mark.integration
def test_a_task_job_trains_its_rollouts_and_a_resumed_job_trains_the_same_ones(tmp_path, monkeypatch):
    calls = []

    def fake_roll_out(tasks, settings, chat, **options):
        calls.append((tuple(task.task_path.name for task in tasks), chat.sampler_path))
        return grouped()

    monkeypatch.setattr(component_module, "run_train_tasks", fake_roll_out)
    client = Client()
    component = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "state")), SingleModelClients(MODEL, client, Sampler())
    )
    component.start_jobs()
    try:
        parameters = {"objective": TASK_OBJECTIVE, "rollout": ROLLOUT, "batch_size": 2}
        job = TrainingJob(
            "job-0",
            "tinker",
            component.base_start,
            job_data_ref(JobData("d", (harbor_task(tmp_path, "add"),))),
            parameters,
            scenario="s",
        )
        component.submit(job)
        status = finished(component, "job-0")
        assert status.state == "finished" and len(status.checkpoints) == 1
        # The job starts from the default start, a new LoRA, so its rollouts sample the base model.
        assert calls == [(("add",), None)] and client.trained == [2]
        assert status.metrics["rollout_rewards"] == {"add": [1.0, 0.0]}
        assert status.metrics["rollout_tokens"] == {
            "add": [{"response_tokens": 2, "trained_tokens": 2}, {"response_tokens": 3, "trained_tokens": 2}]
        }
        assert (status.metrics["rollout_response_tokens"], status.metrics["rollout_trained_tokens"]) == (5, 4)
        assert status.metrics["removed_rollouts"] == 0
        # The rollouts are kept: running the job again trains them without new rollouts.
        kept = json.loads((component.job_directory("job-0") / ROLLOUTS_FILE).read_text())
        assert kept["scores"] == [{"task": "add", "scores": [1.0, 0.0]}]
        settings = component.job_parameters(parameters).rollout
        assert component.task_rollouts(job, component.job_directory("job-0"), component._base, settings) == grouped()
        assert len(calls) == 1
    finally:
        component.close()


@pytest.mark.integration
def test_a_task_job_is_checked_at_submit(tmp_path):
    task = harbor_task(tmp_path, "add")
    method = {"objective": TASK_OBJECTIVE}
    trajectory = grouped().samples[0]
    without_sampler = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "a")), SingleModelClients(MODEL, Client())
    )
    without_sampler.start_jobs()
    try:
        with pytest.raises(ValueError, match="no sampler"):
            without_sampler.submit(
                TrainingJob(
                    "j",
                    "tinker",
                    without_sampler.base_start,
                    job_data_ref(JobData("d", (task,))),
                    {**method, "rollout": ROLLOUT},
                    scenario="s",
                )
            )
    finally:
        without_sampler.close()
    component = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "b")), SingleModelClients(MODEL, Client(), Sampler())
    )
    component.start_jobs()
    try:
        for items, parameters, message in (
            ((task,), method, "needs the rollout parameter"),
            ((task, trajectory), {**method, "rollout": ROLLOUT}, "both trajectories and tasks"),
            ((trajectory,), {**method, "rollout": ROLLOUT}, "applies only to a job of tasks"),
        ):
            with pytest.raises(ValueError, match=message):
                component.submit(
                    TrainingJob(
                        "j",
                        "tinker",
                        component.base_start,
                        job_data_ref(JobData("d", items)),
                        parameters,
                        scenario="s",
                    )
                )
    finally:
        component.close()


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
def test_a_task_job_waits_for_its_start_sampler_before_the_rollouts(tmp_path, monkeypatch):
    sampler = ColdSampler(cold=2)
    rolled_out_after = []

    def fake_roll_out(tasks, settings, chat, **options):
        rolled_out_after.append(len(sampler.requests))
        return grouped()

    monkeypatch.setattr(component_module, "run_train_tasks", fake_roll_out)
    component = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "state")), SingleModelClients(MODEL, Client(), sampler)
    )
    component.start_jobs()
    try:
        parameters = {"objective": TASK_OBJECTIVE, "rollout": ROLLOUT, "batch_size": 2}
        component.submit(
            TrainingJob(
                "job-0",
                "tinker",
                component.base_start,
                job_data_ref(JobData("d", (harbor_task(tmp_path, "add"),))),
                parameters,
                scenario="s",
            )
        )
        assert finished(component, "job-0").state == "finished"
    finally:
        component.close()

    # Two timed-out warm-up samples and the one that answered, all of one token on the start's sampler: the base
    # model, since the job starts from the default start.
    assert sampler.requests == [(None, {"max_tokens": 1})] * 3
    assert rolled_out_after == [3]


@pytest.mark.integration
def test_a_task_job_without_an_objective_is_refused(tmp_path):
    component = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "state")), SingleModelClients(MODEL, Client(), Sampler())
    )
    try:
        with pytest.raises(ValueError, match="needs the objective parameter"):
            component.check_task_jobs({"rollout": ROLLOUT})
        component.check_task_jobs({"objective": TASK_OBJECTIVE, "rollout": ROLLOUT})
    finally:
        component.close()


@pytest.mark.integration
def test_a_sampler_that_never_answers_fails_the_warm_up_at_its_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(component_module, "SAMPLER_WARM_TIMEOUT_S", 0.0)
    component = TinkerTrainingComponent(
        MODEL,
        TinkerSettings(state_dir=str(tmp_path / "state")),
        SingleModelClients(MODEL, Client(), ColdSampler(cold=5)),
    )
    try:
        with pytest.raises(TimeoutError, match="starting"):
            component.warm_sampler(MODEL, "tinker://base/sampler")
    finally:
        component.close()
