"""Score centering on the Spindle full-parameter component: the option, the rollouts' top-k capture and the loss."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

import pytest

from reef.core.errors import DeployConfigError
from reef.integration.tinker.sampling import SampleResult, TinkerSampler
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.samples import TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.spindle_backend.component import SpindleFullTrainingComponent
from reef.train.spindle_backend.settings import SpindleFullSettings
from reef.train.step_scheduling import StepScheduling
from reef.train.task_rollouts import ROLLOUT_ID_HEADER, ChatEndpoint, RolloutTokens, TaskJobRollouts
from reef.train.tinker_backend import component as component_module
from reef.train.tinker_backend.launch import service_settings
from reef.train.tinker_backend.objectives.base import MatrixInput, TokenRow
from reef.train.tinker_backend.objectives.losses import UNTRAINED_LOGPROB, CrossEntropyLoss, ScoreCenteredLoss
from reef.train.tinker_backend.preparation import prepare_tinker_job
from reef.train.tinker_backend.rollouts import SamplerChat
from reef.train.tinker_backend.settings import ScoreCentering
from tests.support.job_data import job_data_ref
from tests.support.spindle import BASE, MODEL, RELEASES, SPINDLE, Exporter, SpindleClient, settings

CENTERING = ScoreCentering(top_k=2, min_tail_mass=1e-6, weight_low=1.0, weight_high=1.0)
HEADS = {"topk_indices": [[7, 3, 4], [8, 1, 2]], "topk_log_probs": [[-0.1, -2.5, -3.0], [-0.2, -2.0, -4.0]]}


def trajectory(group: str = "g", reward: float = 1.0, **training: object) -> TrajectorySample:
    values = {"tokens": [1, 2, 3, 7, 8], "loss_mask": [1, 1], "rollout_log_probs": [-0.1, -0.2], **training}
    return TrajectorySample(
        {
            "schema_version": "ATIF-v1.6",
            "agent": {"name": "a"},
            "steps": [{"step_id": 1}],
            "extra": {"reef": {"training": values, "reward": reward}},
        },
        group_id=group,
    )


def prepare(objective: str, *items: TrajectorySample):
    return prepare_tinker_job(
        JobData("d", items),
        objective,
        {},
        StepScheduling(),
        batch_size=len(items),
        kl_coef=0.0,
        score_centering=CENTERING,
    )


@pytest.mark.integration
def test_the_option_is_off_by_default_and_parses_from_training_options(tmp_path):
    assert settings(tmp_path).score_centering_settings is None
    parsed = service_settings(
        {
            "state-dir": str(tmp_path / "state"),
            "base-url": SPINDLE,
            "base": BASE,
            "release-repo": RELEASES,
            "score-centering": "true",
            "score-centering-top-k": "64",
            "score-centering-weight-low": "0",
            "score-centering-weight-high": "2",
        },
        SpindleFullSettings,
    )
    assert parsed.score_centering_settings == ScoreCentering(64, 1e-6, 0.0, 2.0)

    # The parsed width cuts off the 65th column in the actual training inputs.
    ids = list(range(65))
    scores = [float(-5 - i) for i in ids]
    items = tuple(
        trajectory(reward=reward, topk_indices=[ids, ids], topk_log_probs=[scores, scores]) for reward in (0.0, 1.0)
    )
    job = prepare_tinker_job(
        JobData("d", items),
        "group_mean_baseline",
        {},
        StepScheduling(),
        batch_size=2,
        kl_coef=0.0,
        score_centering=parsed.score_centering_settings,
    )
    assert isinstance(job.loss, ScoreCenteredLoss)
    assert job.loss.loss_fn_config["clip_low_threshold"] == 0.0
    assert job.loss.loss_fn_config["clip_high_threshold"] == 2.0
    for inputs in job.loss.inputs(job.steps[0], [], kl_coef=0.0):
        assert inputs["sampler_topk_token_ids"].rows[-2:] == (tuple(ids[:64]),) * 2
        assert inputs["sampler_topk_logprobs"].rows[-2:] == (tuple(scores[:64]),) * 2


@pytest.mark.property
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"score-centering-top-k": "0"}, "top_k must be a positive int"),
        ({"score-centering-min-tail-mass": "1"}, r"min_tail_mass must be in \(0, 1\)"),
        ({"score-centering-weight-low": "2"}, "0 <= low <= high"),
        ({"score-centering-weight-high": "0", "score-centering-weight-low": "0"}, "high > 0"),
    ],
)
def test_invalid_score_centering_values_are_refused_even_when_it_is_off(tmp_path, options, message):
    values = {"state-dir": str(tmp_path / "state"), "base-url": SPINDLE, "base": BASE, "release-repo": RELEASES}
    for enabled in ("true", "false"):
        with pytest.raises(DeployConfigError, match=message):
            service_settings({**values, **options, "score-centering": enabled}, SpindleFullSettings)


@pytest.mark.integration
def test_score_centering_keeps_sampler_heads_aligned_with_the_trained_tokens():
    first = trajectory(
        tokens=[1, 2, 3, 7, 8, 9],
        loss_mask=[1, 0, 1],
        rollout_log_probs=[-0.1, 0.0, -0.3],
        topk_indices=[[7, 3, 4], [], [9, 5]],
        topk_log_probs=[[-0.1, -2.5, -3.0], [], [-0.3, -1.0]],
    )
    centered = prepare("group_mean_baseline", first, trajectory(reward=0.0, **HEADS))
    assert isinstance(centered.loss, ScoreCenteredLoss)
    (step,) = centered.steps
    assert step[1].topk_indices == ((7, 3, 4), (8, 1, 2))
    inputs, other = centered.loss.inputs(step, [], kl_coef=0.0)

    assert centered.loss.loss_fn == "cispo"
    assert centered.loss.loss_fn_config == {
        "score_centering": 1.0,
        "score_centering_min_tail_mass": 1e-6,
        "clip_low_threshold": 1.0,
        "clip_high_threshold": 1.0,
    }
    # The group mean is 0.5. Prompt and masked positions carry no advantage or sampler head.
    assert inputs["weights"] == [0.0, 0.0, 1.0, 0.0, 1.0]
    assert inputs["advantages"] == [0.0, 0.0, 0.5, 0.0, 0.5]
    assert inputs["sampler_topk_token_ids"] == MatrixInput(((0, 0), (0, 0), (7, 3), (0, 0), (9, 5)), "int64")
    empty = (UNTRAINED_LOGPROB, UNTRAINED_LOGPROB)
    assert inputs["sampler_topk_logprobs"] == MatrixInput((empty, empty, (-0.1, -2.5), empty, (-0.3, -1.0)), "float32")
    assert other["advantages"] == [0.0, 0.0, -0.5, -0.5]
    assert other["sampler_topk_token_ids"].rows[-2:] == ((7, 3), (8, 1))


@pytest.mark.property
def test_a_short_sampler_head_is_fatal_exactly_at_a_trained_position():
    loss = ScoreCenteredLoss(CENTERING)
    for position in range(3):
        for width in (0, 1, 2, 3):
            heads = tuple((7, 4, 3)[:width] if i == position else (7, 4) for i in range(3))
            scores = tuple((-0.1, -1.2, -2.1)[: len(head)] for head in heads)
            for trained in (0, 1):
                mask = tuple(trained if i == position else 1 for i in range(3))
                row = TokenRow((1, 7, 7, 7), mask, (-0.1,) * 3, 1.0, heads, scores)
                if trained and width < 2:
                    with pytest.raises(ValueError, match="reads 2 sampler log probabilities per trained token"):
                        loss.inputs([row], [], kl_coef=0.0)
                else:
                    (inputs,) = loss.inputs([row], [], kl_coef=0.0)
                    assert inputs["weights"] == list(mask)
                    assert inputs["sampler_topk_token_ids"].rows == tuple(
                        (7, 4) if active else (0, 0) for active in mask
                    )


@pytest.mark.integration
def test_score_centering_leaves_sft_alone_and_rejects_incompatible_jobs():
    rewards = (1.0, 0.5, 0.0)
    complete = [trajectory(reward=reward, **HEADS) for reward in rewards]
    with pytest.raises(ValueError, match="importance_sampling family only, not 'tttd'"):
        prepare("tttd", *complete)
    # Remove each capture in turn. Only the policy loss requires it, regardless of reward.
    for i, reward in enumerate(rewards):
        samples = complete.copy()
        samples[i] = trajectory(reward=reward)
        job = prepare("sft", *samples)
        assert isinstance(job.loss, CrossEntropyLoss)
        assert job.loss.inputs(job.steps[0], [], kl_coef=0.0) == [
            {"target_tokens": [2, 3, 7, 8], "weights": [0.0, 0.0, 1.0, 1.0]}
        ] * len(samples)
        with pytest.raises(ValueError, match="needs the sampler's top-k log probabilities of every response token"):
            prepare("group_mean_baseline", *samples)
    restored = prepare("group_mean_baseline", *complete)
    assert isinstance(restored.loss, ScoreCenteredLoss)
    assert [row.advantage for row in restored.steps[0]] == [0.5, 0.0, -0.5]


class TopkSampler(TinkerSampler):
    def __init__(self) -> None:
        self.widths: list[int] = []

    def render(self, messages, *, template_kwargs):
        return [1, 2, 3]

    def decode(self, tokens, *, skip_special_tokens=True):
        return "done"

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        self.widths.append(topk_logprobs)
        return SampleResult((7,), (-0.1,), "stop", (((7, -0.1), (3, -2.5)),))

    def close(self):
        return


def chat(endpoint, **sampling: object):
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], **sampling})
    request = urllib.request.Request(
        f"{endpoint.url}/v1/chat/completions", data=body.encode(), headers={ROLLOUT_ID_HEADER: "r1"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


@pytest.mark.integration
def test_untruncated_sampler_heads_survive_http_capture_and_score_centering():
    sampler = TopkSampler()
    with ChatEndpoint(
        SamplerChat(sampler, None, model=MODEL, runtime_load_id="tinker:base", topk_logprobs=2)
    ) as endpoint:
        endpoint.captures.open("r1")
        first = chat(endpoint, temperature=1.0, top_p=1.0, top_k=-1)
        for options in ({"temperature": 0.7}, {"top_p": 0.9}, {"top_k": 2}):
            with pytest.raises(urllib.error.HTTPError) as refused:
                chat(endpoint, **options)
            assert refused.value.code == 400
        retry = chat(endpoint)
        captures = endpoint.captures.close("r1")

    assert list(captures) == [first["id"], retry["id"]]
    assert sampler.widths == [2, 2]
    for response in (first, retry):
        assert "training" not in response
        training = captures[response["id"]]
        assert (training["topk_indices"], training["topk_log_probs"]) == ([[7, 3]], [[-0.1, -2.5]])
        assert training["runtime_load_id"] == "tinker:base"
        assert training["response_message"] == response["choices"][0]["message"]
    batch = prepare(
        "group_mean_baseline",
        trajectory(reward=1.0, **captures[first["id"]]),
        trajectory(reward=0.0, **captures[retry["id"]]),
    )
    (winner, loser) = batch.steps[0]
    a, b = batch.loss.inputs([winner, loser], [], kl_coef=0.0)
    assert a["advantages"][-1] == -b["advantages"][-1] == 0.5
    for row in (a, b):
        assert row["sampler_topk_token_ids"].rows[-1] == (7, 3)
        assert row["sampler_topk_logprobs"].rows[-1] == (-0.1, -2.5)


@pytest.mark.property
def test_a_sample_needs_one_head_row_of_one_width_per_token():
    for count in range(1, 5):
        for rows in range(1, 5):
            arguments = ((7,) * count, (-0.1,) * count, "stop", (((7, -0.1),),) * rows)
            if rows == count:
                SampleResult(*arguments)
            else:
                with pytest.raises(ValueError, match="one width for every sampled token"):
                    SampleResult(*arguments)
    with pytest.raises(ValueError, match="distinct and non-negative"):
        SampleResult((7,), (-0.1,), "stop", (((7, -0.1), (7, -2.0)),))


class Client(SpindleClient):
    def __init__(self) -> None:
        super().__init__()
        self.losses: list[object] = []

    def train(self, start, steps, loss, learning_rates, *, kl_coef):
        self.losses.append(loss)
        return super().train(start, steps, loss, learning_rates, kl_coef=kl_coef)


@pytest.mark.integration
def test_a_task_job_samples_the_head_and_trains_score_centered_cispo(tmp_path, monkeypatch):
    widths = []

    def fake_roll_out(tasks, settings, rollout_chat, **options):
        widths.append(rollout_chat.topk_logprobs)
        samples = (trajectory("add", 1.0, **HEADS), trajectory("add", 0.0, **HEADS))
        tokens = tuple(RolloutTokens("add", 2, 2, assembled=True) for _ in samples)
        return TaskJobRollouts(
            samples, RolloutScores((("add", (RolloutScore.scored(1.0), RolloutScore.scored(0.0))),)), tokens
        )

    monkeypatch.setattr(component_module, "run_train_tasks", fake_roll_out)
    client = Client()
    component = SpindleFullTrainingComponent(
        MODEL,
        settings(tmp_path, score_centering=True, score_centering_top_k=3),
        client,
        Exporter(),
        sampler=client,
    )
    component.start_jobs()
    try:
        task = tmp_path / "add"
        task.mkdir()
        (task / "task.toml").write_text('version = "1.0"\n')
        parameters = {
            "objective": "group_mean_baseline",
            "rollout": {"rollouts_per_task": 2},
            "batch_size": 2,
        }
        component.submit(
            TrainingJob(
                "job-0",
                component.facts.name,
                component.base_start,
                job_data_ref(JobData("d", (TaskSample(task, metadata={"task": {"name": "add"}}),))),
                parameters,
                scenario="s",
            )
        )
        deadline = time.monotonic() + 10
        while (status := component.status("job-0")).state == "running":
            assert time.monotonic() < deadline, status
            time.sleep(0.01)
    finally:
        component.close()

    assert status.state == "finished", status
    assert widths == [3]
    (loss,) = client.losses
    assert isinstance(loss, ScoreCenteredLoss) and loss.sampler_topk == 3
