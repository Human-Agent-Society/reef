from __future__ import annotations

import pytest

from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.inference.api.served_models import provider_response
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.recorded import make_multi_turn_policy_trajectory, make_policy_trajectory


def _inference(payload) -> AgentRecord:
    return AgentRecord.create(
        scenario="s", request_type=RequestType.INFERENCE, payload=payload, artifact_id=payload.get("artifact_id")
    )


def _turn(
    agent_record_id: str,
    tokens: list[int],
    loss_mask: list[int],
    log_probs: list[float],
    *,
    artifact_id: str = "artifact-1",
    topk: list[tuple[list[int], list[float]]] | None = None,
) -> AgentRecord:
    training = {
        "tokens": tokens,
        "loss_mask": loss_mask,
        "rollout_log_probs": log_probs,
        "artifact_id": artifact_id,
    }
    if topk is not None:
        training["topk_indices"] = [ids for ids, _ in topk]
        training["topk_log_probs"] = [values for _, values in topk]
    return AgentRecord.create(
        scenario="s",
        request_type=RequestType.INFERENCE,
        agent_record_id=agent_record_id,
        payload={"response": {"training": training}},
    )


@pytest.mark.unit
def test_policy_sample_uses_engine_native_response_training() -> None:
    item = _inference(
        {
            "response": {
                "training": {
                    "tokens": [10, 11, 20],
                    "loss_mask": [1],
                    "rollout_log_probs": [-0.25],
                    "artifact_id": "artifact-1",
                }
            }
        }
    )

    sample = make_policy_trajectory(item, 1.0)

    assert tuple(sample.training.get("tokens", [])) == (10, 11, 20)
    assert tuple(sample.training.get("loss_mask", [])) == (1,)
    assert tuple(sample.training.get("rollout_log_probs", [])) == (-0.25,)
    assert sample.training.get("artifact_id", None) == "artifact-1"
    assert sample.training.get("turn_count", 1) == 1


@pytest.mark.unit
def test_policy_sample_does_not_reconstruct_ids_from_chat_logprobs() -> None:
    item = _inference(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "response": {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "answer"},
                        "logprobs": {"content": [{"token": "answer", "logprob": -0.25}]},
                    }
                ]
            },
        }
    )

    sample = make_policy_trajectory(item, 1.0)

    assert tuple(sample.training.get("tokens", [])) == ()
    assert tuple(sample.training.get("loss_mask", [])) == ()
    assert tuple(sample.training.get("rollout_log_probs", [])) == ()


@pytest.mark.unit
def test_provider_response_drops_the_training_block() -> None:
    response = {
        "choices": [{"message": {"content": "answer"}}],
        "training": {
            "tokens": [10, 20],
            "loss_mask": [1],
            "rollout_log_probs": [-0.25],
        },
    }

    answered = provider_response(response)

    assert "training" not in answered
    assert response["training"]["rollout_log_probs"] == [-0.25]


# Qwen3.5's empty think block with thinking off: <think> \n\n </think> \n\n. The next prompt's history drops it.
EMPTY_THINK = [248068, 271, 248069, 271]
SCAFFOLD_DROPPING_ROLLOUT = [
    _turn("i1", [10, 11, *EMPTY_THINK, 20, 21], [1, 1], [-0.1, -0.2]),
    _turn("i2", [10, 11, 20, 21, 30, *EMPTY_THINK, 40], [1], [-0.3]),
    _turn("i3", [10, 11, 20, 21, 30, 40, 50, *EMPTY_THINK, 60, 61], [1, 1], [-0.4, -0.5]),
]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("turns", "limits", "tokens", "loss_mask", "log_probs", "topk"),
    [
        pytest.param(
            [
                _turn("i1", [10, 11, 20, 21], [1, 1], [-0.1, -0.2], topk=[([20, 7], [-0.1, -2]), ([21], [-0.2])]),
                _turn("i2", [10, 11, 20, 21, 30, 40], [1], [-0.3], topk=[([40, 9], [-0.3, -1])]),
                _turn("i3", [10, 11, 20, 21, 30, 40, 31, 50], [1], [-0.4], topk=[([50], [-0.4])]),
            ],
            {},
            [10, 11, 20, 21, 30, 40, 31, 50],
            [1, 1, 0, 1, 0, 1],
            [-0.1, -0.2, 0.0, -0.3, 0.0, -0.4],
            [([20, 7], [-0.1, -2]), ([21], [-0.2]), ([], []), ([40, 9], [-0.3, -1]), ([], []), ([50], [-0.4])],
            id="linear history",
        ),
        pytest.param(
            [
                _turn("i1", [10, 11, 20], [1], [-0.1], topk=[([20, 7], [-0.1, -2])]),
                _turn("i2", [10, 11, 20, 30, 40], [1], [-0.3]),
            ],
            {},
            [10, 11, 20, 30, 40],
            [1, 0, 1],
            [-0.1, 0.0, -0.3],
            [],
            id="a turn without top-k rows drops them for all turns",
        ),
        pytest.param(
            # The threshold counts the replaced token 3, not the new output.
            [
                _turn("i1", [1, 2, 3], [1], [-0.3], topk=[([3, 5], [-0.3, -1])]),
                _turn("i2", [1, 2, 30, 4, 5], [1, 0], [-0.4, -0.5], topk=[([4, 6], [-0.4, -1]), ([5], [-0.5])]),
            ],
            {"realign_threshold": 1},
            [1, 2, 30, 4, 5],
            [0, 1, 0],
            [0.0, -0.4, -0.5],
            [([], []), ([4, 6], [-0.4, -1]), ([5], [-0.5])],
            id="a drifted output realigns as masked context",
        ),
        pytest.param(
            # Turn 3's prompt lacks both scaffolds that the transcript keeps: each prompt is compared with the previous
            # call, so it still extends.
            SCAFFOLD_DROPPING_ROLLOUT,
            {"scaffold_tolerance": 4},
            [10, 11, *EMPTY_THINK, 20, 21, 30, *EMPTY_THINK, 40, 50, *EMPTY_THINK, 60, 61],
            [1, 1, *[0] * 5, 1, *[0] * 5, 1, 1],
            [-0.1, -0.2, *[0.0] * 5, -0.3, *[0.0] * 5, -0.4, -0.5],
            [],
            id="a dropped scaffold stays and every output trains",
        ),
        pytest.param(
            [
                _turn("i1", [1, 99, 3], [1], [-0.1], topk=[([3, 5], [-0.1, -1])]),
                _turn("i2", [1, 3, 4, 99, 6], [1], [-0.3], topk=[([6, 7], [-0.3, -2])]),
            ],
            {"scaffold_tolerance": 1},
            [1, 99, 3, 4, 99, 6],
            [1, 0, 0, 1],
            [-0.1, 0.0, 0.0, -0.3],
            [([3, 5], [-0.1, -1]), ([], []), ([], []), ([6, 7], [-0.3, -2])],
            id="top-k rows stay aligned around a scaffold",
        ),
        pytest.param(
            # The history also trimmed the trailing newline 198 of turn 1's output. The mask starts after turn 1's
            # prompt.
            [
                _turn("i1", [10, *EMPTY_THINK, 20, 198], [1, 1], [-0.1, -0.2]),
                _turn("i2", [10, 20, 30, *EMPTY_THINK, 40], [1], [-0.3]),
                _turn("i3", [10, 20, 30, 40, 50, *EMPTY_THINK, 60], [1], [-0.4]),
            ],
            {"scaffold_tolerance": 8},
            [10, 20, 30, *EMPTY_THINK, 40, 50, *EMPTY_THINK, 60],
            [0, 0, 1, 0, 0, 0, 0, 0, 1],
            [0.0, 0.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0, -0.4],
            [],
            id="a drifted output is masked and the other turns train",
        ),
    ],
)
def test_the_calls_of_a_rollout_become_one_sample(turns, limits, tokens, loss_mask, log_probs, topk) -> None:
    sample = make_multi_turn_policy_trajectory(turns, 0.75, source_agent_record_id="report-1", **limits)

    assert sample is not None
    assert source_record_id(sample) == "report-1" and trajectory_reward(sample) == 0.75
    assert sample.training == {
        "tokens": tokens,
        "loss_mask": loss_mask,
        "rollout_log_probs": log_probs,
        "artifact_id": "artifact-1",
        "turn_count": len(turns),
        "topk_indices": [ids for ids, _ in topk],
        "topk_log_probs": [values for _, values in topk],
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("turns", "limits"),
    [
        pytest.param(
            [_turn("i1", [1, 2, 3], [1], [-0.3]), _turn("i2", [1, 9, 3, 4], [1], [-0.4])], {}, id="another prompt"
        ),
        pytest.param(
            [
                _turn("i1", [1, 2, 3], [1], [-0.3]),
                _turn("i2", [1, 2, 3, 4], [1], [-0.4], artifact_id="artifact-2"),
            ],
            {},
            id="two artifacts",
        ),
        pytest.param(
            [
                _turn("i1", [1, 2, 3, 4, 5], [1, 1, 1], [-0.1, -0.2, -0.3]),
                _turn("i2", [1, 2, 30, 40, 50, 6], [1], [-0.4]),
            ],
            {"realign_threshold": 2},
            id="more replaced tokens than the threshold",
        ),
        pytest.param([_turn("i1", [1, 2], [0], [-0.1])], {}, id="no trained token"),
        pytest.param(SCAFFOLD_DROPPING_ROLLOUT, {"scaffold_tolerance": 3}, id="a scaffold over the tolerance"),
        pytest.param(SCAFFOLD_DROPPING_ROLLOUT, {}, id="a dropped scaffold with the default tolerance"),
        pytest.param(
            # Turn 2's prompt dropped scaffold 99, which the transcript keeps. Turn 3's prompt then rewrites the
            # history before it, which the transcript cannot realign.
            [
                _turn("i1", [1, 2, 99, 3], [1], [-0.1]),
                _turn("i2", [1, 2, 3, 4, 99, 5], [1], [-0.2]),
                _turn("i3", [1, 7, 3, 4, 5, 6, 99, 8], [1], [-0.3]),
            ],
            {"scaffold_tolerance": 4},
            id="drift into a dropped scaffold",
        ),
    ],
)
def test_a_rollout_that_forks_or_trains_nothing_gives_no_sample(turns, limits) -> None:
    assert make_multi_turn_policy_trajectory(turns, 1.0, source_agent_record_id="report-1", **limits) is None
