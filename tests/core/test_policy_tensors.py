from __future__ import annotations

from copy import deepcopy

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.protocol.records import AgentRecord, RequestType
from reef.samples import recorded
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


@pytest.mark.property
@given(st.text(max_size=25), st.integers(3, 10000))
@example("answer", 3)
def test_only_recorded_tensors_train_and_numeric_coercion_never_aliases_the_input(answer, token):
    choice = {
        "message": {"role": "assistant", "content": answer},
        "logprobs": {"content": [{"token": answer, "logprob": -0.25}]},
    }
    item = _inference({"messages": [{"role": "user", "content": "hi"}], "response": {"choices": [choice]}})
    sample = make_policy_trajectory(item, 1.0)
    assert all(not sample.training.get(key) for key in ("tokens", "loss_mask", "rollout_log_probs"))
    assert make_multi_turn_policy_trajectory([item], 1.0, source_agent_record_id="r1") is None

    # The backend can spell a token as a float or a boolean. The next prompt repeats it as an int.
    first = _turn("i1", [True, 2.0, token], [True], [-1])
    second = _turn("i2", [1, 2, token, 4, 5.0], [1.0], [-0.5])
    saved = deepcopy([first.payload, second.payload])
    result = make_multi_turn_policy_trajectory([first, second], 1.0, source_agent_record_id="r1")
    assert result is not None
    for name, expected in (
        ("tokens", [1, 2, token, 4, 5]),
        ("loss_mask", [1, 0, 1]),
        ("rollout_log_probs", [-1.0, 0.0, -0.5]),
    ):
        assert result.training[name] == expected
        assert all(type(x) is type(expected[0]) for x in result.training[name])
        result.training[name].clear()
    single = make_policy_trajectory(first, 1.0)
    assert single.training["tokens"] == [1, 2, token]
    single.training["tokens"].append(4)
    assert [first.payload, second.payload] == saved


# Qwen3.5's empty think block with thinking off: <think> \n\n </think> \n\n. The next prompt's history drops it.
EMPTY_THINK = [248068, 271, 248069, 271]
SCAFFOLD_DROPPING_ROLLOUT = [
    _turn("i1", [10, 11, *EMPTY_THINK, 20, 21], [1, 1], [-0.1, -0.2]),
    _turn("i2", [10, 11, 20, 21, 30, *EMPTY_THINK, 40], [1], [-0.3]),
    _turn("i3", [10, 11, 20, 21, 30, 40, 50, *EMPTY_THINK, 60, 61], [1, 1], [-0.4, -0.5]),
]


IDS = st.integers(1, 90)
PROBS = st.integers(-100, 0).map(lambda p: p / 10)
# Each turn has a context increment and sampled rows (chosen id, probability, optional alternative).
TURNS = st.lists(
    st.tuples(
        st.lists(IDS, min_size=1, max_size=4),
        st.lists(st.tuples(IDS, PROBS, st.none() | st.tuples(IDS, PROBS)), min_size=1, max_size=5),
    ),
    min_size=2,
    max_size=6,
)


@pytest.mark.property
@given(TURNS, st.lists(st.integers(99, 250000), max_size=5), st.sampled_from(["all", "partial", "none"]))
@example(
    [([10, 11], [(20, -0.1, (7, -2)), (21, -0.2, None)]), ([30], [(40, -0.3, (9, -1))]), ([31], [(50, -0.4, None)])],
    [],
    "all",
)
@example([([10, 11], [(20, -0.1, (7, -2))]), ([30], [(40, -0.3, None)])], [], "partial")
@example(
    [
        ([10, 11], [(20, -0.1, None), (21, -0.2, None)]),
        ([30], [(40, -0.3, None)]),
        ([50], [(60, -0.4, None), (61, -0.5, None)]),
    ],
    EMPTY_THINK,
    "none",
)
@example([([1], [(3, -0.1, (5, -1))]), ([4], [(6, -0.3, (7, -2))])], [99], "all")
def test_the_sampler_can_drop_each_scaffold_but_the_training_transcript_keeps_every_output_aligned(
    history, scaffold, topk
):
    # Build each call from a visible history without scaffolds. The expected tensor rows
    # are a flat concatenation, independent of the transcript's prefix comparison.
    turns, visible, tokens, mask, probs, rows = [], [], [], [], [], []
    for i, (context, samples) in enumerate(history):
        output, scores, _ = map(list, zip(*samples, strict=True))
        candidates = [([t], [p]) if alt is None else ([t, alt[0]], [p, alt[1]]) for t, p, alt in samples]
        prompt = [*context, *scaffold]
        keep = topk == "all" or (topk == "partial" and i == 0)
        turns.append(
            _turn(
                f"i{i + 1}", [*visible, *prompt, *output], [1] * len(output), scores, topk=candidates if keep else None
            )
        )
        visible.extend([*context, *output])
        tokens.extend([*prompt, *output])
        gap = len(prompt) if i else 0
        mask.extend([0] * gap + [1] * len(output))
        probs.extend([0.0] * gap + scores)
        if topk == "all":
            rows.extend([([], [])] * gap + candidates)
    saved = deepcopy([turn.payload for turn in turns])
    sample = make_multi_turn_policy_trajectory(
        turns, 0.75, source_agent_record_id="report-1", scaffold_tolerance=len(scaffold)
    )
    assert sample is not None
    assert source_record_id(sample) == "report-1" and trajectory_reward(sample) == 0.75
    assert sample.training == {
        "tokens": tokens,
        "loss_mask": mask,
        "rollout_log_probs": probs,
        "artifact_id": "artifact-1",
        "turn_count": len(turns),
        "topk_indices": [ids for ids, _ in rows],
        "topk_log_probs": [values for _, values in rows],
    }
    if scaffold:
        assert (
            make_multi_turn_policy_trajectory(
                turns, 0.75, source_agent_record_id="report-1", scaffold_tolerance=len(scaffold) - 1
            )
            is None
        )
    if rows:
        sample.training["topk_indices"][0].clear()
        sample.training["topk_log_probs"][0].clear()
    assert [turn.payload for turn in turns] == saved


@pytest.mark.property
@given(st.lists(st.integers(6, 90), min_size=1, max_size=8), st.lists(st.integers(100, 999), min_size=1, max_size=8))
@example([30], EMPTY_THINK)
def test_realignment_masks_every_replacement_and_keeps_subsequent_rows_at_their_new_positions(replacement, scaffold):
    first = _turn("i1", [1, 2, 3], [1], [-0.3], topk=[([3, 5], [-0.3, -1])])
    tokens = [1, 2, *replacement, 4, 5]
    second = _turn("i2", tokens, [1, 0], [-0.4, -0.5], topk=[([4, 6], [-0.4, -1]), ([5], [-0.5])])
    result = make_multi_turn_policy_trajectory(
        [first, second], 0.75, source_agent_record_id="report-1", realign_threshold=1
    )
    width = len(replacement)
    assert result is not None and source_record_id(result) == "report-1" and trajectory_reward(result) == 0.75
    assert result.training == {
        "tokens": tokens,
        "loss_mask": [0] * width + [1, 0],
        "rollout_log_probs": [0.0] * width + [-0.4, -0.5],
        "artifact_id": "artifact-1",
        "turn_count": 2,
        "topk_indices": [[]] * width + [[4, 6], [5]],
        "topk_log_probs": [[]] * width + [[-0.4, -1], [-0.5]],
    }

    # The next prompt trims the first output's newline too. Its whole response becomes context.
    turns = [
        _turn("i1", [10, *scaffold, 20, 198], [1, 1], [-0.1, -0.2]),
        _turn("i2", [10, 20, 30, *scaffold, 40], [1], [-0.3]),
        _turn("i3", [10, 20, 30, 40, 50, *scaffold, 60], [1], [-0.4]),
    ]
    sample = make_multi_turn_policy_trajectory(turns, 0.75, source_agent_record_id="report-1", scaffold_tolerance=8)
    gap = len(scaffold) + 1
    assert sample is not None and source_record_id(sample) == "report-1" and trajectory_reward(sample) == 0.75
    assert sample.training == {
        "tokens": [10, 20, 30, *scaffold, 40, 50, *scaffold, 60],
        "loss_mask": [0, 0, 1] + [0] * gap + [1],
        "rollout_log_probs": [0.0, 0.0, -0.3] + [0.0] * gap + [-0.4],
        "artifact_id": "artifact-1",
        "turn_count": 3,
        "topk_indices": [],
        "topk_log_probs": [],
    }


@pytest.mark.property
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
    for reward in (-1.0, 0.0, 1.0):
        assert make_multi_turn_policy_trajectory(turns, reward, source_agent_record_id="report-1", **limits) is None


@pytest.mark.property
@given(st.lists(IDS, min_size=1, max_size=7))
@example([1, 2])
def test_only_complete_rollouts_reach_encoding_even_after_repeated_failed_attempts(prompt):
    with pytest.MonkeyPatch.context() as patch:
        check_encoding(patch, prompt)


def check_encoding(monkeypatch: pytest.MonkeyPatch, prompt: list[int]) -> None:
    encoded: list[list[str]] = []
    make_trajectory = recorded.make_trajectory

    def _counted_trajectory(records, reward):
        encoded.append([record.agent_record_id for record in records])
        return make_trajectory(records, reward)

    monkeypatch.setattr(recorded, "make_trajectory", _counted_trajectory)
    first = _turn("i1", [*prompt, 3], [1], [-0.3])
    second = _turn("i2", [*prompt, 3, 4, 5], [1], [-0.4])
    assert make_multi_turn_policy_trajectory([first, second], 1.0, source_agent_record_id="r1") is not None
    assert encoded == [["i1", "i2"]]

    encoded.clear()
    for last in (
        _turn("fork", [99, *prompt[1:], 3, 4, 5], [1], [-0.4]),
        _turn("no-prompt", [5], [1], [-0.4]),
        _turn("not-finite", [*prompt, 3, 4, 5], [1], [float("nan")]),
        _turn("no-log-probs", [*prompt, 3, 4, 5], [1], []),
        _turn("other-artifact", [*prompt, 3, 4, 5], [1], [-0.4], artifact_id="artifact-2"),
    ):
        assert make_multi_turn_policy_trajectory([first, last], 1.0, source_agent_record_id="r1") is None
    assert encoded == []
    assert make_multi_turn_policy_trajectory([first, second], 1.0, source_agent_record_id="r1") is not None
    assert encoded == [["i1", "i2"]]


@pytest.mark.property
def test_realignment_depends_on_the_first_difference_even_if_later_tokens_change() -> None:
    for length in range(4, 13):
        history = list(range(100, 100 + length))
        previous = _turn("i1", history, [1] * (length - 2), [-0.1] * (length - 2))
        for drift in range(3, length):
            for width in {1, length - drift}:
                rewritten = [*history[:drift], *([7] * width), *history[drift + width :], 5]
                turns = [previous, _turn("i2", rewritten, [1], [-0.4])]
                required = length - drift
                for threshold in (required - 1, required, required + 1):
                    sample = make_multi_turn_policy_trajectory(
                        turns, 1.0, source_agent_record_id="r1", realign_threshold=threshold
                    )
                    if threshold < required:
                        assert sample is None, (length, drift, width)
                    else:
                        assert sample is not None and sample.training["tokens"] == rewritten
