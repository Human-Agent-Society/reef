from __future__ import annotations

import re
from copy import deepcopy

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import group_attempts
from reef.samples import recorded
from reef.samples.recorded import make_policy_rows, make_policy_trajectory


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
    with pytest.raises(ValueError, match="must name one artifact"):
        make_policy_rows([item], 1.0, source_agent_record_id="r1")

    # The backend can spell a token as a float or a boolean. The next prompt repeats it as an int.
    first = _turn("i1", [True, 2.0, token], [True], [-1])
    second = _turn("i2", [1, 2, token, 4, 5.0], [1.0], [-0.5])
    saved = deepcopy([first.payload, second.payload])
    (result,) = make_policy_rows([first, second], 1.0, source_agent_record_id="r1")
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
    (sample,) = make_policy_rows(turns, 0.75, source_agent_record_id="report-1", scaffold_tolerance=len(scaffold))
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
        split = make_policy_rows(turns, 0.75, source_agent_record_id="report-1", scaffold_tolerance=len(scaffold) - 1)
        assert [row.training["tokens"] for row in split] == [
            turn.payload["response"]["training"]["tokens"] for turn in turns
        ]
    if rows:
        sample.training["topk_indices"][0].clear()
        sample.training["topk_log_probs"][0].clear()
    assert [turn.payload for turn in turns] == saved


@pytest.mark.property
@given(
    st.lists(st.tuples(st.booleans(), st.lists(IDS, min_size=1, max_size=4)), min_size=1, max_size=7),
    st.booleans(),
)
@example([(True, [20, 21])], False)
@example([(False, [20]), (True, [21]), (False, [22]), (True, [23, 24])], True)
def test_every_sampled_token_trains_once_behind_the_prompt_that_its_sampler_read(calls, topk):
    """Each call either extends the conversation or rewrites it from the first token, as a compacted history does."""
    turns, prompts, history, starts = [], [], [1000], []
    for index, (rewrites, output) in enumerate(calls):
        history = [2000 + index] if rewrites else [*history, 3000 + index]
        if rewrites or not index:
            starts.append(index)
        prompts.append(history)
        scores = [-(index + 1) / 10] * len(output)
        heads = [([token], [score]) for token, score in zip(output, scores, strict=True)] if topk else None
        history = [*history, *output]
        turns.append(_turn(f"i{index}", history, [1] * len(output), scores, topk=heads))

    rows = make_policy_rows(turns, 0.5, source_agent_record_id="r1")

    trained = []
    for row in rows:
        training = row.training
        prompt_length = len(training["tokens"]) - len(training["loss_mask"])
        heads = training["topk_indices"] or [None] * len(training["loss_mask"])
        columns = zip(training["loss_mask"], training["rollout_log_probs"], heads, strict=True)
        for position, (mask, log_prob, head) in enumerate(columns, start=prompt_length):
            if mask:
                trained.append((training["tokens"][:position], training["tokens"][position], log_prob))
                assert head == ([training["tokens"][position]] if topk else None)
            else:
                assert log_prob == 0.0 and not head
    assert trained == [
        ([*prompt, *output[:offset]], token, -(index + 1) / 10)
        for index, (prompt, (_, output)) in enumerate(zip(prompts, calls, strict=True))
        for offset, token in enumerate(output)
    ]
    # The rows are one attempt with one reward, and each holds its own calls.
    assert group_attempts(rows) == (rows,)
    assert {(source_record_id(row), trajectory_reward(row)) for row in rows} == {("r1", 0.5)}
    assert [row.training["turn_count"] for row in rows] == [
        end - start for start, end in zip(starts, [*starts[1:], len(calls)], strict=True)
    ]
    assert ("segment" in rows[0].training) == (len(rows) > 1)


@pytest.mark.parametrize(
    ("turns", "tolerance", "rows"),
    [
        pytest.param(
            [_turn("i1", [1, 2, 3, 4], [1, 1], [-0.3, -0.4]), _turn("i2", [1, 2, 4, 5, 6], [1], [-0.5])],
            8,
            [([1, 2, 3, 4], [1, 1]), ([1, 2, 4, 5, 6], [1])],
            id="the template drops earlier thinking",
        ),
        pytest.param(
            [_turn("i1", [1, 2, 99, 3], [1], [-0.3]), _turn("i2", [1, 2, 4], [1], [-0.4])],
            8,
            [([1, 2, 99, 3], [1]), ([1, 2, 4], [1])],
            id="a shorter prompt",
        ),
        pytest.param(
            # Turn 2 dropped scaffold 99, which the row keeps. Turn 3 then rewrites the history before it.
            [
                _turn("i1", [1, 2, 99, 3], [1], [-0.1]),
                _turn("i2", [1, 2, 3, 4, 99, 5], [1], [-0.2]),
                _turn("i3", [1, 7, 3, 4, 5, 6, 99, 8], [1], [-0.3]),
            ],
            4,
            [([1, 2, 99, 3, 4, 99, 5], [1, 0, 0, 1]), ([1, 7, 3, 4, 5, 6, 99, 8], [1])],
            id="a rewrite after a dropped scaffold",
        ),
        pytest.param(
            [
                _turn("i1", [10, *EMPTY_THINK, 20, 198], [1, 1], [-0.1, -0.2]),
                _turn("i2", [10, 20, 30, *EMPTY_THINK, 40], [1], [-0.3]),
                _turn("i3", [10, 20, 30, 40, 50, *EMPTY_THINK, 60], [1], [-0.4]),
            ],
            8,
            [
                ([10, *EMPTY_THINK, 20, 198], [1, 1]),
                ([10, 20, 30, *EMPTY_THINK, 40, 50, *EMPTY_THINK, 60], [1, 0, 0, 0, 0, 0, 1]),
            ],
            id="a history that trims the reply",
        ),
    ],
)
def test_a_call_that_does_not_continue_the_row_starts_one_with_its_full_prompt(turns, tolerance, rows) -> None:
    made = make_policy_rows(turns, 1.0, source_agent_record_id="r1", scaffold_tolerance=tolerance)
    assert [(row.training["tokens"], row.training["loss_mask"]) for row in made] == rows
    assert [row.training["segment"] for row in made] == [{"index": i, "count": len(rows)} for i in range(len(rows))]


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
    assert len(make_policy_rows([first, second], 1.0, source_agent_record_id="r1")) == 1
    assert encoded == [["i1", "i2"]]

    encoded.clear()
    for last, message in (
        (_turn("no-prompt", [5], [1], [-0.4]), "call 1 of the rollout has no tensors"),
        (_turn("not-finite", [*prompt, 3, 4, 5], [1], [float("nan")]), "call 1 of the rollout has no tensors"),
        (_turn("no-log-probs", [*prompt, 3, 4, 5], [1], []), "only some model calls"),
        (_turn("other-artifact", [*prompt, 3, 4, 5], [1], [-0.4], artifact_id="artifact-2"), "one artifact"),
    ):
        with pytest.raises(ValueError, match=message):
            make_policy_rows([first, last], 1.0, source_agent_record_id="r1")
    for turns, reward, message in (
        ([], 1.0, "at least one model call"),
        ([first], float("inf"), "a finite reward"),
        ([_turn("masked", [1, 2], [0], [-0.1])], 1.0, "no token of the rollout trains"),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            make_policy_rows(turns, reward, source_agent_record_id="r1")
    assert encoded == []
    # Each row encodes its own calls.
    fork = _turn("fork", [99, *prompt[1:], 3, 4, 5], [1], [-0.4])
    assert len(make_policy_rows([first, second, fork], 1.0, source_agent_record_id="r1")) == 2
    assert encoded == [["i1", "i2"], ["fork"]]
