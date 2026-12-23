"""The PRM judge of the recipe directory (``recipe/src/prm.py``): its prompts, its parsers and its hint rules."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

PRM = Path(__file__).resolve().parents[3] / "recipes" / "openclawrl" / "recipe" / "src" / "prm.py"


@pytest.fixture(scope="module")
def prm() -> ModuleType:
    spec = importlib.util.spec_from_file_location("openclawrl_recipe_prm", PRM)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_system_prompts_are_those_of_the_reference_verbatim(prm: ModuleType) -> None:
    digests = [
        hashlib.sha256(prompt.encode()).hexdigest()
        for prompt in (prm.JUDGE_SYSTEM_PROMPT, prm.HINT_JUDGE_SYSTEM_PROMPT)
    ]
    assert digests == [
        "9b929a01f6b8e3372f27314c93a39e8083c0ae31df033b3049417b2e48884edc",
        "dc07c2db6f1a07dd9308069db1ab64349019a8b2a20222e809487cf1ecfbfc1b",
    ]


@pytest.mark.parametrize(
    ("text", "judgment"),
    [
        (
            "Thinking...\\boxed{1}\n[HINT_START]Use plain prose, no bullet lists.[HINT_END]",
            (1, "Use plain prose, no bullet lists."),
        ),
        ("nah \\boxed{-1}", (-1, "")),
        ("no decision here", (None, "")),
    ],
)
def test_a_hint_judgment_is_the_last_decision_and_the_last_hint(prm: ModuleType, text: str, judgment: tuple) -> None:
    assert prm.parse_hint_judgment(text) == judgment


@pytest.mark.parametrize(
    ("votes", "score"),
    [([1, 1, -1], 1.0), ([-1, -1, None], -1.0), ([1, -1, 0], 0.0), ([None, None, None], 0.0)],
)
def test_the_majority_of_the_votes_is_the_score_and_a_tie_is_zero(prm: ModuleType, votes: list, score: float) -> None:
    assert prm.majority_vote(votes) == score


def test_the_accepted_hints_of_some_length_are_kept_shortest_first(prm: ModuleType) -> None:
    votes = [
        {"score": 1, "hint": "short tip"},  # 10 characters or fewer
        {"score": 1, "hint": "a much longer, information-dense hint"},
        {"score": -1, "hint": "ignored because negative"},
        {"score": 1, "hint": "medium-size hint text"},
        {"score": 1, "hint": "medium-size hint text"},  # a repeat
    ]
    assert prm.collect_hint_candidates(votes) == ["medium-size hint text", "a much longer, information-dense hint"]
    assert prm.collect_hint_candidates(votes, max_cand=1) == ["medium-size hint text"]
    assert prm.collect_hint_candidates([{"score": -1, "hint": "x" * 40}]) == []


def test_a_hint_goes_after_the_last_user_message(prm: ModuleType) -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "second"},
    ]
    enhanced = prm.append_hint_to_messages(messages, "keep all steps")
    assert [message["content"] for message in enhanced] == [
        "sys",
        "first",
        "reply",
        "second\n\n[user's hint / instruction]\nkeep all steps",
    ]
    assert messages[3]["content"] == "second", "the request itself does not change"
