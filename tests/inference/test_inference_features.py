"""The values of the native qualification's checks that need no engine, model or GPU."""

import pytest

from tests.smoke.inference_features import ExpectedToken


@pytest.mark.property
def test_expected_tokens_agree_with_every_ranking_of_three_scores() -> None:
    from itertools import permutations, product

    for scores in product((0.0, -0.5, -1.0), repeat=3):
        for first, second, other in permutations(range(3)):
            alternatives = ((first, scores[first]), (second, scores[second]))
            if scores[first] < scores[second]:
                with pytest.raises(ValueError, match="most likely token comes first"):
                    ExpectedToken(first, scores[first], alternatives)
                continue
            if scores[other] > scores[second]:
                with pytest.raises(ValueError, match="disagrees"):
                    ExpectedToken(other, scores[other], alternatives)
                continue
            for token, score in enumerate(scores):
                observed = ExpectedToken(token, score, alternatives).known()
                assert observed == {i: scores[i] for i in (first, second, token)}
            with pytest.raises(ValueError, match="disagrees"):
                ExpectedToken(first, scores[first] - 1, alternatives)


@pytest.mark.property
def test_invalid_token_fields_are_rejected_at_any_position() -> None:
    for index in range(3):
        for bad, message in (
            ((-1, -1.0), "non-negative integers"),
            ((True, -1.0), "non-negative integers"),
            ((1, float("nan")), "finite and at most 0"),
            ((1, 0.5), "finite and at most 0"),
        ):
            positions = [(0, -1.0), (1, -1.0), (2, -1.0)]
            positions[index] = bad
            with pytest.raises(ValueError, match=message):
                ExpectedToken(*positions[0], tuple(positions[1:]))
    for count in range(4):
        with pytest.raises(ValueError, match="distinct most likely tokens"):
            ExpectedToken(0, -1.0, ((1, -1.0),) * count)
