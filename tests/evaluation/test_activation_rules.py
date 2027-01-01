"""The activation rule decides whether an artifact that training makes serves; the ``activation`` section names it."""

from __future__ import annotations

from typing import cast

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from tests.support.activation_rule_plugin import AcceptsOnlyRule, ComponentRule, ScoredRule

from reef.core.activation import MadeArtifact
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.plugins import PluginConfigError
from reef.evaluation.activation import (
    AlwaysActivate,
    EvaluatedActivation,
    NeverActivate,
    activation_reference,
    activation_setting,
    build_activation_rule,
    check_rule_can_activate,
    scenario_activation_reference,
)
from reef.evaluation.harness.evaluator import HarnessCandidateEvaluator
from reef.evaluation.harness.policy import EvaluationPolicy
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.evaluation.selection import VersionScores

PLUGIN = "tests.support.activation_rule_plugin"


def evaluation(*values: float) -> PolicyEvaluation:
    scores = RolloutScores((("t", tuple(RolloutScore.scored(value) for value in values)),))
    return PolicyEvaluation(PolicyHarness("terminus-2"), PolicyModel("m"), scores)


@pytest.mark.property
@given(st.lists(st.sampled_from([0.0, 0.5, 1.0, None]), min_size=1, max_size=15))
@example([1.0, 0.0])
@example([1.0])
@example([0.0])
@example([None])
def test_configured_activation_plugins_and_harness_agree_after_score_round_trip(values):
    weights = MadeArtifact("weights")
    assert build_activation_rule(None).activates(weights)
    assert AlwaysActivate().activates(weights) and not NeverActivate().activates(weights)
    gated = EvaluatedActivation(0.5)
    assert not gated.activates(weights)
    with pytest.raises(PluginConfigError, match=r"AcceptsOnlyRule activates no version after its evaluation"):
        check_rule_can_activate(AcceptsOnlyRule())
    for rule in (AlwaysActivate(), NeverActivate(), gated, ScoredRule()):
        check_rule_can_activate(rule)
    policy = EvaluationPolicy(cast(HarnessCandidateEvaluator, None), AcceptsOnlyRule())
    scored = [value for value in values if value is not None]
    passes = bool(scored) and sum(scored) * 2 >= len(scored)
    runs = RolloutScores.by_task(["t"], tuple(map(RolloutScore, values)))
    restored = RolloutScores.from_json(runs.to_json())
    result = PolicyEvaluation(PolicyHarness("terminus-2"), PolicyModel("m"), restored)
    assert not AlwaysActivate().activates_evaluated("a1", result)
    assert gated.activates_evaluated("a1", result) == passes
    assert ScoredRule().activates_evaluated("a1", result) == passes
    assert policy.accepts(VersionScores(candidate=restored)) == passes


@pytest.mark.property
@given(st.floats(1e308, 1.7e308), st.integers(2, 16))
@example(1e308, 2)
def test_overflowing_score_totals_agree_with_final_activation_for_each_prefix(magnitude, count):
    rule = EvaluatedActivation(magnitude)
    for score, decision in ((magnitude, "pass"), (-magnitude, "fail")):
        observed = [score] * count
        for end in range(count):
            assert rule.decided_outcome(count, observed[:end], score_bounds=(-magnitude, magnitude)) in (
                None,
                decision,
            )
        assert rule.decided_outcome(count, observed, score_bounds=(-magnitude, magnitude)) == decision
        assert rule.activates_evaluated("a1", evaluation(*observed)) == (decision == "pass")


@pytest.mark.property
def test_the_evaluated_activation_needs_its_share_of_scored_rollouts() -> None:
    # 1 of 100 rollouts has a score, and that score is perfect.
    scores = RolloutScores((("t", (RolloutScore.scored(1.0), *[RolloutScore.failed()] * 99)),))
    mostly_failed = PolicyEvaluation(PolicyHarness("terminus-2"), PolicyModel("m"), scores)
    assert scores.scored_share() == 0.01
    assert EvaluatedActivation(0.5).activates_evaluated("a1", mostly_failed), "no share is the default"
    half = EvaluatedActivation(0.5, min_scored_share=0.5)
    assert not half.activates_evaluated("a1", mostly_failed)
    assert not half.accepts(VersionScores(candidate=scores))
    assert not half.accepts(VersionScores())
    for total in range(1, 10):
        for count in range(total + 1):
            runs = (RolloutScore.scored(1.0),) * count + (RolloutScore.failed(),) * (total - count)
            batch = RolloutScores((("t", runs),))
            assert half.accepts(VersionScores(candidate=batch)) == (2 * count >= total)
    for share in (-0.1, 1.1, True, "half"):
        with pytest.raises(ValueError, match="min_scored_share is a number from 0 to 1"):
            EvaluatedActivation(0.5, min_scored_share=share)  # type: ignore[arg-type]


@pytest.mark.integration
def test_an_activation_section_names_a_built_in_rule_or_a_plugin_class() -> None:
    for name, kind, activates in (("never", NeverActivate, False), ("always", AlwaysActivate, True)):
        configured = build_activation_rule(activation_reference(name))
        assert isinstance(configured, kind)
        assert configured.activates(MadeArtifact("weights")) is activates
    for selected in ("weights", "records"):
        custom = build_activation_rule(
            activation_reference({"module": f"{PLUGIN}:ComponentRule", "config": {"component": selected}})
        )
        assert isinstance(custom, ComponentRule)
        for component in ("weights", "records"):
            assert custom.activates(MadeArtifact(component)) == (component == selected)


class OneArgumentRule(EvaluatedActivation):
    """A rule of a deployment that inherits ``from_config`` and takes only ``min_mean_score``."""

    def __init__(self, min_mean_score: float) -> None:
        super().__init__(min_mean_score)


@pytest.mark.integration
def test_an_evaluated_rule_without_a_scored_share_keeps_its_one_argument_form() -> None:
    # A subclass with the one-argument constructor loads while its config has no min_scored_share.
    custom = build_activation_rule(
        activation_reference({"module": f"{__name__}:OneArgumentRule", "config": {"min_mean_score": 0.8}})
    )
    assert isinstance(custom, OneArgumentRule) and custom.min_mean_score == 0.8
    # Persisted zero shares are omitted so one-argument plugins can still load.
    for mean in (0.0, 0.5, 0.8, 1.0):
        for share in (None, 0, 0.5, 0.9, 1.0):
            config = {"min_mean_score": mean}
            if share is not None:
                config["min_scored_share"] = share
            stored = activation_setting(scenario_activation_reference({"module": "evaluated", "config": config}))
            assert stored == {"module": "evaluated", "config": config if share else {"min_mean_score": mean}}
            rule = build_activation_rule(activation_reference(stored))
            assert isinstance(rule, EvaluatedActivation)
            assert (rule.min_mean_score, rule.min_scored_share) == (mean, share or 0.0)
            for value in (0.0, 0.5, 0.8, 1.0):
                assert rule.activates_evaluated("a1", evaluation(value)) == (value >= mean)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"module": "not-dotted"}, r"unknown activation 'not-dotted'; use one of: always, evaluated, never, 'package"),
        ({"module": f"{PLUGIN}:missing"}, r"cannot import activation"),
        ({"module": f"{PLUGIN}:plain_function"}, r"must name a class that inherits ActivationRule"),
        ({"module": f"{PLUGIN}:EvaluatorOnly"}, r"must name a class that inherits ActivationRule"),
        ({"module": f"{PLUGIN}:DuckPlugin"}, r"must name a class that inherits ActivationRule"),
        ({"module": f"{PLUGIN}:IncompleteRule"}, r"names an abstract class"),
        ({"module": "always", "extra": True}, r"unknown key.*extra"),
        ({"module": "always", "config": {"review_kinds": ["skill"]}}, r"takes no config, got review_kinds"),
        ({"module": "never", "config": {"x": 1}}, r"takes no config"),
        ({"module": "evaluated", "config": {}}, r"takes min_mean_score, and optionally min_scored_share"),
        ({"module": "evaluated", "config": {"min_mean_score": 0.8, "share": 1}}, r"optionally min_scored_share"),
        ({"module": "evaluated", "config": {"min_mean_score": 0.8, "min_scored_share": 2}}, r"from 0 to 1"),
        ({"module": "evaluated", "config": {"min_mean_score": "high"}}, r"finite number"),
    ],
)
def test_an_invalid_activation_section_is_refused(config, match) -> None:
    with pytest.raises(PluginConfigError, match=match):
        activation_reference(config)
    if isinstance(config, dict) and config.get("module") in ("always", "never", "evaluated"):
        with pytest.raises(PluginConfigError, match=match):
            scenario_activation_reference(config)
