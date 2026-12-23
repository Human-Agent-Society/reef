"""The activation rule decides whether an artifact that training makes serves; the ``activation`` section names it."""

from __future__ import annotations

from typing import cast

import pytest
from tests.support.activation_rule_plugin import AcceptsOnlyRule, ComponentRule, ScoredRule

from reef.config.training import training_recipe_config
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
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


@pytest.mark.unit
def test_the_built_in_rules_activate_always_never_or_after_an_evaluation_that_passes() -> None:
    weights = MadeArtifact("weights")
    assert build_activation_rule(None).activates(weights), "always is the default"
    assert AlwaysActivate().activates(weights) and not NeverActivate().activates(weights)
    reviewed = AlwaysActivate(frozenset({"skill"}))
    assert not reviewed.activates(MadeArtifact("harness", frozenset({"skill", "prompt"})))
    assert reviewed.activates(MadeArtifact("harness", frozenset({"prompt"})))
    # The core rule names no part; a harness recipe adds the parts its adapter always reviews (test_native_loop).
    assert AlwaysActivate().activates(MadeArtifact("harness", frozenset({"native_loop"})))
    gated = EvaluatedActivation(0.5)
    assert not gated.activates(weights)
    assert gated.activates_evaluated("a1", evaluation(1.0, 0.0)) and not gated.activates_evaluated(
        "a1", evaluation(0.0)
    )
    failed = PolicyEvaluation(
        PolicyHarness("terminus-2"), PolicyModel("m"), RolloutScores((("t", (RolloutScore.failed(),)),))
    )
    assert not gated.activates_evaluated("a1", failed), "an evaluation with no mean score activates nothing"
    assert not AlwaysActivate().activates_evaluated("a1", evaluation(1.0))


@pytest.mark.unit
def test_the_evaluated_activation_needs_its_share_of_scored_rollouts() -> None:
    # 1 of 100 rollouts has a score, and that score is perfect.
    scores = RolloutScores((("t", (RolloutScore.scored(1.0), *[RolloutScore.failed()] * 99)),))
    mostly_failed = PolicyEvaluation(PolicyHarness("terminus-2"), PolicyModel("m"), scores)
    assert scores.scored_share() == 0.01
    assert EvaluatedActivation(0.5).activates_evaluated("a1", mostly_failed), "no share is the default"
    half = EvaluatedActivation(0.5, min_scored_share=0.5)
    assert not half.activates_evaluated("a1", mostly_failed)
    assert not half.accepts(VersionScores(candidate=scores))
    # A share at the limit is enough.
    even = RolloutScores((("t", (RolloutScore.scored(1.0), RolloutScore.failed())),))
    assert half.accepts(VersionScores(candidate=even)) and not half.accepts(VersionScores())
    for share in (-0.1, 1.1, True, "half"):
        with pytest.raises(ValueError, match="min_scored_share is a number from 0 to 1"):
            EvaluatedActivation(0.5, min_scored_share=share)  # type: ignore[arg-type]


@pytest.mark.unit
def test_an_activation_section_names_a_built_in_rule_or_a_plugin_class() -> None:
    assert isinstance(build_activation_rule(activation_reference("never")), NeverActivate)
    rule = build_activation_rule(activation_reference({"module": "always", "config": {"review_kinds": ["skill"]}}))
    assert isinstance(rule, AlwaysActivate) and rule.review_kinds == frozenset({"skill"})
    gated = build_activation_rule(activation_reference({"module": "evaluated", "config": {"min_mean_score": 0.8}}))
    assert isinstance(gated, EvaluatedActivation) and (gated.min_mean_score, gated.min_scored_share) == (0.8, 0.0)
    config = {"min_mean_score": 0.8, "min_scored_share": 0.9}
    shared = build_activation_rule(activation_reference({"module": "evaluated", "config": config}))
    assert isinstance(shared, EvaluatedActivation) and shared.min_scored_share == 0.9
    custom = build_activation_rule(
        activation_reference({"module": f"{PLUGIN}:ComponentRule", "config": {"component": "weights"}})
    )
    assert isinstance(custom, ComponentRule) and custom.activates(MadeArtifact("weights"))


class OneArgumentRule(EvaluatedActivation):
    """A rule of a deployment that inherits ``from_config`` and takes only ``min_mean_score``."""

    def __init__(self, min_mean_score: float) -> None:
        super().__init__(min_mean_score)


@pytest.mark.unit
def test_an_evaluated_rule_without_a_scored_share_keeps_its_one_argument_form() -> None:
    # A subclass with the one-argument constructor loads while its config has no min_scored_share.
    custom = build_activation_rule(
        activation_reference({"module": f"{__name__}:OneArgumentRule", "config": {"min_mean_score": 0.8}})
    )
    assert isinstance(custom, OneArgumentRule) and custom.min_mean_score == 0.8
    # A scenario's rule with a share of 0 is stored without the key, as a rule that sets no share.
    for config in ({"min_mean_score": 0.8}, {"min_mean_score": 0.8, "min_scored_share": 0}):
        stored = activation_setting(scenario_activation_reference({"module": "evaluated", "config": config}))
        assert stored == {"module": "evaluated", "config": {"min_mean_score": 0.8}}
    shared = {"min_mean_score": 0.8, "min_scored_share": 0.5}
    stored = activation_setting(scenario_activation_reference({"module": "evaluated", "config": shared}))
    assert stored == {"module": "evaluated", "config": shared}


@pytest.mark.unit
def test_a_rule_that_reads_scores_decides_in_activates_evaluated() -> None:
    # Control never asks the accepts of an activation rule, so such a rule evaluates each version and serves none.
    with pytest.raises(PluginConfigError, match=r"AcceptsOnlyRule activates no version after its evaluation"):
        check_rule_can_activate(AcceptsOnlyRule())
    for rule in (AlwaysActivate(), NeverActivate(), EvaluatedActivation(0.5), ScoredRule()):
        check_rule_can_activate(rule)
    assert ScoredRule().activates_evaluated("a1", evaluation(1.0, 0.0))
    # A harness job asks the accepts of its recipe's evaluation, so the same class is valid there.
    policy = EvaluationPolicy(cast(HarnessCandidateEvaluator, None), AcceptsOnlyRule())
    assert policy.accepts(VersionScores(candidate=evaluation(1.0).scores))


@pytest.mark.unit
def test_the_recipe_carries_its_activation_rule_into_each_scenario() -> None:
    config = training_recipe_config(WeightTrainingRecipe, {}, model_path="/models/student")
    config["activation"] = {"module": "never"}
    config["pipeline"] = {"jobs": {"config": {"job_samples": 1}}}
    recipe = load_recipe(WeightTrainingRecipe, config, {})
    assert isinstance(recipe.activation_rule(), NeverActivate)


@pytest.mark.unit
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
        ({"module": "always", "config": {"review_kinds": "skill"}}, r"review_kinds must be a list"),
        ({"module": "never", "config": {"x": 1}}, r"takes no config"),
        ({"module": "evaluated", "config": {}}, r"takes min_mean_score, and optionally min_scored_share"),
        ({"module": "evaluated", "config": {"min_mean_score": 0.8, "share": 1}}, r"optionally min_scored_share"),
        ({"module": "evaluated", "config": {"min_mean_score": 0.8, "min_scored_share": 2}}, r"from 0 to 1"),
        ({"module": "evaluated", "config": {"min_mean_score": "high"}}, r"finite number"),
    ],
)
def test_an_invalid_activation_section_fails_the_deployment(config, match) -> None:
    recipe_config = training_recipe_config(WeightTrainingRecipe, {}, model_path="/models/student")
    recipe_config["activation"] = config
    with pytest.raises(RecipeConfigError, match=match):
        load_recipe(WeightTrainingRecipe, recipe_config, {})
