"""The scenario activation answers each artifact event as its rule decides."""

from __future__ import annotations

from dataclasses import replace

import pytest

from reef.control.recipe.activation import ScenarioActivation
from reef.control.recipe.rounds.training import round_request_id
from reef.core.activation import Activate, ArtifactEvaluated, ArtifactMade, KeepInactive, MadeArtifact
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores


EVALUATION = PolicyEvaluation(
    PolicyHarness("terminus-2"),
    PolicyModel("demo"),
    RolloutScores((("task", (RolloutScore.scored(1.0), RolloutScore.failed())),)),
)


@pytest.mark.unit
def test_the_scenario_activation_answers_each_artifact_event_as_its_rule_decides():
    made = ArtifactMade("s:commit:3", MadeArtifact("weights"))
    assert ScenarioActivation(AlwaysActivate()).handle(made) == Activate("s:commit:3")
    assert ScenarioActivation(NeverActivate()).handle(made) == KeepInactive("s:commit:3")
    evaluated = ScenarioActivation(EvaluatedActivation(0.6))
    assert evaluated.reads_scores() and evaluated.handle(made) == KeepInactive("s:commit:3")
    # The evaluated activation reads the mean by the request's weighting, not the plain mean of the rollouts (1.0).
    assert evaluated.handle(ArtifactEvaluated("a1", EVALUATION, 0.5)) == KeepInactive("a1")
    assert evaluated.handle(ArtifactEvaluated("a1", EVALUATION, 0.7)) == Activate("a1")
    assert evaluated.handle(ArtifactEvaluated("a1", EVALUATION, None)) == KeepInactive("a1")
    # One of the two rollouts of EVALUATION has a score: a required share of 0.5 activates, and a higher one does not.
    event = ArtifactEvaluated("a1", EVALUATION, 0.7)
    assert ScenarioActivation(EvaluatedActivation(0.6, 0.5)).handle(event) == Activate("a1")
    assert ScenarioActivation(EvaluatedActivation(0.6, 0.75)).handle(event) == KeepInactive("a1")
    # The rule has no say in what a recipe round trained; it decides on the artifact of any other request.
    for request_id, decision in ((round_request_id("0" * 32, "job"), KeepInactive), ("request-1", Activate)):
        assert ScenarioActivation(AlwaysActivate()).handle(replace(made, request_id=request_id)) == decision(
            "s:commit:3"
        )
        assert evaluated.handle(replace(event, request_id=request_id)) == decision("a1")
    with pytest.raises(ValueError, match="mean_score is a finite number or None"):
        ArtifactEvaluated("a1", EVALUATION, float("nan"))
