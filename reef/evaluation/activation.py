"""The built-in activation rules, and the ``activation`` section that names one.

An ``activation`` section has this shape::

    activation:
      module: always            # or never, evaluated, or a package.module:ClassName
      config:
        review_kinds: [skill]

- ``always`` (``AlwaysActivate``) activates every new artifact, except a harness tree that changes a reviewed
  kind: a kind in ``review_kinds``. A scenario that trains a harness adds the parts that its adapter always
  reviews (``with_reviewed_parts``). It is the default.
- ``never`` (``NeverActivate``) activates none; a person sets what the scenario serves
  (``served`` of ``POST /reef/scenarios/{scenario}/update``).
- ``evaluated`` (``EvaluatedActivation``) activates an artifact once an evaluation of it finishes with a
  ``mean_score`` of at least ``min_mean_score``. With ``min_scored_share``, at least that share of the evaluation's
  rollouts must also have a score. The scenario's ``artifact_evaluation`` settings evaluate each new artifact.

A scenario can select one of the built-in rules above for itself, in the mapping form
(``ScenarioSettings.activation``). This rule replaces the deployment's rule for that scenario. The setting comes
from an HTTP client. Thus it cannot name a ``package.module:ClassName``, because a client must not choose the code
that the service imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, Literal, Self

from reef.core.activation import ActivationRule, MadeArtifact
from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.plugins import PluginConfigError, PluginReference, class_reference, import_plugin_class
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.protocol.evaluation.scores import RolloutScores
from reef.protocol.evaluation.selection import Evaluation, VersionScores


class AlwaysActivate(ActivationRule):
    """Activate every new artifact, except a harness tree that changes a reviewed kind.

    Values: ``review_kinds`` is a frozenset of non-empty node kind names. Operations: ``activates(made)`` is true
    exactly when ``made.changed_kinds`` has no kind in ``review_kinds``;
    ``activates_evaluated`` is false. Purpose: the ``always`` activation section, and the rule when there is no
    section.
    """

    def __init__(self, review_kinds: frozenset[str] = frozenset()) -> None:
        if not isinstance(review_kinds, frozenset) or any(
            not isinstance(kind, str) or not kind for kind in review_kinds
        ):
            raise ValueError("review_kinds is a set of non-empty node kind names")
        self.review_kinds = review_kinds

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        unknown = sorted(set(config) - {"review_kinds"})
        if unknown:
            raise PluginConfigError(f"the always activation takes only review_kinds, not {unknown}")
        kinds = config.get("review_kinds", [])
        if not isinstance(kinds, list) or not all(isinstance(kind, str) for kind in kinds):
            raise PluginConfigError("activation.config.review_kinds must be a list of node kind names")
        try:
            return cls(frozenset(kinds))
        except ValueError as exc:
            raise PluginConfigError(f"activation.config.{exc}") from exc

    def activates(self, made: MadeArtifact) -> bool:
        return not (made.changed_kinds & self.review_kinds)

    def accepts(self, scores: VersionScores) -> bool:
        return True


class NeverActivate(ActivationRule):
    """Activate no artifact: a person activates each one.

    Operations: ``activates``, ``activates_evaluated`` and ``accepts`` are false. Purpose: the ``never`` activation
    section.
    """

    def activates(self, made: MadeArtifact) -> bool:
        return False

    def accepts(self, scores: VersionScores) -> bool:
        return False


class EvaluatedActivation(ActivationRule):
    """Activate an artifact once an evaluation of it finishes with a ``mean_score`` of at least ``min_mean_score``.

    Values: ``min_mean_score`` is a finite number. ``min_scored_share`` is a number from 0 to 1; 0, the default,
    sets no limit. Operations: ``activates`` is false.
    ``activates_evaluated(artifact_id, evaluation)`` is true exactly when ``evaluation.mean_score`` is not None
    and at least ``min_mean_score``, and ``evaluation.scores.scored_share()`` is at least ``min_scored_share``. An
    evaluation whose rollouts all failed has no mean score, so it activates nothing. ``accepts(scores)`` is the
    same condition on the candidate's scores. Purpose: the ``evaluated`` activation section.
    """

    sides = ("candidate",)

    def __init__(self, min_mean_score: float, min_scored_share: float = 0.0) -> None:
        if (
            isinstance(min_mean_score, bool)
            or not isinstance(min_mean_score, (int, float))
            or not math.isfinite(min_mean_score)
        ):
            raise ValueError("min_mean_score is a finite number")
        if (
            isinstance(min_scored_share, bool)
            or not isinstance(min_scored_share, (int, float))
            or not 0 <= min_scored_share <= 1
        ):
            raise ValueError("min_scored_share is a number from 0 to 1")
        self.min_mean_score = float(min_mean_score)
        self.min_scored_share = float(min_scored_share)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        if "min_mean_score" not in config or set(config) - {"min_mean_score", "min_scored_share"}:
            raise PluginConfigError("the evaluated activation takes min_mean_score, and optionally min_scored_share")
        try:
            # Without min_scored_share, the rule is built with one argument, as a subclass may expect.
            if "min_scored_share" not in config:
                return cls(config["min_mean_score"])
            return cls(config["min_mean_score"], config["min_scored_share"])
        except ValueError as exc:
            raise PluginConfigError(f"activation.config.{exc}") from exc

    def activates(self, made: MadeArtifact) -> bool:
        return False

    def activates_evaluated(self, artifact_id: str, evaluation: PolicyEvaluation) -> bool:
        return self.meets_threshold(evaluation.mean_score) and self.has_scored_share(evaluation.scores)

    def accepts(self, scores: VersionScores) -> bool:
        if scores.candidate is None:
            return False
        return self.meets_threshold(scores.mean_score) and self.has_scored_share(scores.candidate)

    def meets_threshold(self, score: float | None) -> bool:
        """Whether the evaluation has a score at or above the threshold."""
        return score is not None and score >= self.min_mean_score

    def has_scored_share(self, scores: RolloutScores) -> bool:
        """Whether enough of the rollouts of ``scores`` have a score."""
        return scores.scored_share() >= self.min_scored_share

    def decided_outcome(
        self,
        total: int,
        ended_scores: Sequence[float | None],
        *,
        score_bounds: tuple[float, float] | None = (0.0, 1.0),
    ) -> Literal["pass", "fail"] | None:
        """Return ``"pass"`` or ``"fail"`` when remaining rollouts cannot change this rule's decision, else None.

        ``None`` entries in ``ended_scores`` represent failed (unscored) rollouts. When ``min_scored_share`` is
        already unreachable, returns ``"fail"`` for any score range. When ``score_bounds`` is ``None``, only
        ``min_scored_share`` is checked and no bound is assumed for ``min_mean_score``. Otherwise uses
        ``score_bounds`` (default ``(0.0, 1.0)``) and falls back to ``None`` if any observed score lies outside
        those bounds.
        """
        if isinstance(total, bool) or not isinstance(total, int) or total < 1:
            raise ValueError(f"total must be a positive integer, got {total!r}")
        if len(ended_scores) > total:
            raise ValueError(f"ended_scores length {len(ended_scores)} exceeds total {total}")
        if score_bounds is not None:
            low, high = score_bounds
            if (
                isinstance(low, bool)
                or isinstance(high, bool)
                or not isinstance(low, int | float)
                or not isinstance(high, int | float)
                or not math.isfinite(low)
                or not math.isfinite(high)
                or low > high
            ):
                raise ValueError(f"score_bounds must be finite (low, high) with low <= high, got {score_bounds!r}")

        scored: list[float] = []
        n_failed = 0
        out_of_bounds = False
        for value in ended_scores:
            if value is None:
                n_failed += 1
                continue
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"observed score must be a finite number or None, got {value!r}")
            score = float(value)
            scored.append(score)
            if score_bounds is not None and (score < score_bounds[0] or score > score_bounds[1]):
                out_of_bounds = True

        n_scored = len(scored)
        if (total - n_failed) / total < self.min_scored_share:
            return "fail"
        if score_bounds is None or out_of_bounds:
            return None

        low, high = score_bounds
        remaining = total - len(ended_scores)
        s_sum = math.fsum(scored)
        s_sum_exact = sum((Fraction(score) for score in scored), Fraction(0))
        low_exact = Fraction(float(low))
        high_exact = Fraction(float(high))
        if n_scored > 0 and n_scored / total >= self.min_scored_share:
            worst_remaining = (
                s_sum / n_scored
                if remaining == 0
                else math.nextafter(float((s_sum_exact + remaining * low_exact) / (n_scored + remaining)), -math.inf)
            )
            if min(s_sum / n_scored, worst_remaining) >= self.min_mean_score:
                return "pass"

        # Find the smallest number k of remaining rollouts that must succeed to meet min_scored_share.
        k = max(0, int(self.min_scored_share * total) - n_scored - 1)
        while k <= remaining and (n_scored + k == 0 or (n_scored + k) / total < self.min_scored_share):
            k += 1
        if k > remaining:
            return "fail"
        best_k = (
            s_sum / n_scored
            if k == 0
            else math.nextafter(float((s_sum_exact + k * high_exact) / (n_scored + k)), math.inf)
        )
        best_remaining = (
            s_sum / n_scored
            if remaining == 0
            else math.nextafter(float((s_sum_exact + remaining * high_exact) / (n_scored + remaining)), math.inf)
        )
        best_possible = max(best_k, best_remaining)
        if best_possible < self.min_mean_score:
            return "fail"
        return None


class EvaluationActivation(ActivationRule):
    """The activation rule of a weight recipe whose ``evaluation`` is an ``Evaluation`` that is no rule itself.

    Values: ``evaluation`` is the recipe's evaluation, built without arguments.
    Operations: for an evaluation without sides, ``activates(made)`` is ``evaluation.accepts`` of no scores, and
    ``activates_evaluated`` is false. For an evaluation that reads the candidate's scores, ``activates`` is false,
    and ``activates_evaluated(artifact_id, evaluation)`` is ``evaluation.accepts`` of the scores of that
    evaluation. Purpose: ``WeightTrainingRecipe.activation_rule`` makes it, and so does an ``activation`` section
    whose module names this class (``from_config``), as the resolved configuration of such a recipe does.
    """

    def __init__(self, evaluation: Evaluation) -> None:
        if not isinstance(evaluation, Evaluation):
            raise TypeError("EvaluationActivation holds an Evaluation")
        self.evaluation = evaluation

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """The rule of the ``Evaluation`` class that ``config["evaluation"]``, a ``package.module:ClassName``, names,
        built without arguments.

        Raise ``PluginConfigError`` for another key, for a reference that names no concrete ``Evaluation`` class,
        and for an ``ActivationRule``, which the ``activation`` section names itself.
        """
        unknown = sorted(set(config) - {"evaluation"})
        if unknown or not isinstance(config.get("evaluation"), str):
            raise PluginConfigError(f"{cls.__name__} takes one key, evaluation: a package.module:ClassName")
        evaluation = import_plugin_class(config["evaluation"], Evaluation, setting="activation.config.evaluation")
        if issubclass(evaluation, ActivationRule):
            raise PluginConfigError(
                f"{evaluation.__name__} is an activation rule: name it in activation.module, with its config"
            )
        return cls(evaluation())

    def reads_scores(self) -> bool:
        return bool(self.evaluation.sides)

    def activates(self, made: MadeArtifact) -> bool:
        return not self.reads_scores() and self.evaluation.accepts(VersionScores())

    def activates_evaluated(self, artifact_id: str, evaluation: PolicyEvaluation) -> bool:
        return self.reads_scores() and self.evaluation.accepts(VersionScores(candidate=evaluation.scores))

    def accepts(self, scores: VersionScores) -> bool:
        return self.evaluation.accepts(scores)


#: The built-in rules by the name an ``activation`` section gives them.
BUILT_IN_RULES: dict[str, type[ActivationRule]] = {
    "always": AlwaysActivate,
    "never": NeverActivate,
    "evaluated": EvaluatedActivation,
}


def activation_reference(value: object) -> PluginReference:
    """The rule that an ``activation`` section names: a built-in name, or a ``package.module:ClassName``, with its
    config.

    The rule is built once from its config, so a bad config fails when the deployment loads. Raise
    ``PluginConfigError`` for any other value, and for a config that the rule refuses.
    """
    reference = ActivationRule.reference(value, setting="activation", builtins=BUILT_IN_RULES)
    build_activation_rule(reference)
    return reference


def scenario_activation_reference(value: object) -> PluginReference:
    """The built-in rule that a scenario's ``activation`` setting names, with its config.

    ``value`` is a mapping ``{"module": <built-in name>, "config": {...}}``, and ``config`` is optional. Raise
    ``PluginConfigError`` for any other value, also for a ``package.module:ClassName``. Raise it also when the rule
    refuses the config.
    """
    module = value.get("module") if isinstance(value, Mapping) else None
    if not isinstance(module, str) or module not in BUILT_IN_RULES:
        raise PluginConfigError(f"activation must be an object whose module is one of {', '.join(BUILT_IN_RULES)}")
    return activation_reference(value)


def activation_setting(reference: PluginReference | None) -> dict[str, object]:
    """The JSON form ``{"module", "config"}`` of the rule that ``reference`` names.

    ``module`` is the name of a built-in rule, or the ``package.module:ClassName`` of a rule class of your own.
    ``config`` is the config of ``reference``, but without a ``min_scored_share`` of 0 for ``evaluated``: that is
    the default, and a Reef without the setting reads the rule. A None ``reference`` is ``always``, the default rule.
    """
    if reference is None:
        return {"module": "always", "config": {}}
    plugin_class = ActivationRule.referenced_class(reference)
    names = {rule_class: name for name, rule_class in BUILT_IN_RULES.items()}
    module = names.get(plugin_class, class_reference(plugin_class))
    config = dict(reference.config)
    if plugin_class is EvaluatedActivation and config.get("min_scored_share") == 0:
        config.pop("min_scored_share")
    return {"module": module, "config": config}


def built_in_setting(rule: ActivationRule) -> dict[str, object]:
    """The ``activation`` setting (``scenario_activation_reference``) that gives a scenario the rule ``rule``.

    It holds what the built rule does: ``review_kinds`` also names the parts that ``with_reviewed_parts`` added to
    ``always``. Raise ``PluginConfigError``, which names the class, for a rule that is none of ``BUILT_IN_RULES``,
    because a scenario cannot store it.
    """
    config: dict[str, object] = {}
    if type(rule) is AlwaysActivate:
        if rule.review_kinds:
            config["review_kinds"] = sorted(rule.review_kinds)
    elif type(rule) is EvaluatedActivation:
        config.update(min_mean_score=rule.min_mean_score, min_scored_share=rule.min_scored_share)
    elif type(rule) is not NeverActivate:
        decides = rule.evaluation if isinstance(rule, EvaluationActivation) else rule
        raise PluginConfigError(
            f"the activation rule {class_reference(type(decides))} is none of {', '.join(BUILT_IN_RULES)}, so a "
            "scenario cannot store it"
        )
    return activation_setting(PluginReference(type(rule), config))


def build_activation_rule(reference: PluginReference | None) -> ActivationRule:
    """The rule that ``reference`` names, built from its config; ``AlwaysActivate`` when it is None."""
    if reference is None:
        return AlwaysActivate()
    return ActivationRule.referenced_class(reference).from_config(reference.config)


def with_reviewed_parts(rule: ActivationRule, descriptor: AdapterDescriptor) -> ActivationRule:
    """``rule`` as it applies to the harness of the adapter ``descriptor``: an ``always`` rule also reviews each part of
    the adapter's tree with ``review: true``. Any other rule decides alone and stays as it is: ``never`` activates
    nothing, and ``evaluated`` activates by the score."""
    if not isinstance(rule, AlwaysActivate):
        return rule
    return AlwaysActivate(rule.review_kinds | {name for name, part in descriptor.layout.parts.items() if part.review})


def check_review_kinds(rule: ActivationRule, descriptor: AdapterDescriptor) -> None:
    """Raise ``PluginConfigError``, which names the known parts, when an ``always`` rule reviews a name that is no part
    of the tree of the adapter ``descriptor``: no change would ever wait for it.

    A new setting is checked. A scenario that stored such a name still loads, so building the rule does not check it.
    """
    if not isinstance(rule, AlwaysActivate):
        return
    parts = descriptor.layout.parts
    unknown = sorted(rule.review_kinds - set(parts))
    if unknown:
        raise PluginConfigError(
            f"activation.config.review_kinds names {', '.join(unknown)}, not a part of the "
            f"{descriptor.name} tree: {', '.join(parts)}"
        )


def check_rule_can_activate(rule: ActivationRule) -> None:
    """Raise ``PluginConfigError`` when ``rule`` reads scores (``reads_scores``) but keeps the default
    ``activates_evaluated``, which is always false: Reef would evaluate each artifact, and use no result. The
    contract of ``ActivationRule`` excludes such a rule, whatever its ``activates`` answers.

    A mount and a new ``activation`` setting check it. A scenario that stored such a rule still loads and serves
    (``ScenarioRegistry.apply_stored_settings``), so building the rule does not check it.
    """
    if rule.reads_scores() and type(rule).activates_evaluated is ActivationRule.activates_evaluated:
        name = type(rule).__name__
        raise PluginConfigError(
            f"{name} activates no version after its evaluation: it reads scores (sides is {rule.sides!r}), but it does "
            "not override activates_evaluated. Reef does not ask a rule's accepts: decide in activates_evaluated, or "
            f"make {name} an Evaluation, which decides in accepts"
        )


__all__ = [
    "BUILT_IN_RULES",
    "AlwaysActivate",
    "EvaluatedActivation",
    "EvaluationActivation",
    "NeverActivate",
    "activation_reference",
    "activation_setting",
    "build_activation_rule",
    "built_in_setting",
    "check_review_kinds",
    "check_rule_can_activate",
    "scenario_activation_reference",
    "with_reviewed_parts",
]
