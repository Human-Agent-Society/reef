"""A harness recipe class holds a change of the native loop for a review. This test ends with the recipe classes."""

from __future__ import annotations

from pathlib import Path

from tests.support.harness_recipes import harness_recipe
from tests.support.harness_render import NATIVE_SEED_FILES

from reef.core.activation import MadeArtifact
from reef.core.plugins import PluginReference
from reef.evaluation.activation import AlwaysActivate
from reef.harness.tree.tree import HarnessTree


def test_a_recipes_always_rule_holds_a_loop_change_whatever_review_kinds_lists(tmp_path: Path) -> None:
    """The always rule of a harness recipe also holds each part of the adapter with ``review: true``."""
    recipe, _ = harness_recipe(
        tmp_path, lambda workspace, services: None, adapter="native", seed=HarnessTree(NATIVE_SEED_FILES)
    )
    default = recipe.activation_rule()
    skill_reviewed = recipe.activation_rule(PluginReference(AlwaysActivate, {"review_kinds": ["skill"]}))
    loop, skill = (MadeArtifact(None, frozenset({part})) for part in ("native_loop", "skill"))
    assert not default.activates(loop) and not skill_reviewed.activates(loop)
    assert default.activates(skill) and not skill_reviewed.activates(skill)
