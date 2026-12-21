"""The built-in harness methods: each name resolves to its class, a recipe names one by its name, and the files that
a method reads beside its modules ship in the wheel."""

from __future__ import annotations

import tomllib
from pathlib import Path, PurePosixPath

import pytest

from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.core.plugins import PluginConfigError
from reef.evaluation.harness.scoring import TaskScorer, VerifierRewardScorer
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.harness_backend.methods import BUILTIN_METHODS, build_method, method_reference
from reef.train.harness_backend.methods.ace.algorithm import ACE
from reef.train.harness_backend.methods.gepa.algorithm import GEPA
from reef.train.harness_backend.methods.gepa.feedback import ScoreFeedback
from reef.train.harness_backend.methods.meta_harness.algorithm import MetaHarness
from reef.train.harness_backend.methods.reasoning_bank.algorithm import ReasoningBank
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod
from reef.train.harness_backend.settings import HarnessJobSettings

REPO_ROOT = Path(__file__).resolve().parents[4]
METHODS = REPO_ROOT / "reef" / "train" / "harness_backend" / "methods"


@pytest.mark.parametrize(
    ("name", "method_class"),
    [
        ("ace", ACE),
        ("gepa", GEPA),
        ("meta_harness", MetaHarness),
        ("reasoning_bank", ReasoningBank),
        ("reefine", ReefineMethod),
    ],
)
def test_each_built_in_name_resolves_to_its_method(name: str, method_class: type[HarnessAlgorithm]) -> None:
    assert method_reference(name, setting="evolution.method").plugin_class is method_class
    # The mapping form names the method and gives its config.
    reference = method_reference({"module": name, "config": {}}, setting="evolution.method")
    assert (reference.plugin_class, reference.config) == (method_class, {})
    # The reference of the class is the same method.
    assert method_reference(BUILTIN_METHODS[name], setting="evolution.method").plugin_class is method_class


def test_queued_harness_jobs_resolve_retired_references_without_changing_the_payload() -> None:
    method = "reef.train.harness_backend.methods.gepa:GEPA"
    feedback = "reef.train.harness_backend.methods.gepa:ScoreFeedback"
    scorer = "reef.evaluation.harness:VerifierRewardScorer"

    class CustomRecipe(HarnessEvolutionRecipe):
        algorithm = method

    evolution = {
        "method": {"module": method, "config": {"feedback": feedback}},
        "evaluation": {"tasks": ["math"], "scorer": scorer, "policy": "compare", "statistic": "mean"},
    }
    recipe = load_recipe(CustomRecipe, {"evolution": evolution}, {})
    payload = recipe.job_settings().to_json()

    settings = HarnessJobSettings.of_parameters({"harness": payload})
    algorithm = build_method(settings.method, setting="evolution.method")
    assert isinstance(algorithm, GEPA) and isinstance(algorithm.feedback, ScoreFeedback)
    assert isinstance(TaskScorer.from_setting(settings.evaluation.scorer, setting="scorer"), VerifierRewardScorer)
    assert settings == HarnessJobSettings.of_parameters(
        {"harness": payload, "objective": method, "algorithm_options": {"feedback": feedback}}
    )
    assert payload["method"] == {"module": method, "config": {"feedback": feedback}}
    assert payload["evaluation"]["scorer"] == scorer

    class CustomGEPA(GEPA):
        """A deployment method that inherits the GEPA feedback loader."""

    assert isinstance(CustomGEPA.from_config({"feedback": feedback}).feedback, ScoreFeedback)


def test_the_table_names_every_method_and_a_job_builds_a_method_by_its_name() -> None:
    assert sorted(BUILTIN_METHODS) == ["ace", "gepa", "meta_harness", "reasoning_bank", "reefine"]
    built = build_method({"module": "gepa", "config": {"minibatch_size": 2}}, setting="evolution.method")
    assert type(built) is GEPA and built.settings.minibatch_size == 2
    # A built method passes through, as a Python caller may give one.
    assert build_method(built, setting="evolution.method") is built
    with pytest.raises(PluginConfigError, match=r"unknown evolution\.method 'meta-harness'; use one of: ace, gepa"):
        method_reference("meta-harness", setting="evolution.method")


def test_a_recipe_class_names_a_built_in_method_by_its_name() -> None:
    class NamedMethod(HarnessEvolutionRecipe):
        algorithm = "ace"

    assert NamedMethod.section_defaults["evolution"]["method"] == {"module": "ace"}
    with pytest.raises(TypeError, match="algorithm is a method's name or a HarnessAlgorithm class"):

        class EmptyName(HarnessEvolutionRecipe):
            algorithm = " "


def test_a_recipe_that_names_no_built_in_method_is_refused_when_it_loads() -> None:
    class Misspelled(HarnessEvolutionRecipe):
        algorithm = "gepaa"

    # A scenario loads the recipe when it mounts it, so the mount answers this error.
    unknown = r"unknown evolution\.method 'gepaa'; use one of: ace, gepa, meta_harness, reasoning_bank, reefine"
    for recipe_class, method in ((Misspelled, {}), (HarnessEvolutionRecipe, {"method": "gepaa"})):
        with pytest.raises(RecipeConfigError, match=unknown):
            load_recipe(recipe_class, {"evolution": {**method, "evaluation": {"policy": "none"}}}, {})


def test_the_files_that_the_methods_read_ship_in_the_wheel() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = pyproject["tool"]["setuptools"]["package-data"]["reef"]
    files = [
        path.relative_to(REPO_ROOT / "reef").as_posix()
        for path in METHODS.rglob("*")
        if path.is_file() and path.suffix not in (".py", ".pyc")
    ]
    assert files
    # A pattern's * stays in one directory, as setuptools reads it.
    unlisted = [file for file in files if not any(PurePosixPath(file).match(pattern) for pattern in patterns)]
    assert unlisted == []
