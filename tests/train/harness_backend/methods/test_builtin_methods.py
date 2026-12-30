"""The built-in harness methods: each name resolves to its class, a recipe names one by its name, and the files that
a method reads beside its modules ship in the wheel."""

from __future__ import annotations

import tomllib
from pathlib import Path, PurePosixPath

import pytest

from reef.core.plugins import PluginConfigError
from reef.evaluation.harness.scoring import TaskScorer, VerifierRewardScorer
from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob
from reef.train.harness_backend.methods import BUILTIN_METHODS, build_method, method_reference
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod
from reef.train.harness_backend.settings import HarnessJobSettings

REPO_ROOT = Path(__file__).resolve().parents[4]
METHODS = REPO_ROOT / "reef" / "train" / "harness_backend" / "methods"


def test_a_jobs_retired_references_resolve() -> None:
    method = "reef.train.harness_backend.methods.reefine:ReefineMethod"
    scorer = "reef.evaluation.harness:VerifierRewardScorer"

    settings = HarnessJobSettings.of_parameters({"objective": method, "algorithm_options": {"trial_timeout_s": 60}})
    assert settings.method == {"module": method, "config": {"trial_timeout_s": 60}}
    algorithm = build_method(settings.method, setting="parameters.objective")
    assert isinstance(algorithm, ReefineMethod) and algorithm.trial_timeout_s == 60
    assert isinstance(TaskScorer.from_setting(scorer, setting="scorer"), VerifierRewardScorer)


@pytest.mark.parametrize("name", sorted(BUILTIN_METHODS))
def test_each_built_in_name_and_its_reference_name_one_method(name: str) -> None:
    by_name = method_reference(name, setting="parameters.objective").plugin_class
    assert by_name is method_reference(BUILTIN_METHODS[name], setting="parameters.objective").plugin_class


def test_a_job_builds_a_method_by_its_name() -> None:
    built = build_method({"module": "reefine", "config": {"trial_timeout_s": 60}}, setting="parameters.objective")
    assert type(built) is ReefineMethod and built.trial_timeout_s == 60
    # A built method passes through, as a Python caller may give one.
    assert build_method(built, setting="parameters.objective") is built
    with pytest.raises(PluginConfigError, match=r"unknown parameters\.objective 'reefine-2'; use one of: reefine"):
        method_reference("reefine-2", setting="parameters.objective")


class EarlierCheck:
    """A mixin with the check of a method under its earlier name."""

    @classmethod
    def check_recipe(cls, config: object, descriptor: object, evaluation: object) -> None: ...


class CurrentMethod(HarnessAlgorithm):
    def run(self, job: HarnessJob) -> None: ...


class EarlierMethod(EarlierCheck, CurrentMethod):
    pass


def test_only_a_named_method_with_the_earlier_name_of_its_check_is_refused() -> None:
    assert method_reference(f"{__name__}:CurrentMethod", setting="parameters.objective").plugin_class is CurrentMethod
    with pytest.raises(
        PluginConfigError, match=r"EarlierMethod\.check_recipe is never called: name it check_job_sett"
    ):
        method_reference(f"{__name__}:EarlierMethod", setting="parameters.objective")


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
