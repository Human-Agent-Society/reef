"""Contract for Slime's algorithms by a job's ``objective``: their resolution by a built-in name or a reference, and
the loss family of each."""

import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace

import pytest
from tests.support.grouped_pg import PgAlgorithm
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.trajectories import policy_trajectory

from reef.core.plugins import PluginConfigError
from reef.train.entropic_advantages import adaptive_entropic_advantages
from reef.train.objectives import class_reference
from reef.train.slime_backend.objectives import BUILTIN_ALGORITHMS, resolve_objective
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import (
    BUILTIN_LOSS_FAMILIES,
    loss_family_reference,
    resolve_loss_family,
)
from reef.train.slime_backend.objectives.native import SlimeNativeAlgorithm
from reef.train.slime_backend.objectives.opd import OpdAlgorithm
from reef.train.slime_backend.objectives.opsd import OpsdAlgorithm
from reef.train.slime_backend.objectives.sao.algorithm import SaoAlgorithm
from reef.train.slime_backend.objectives.sdft import SdftAlgorithm
from reef.train.slime_backend.objectives.sdpo import SdpoAlgorithm
from reef.train.slime_backend.objectives.sft import SftAlgorithm
from reef.train.slime_backend.objectives.tttd.algorithm import TttdAlgorithm
from reef.train.slime_backend.reef_adapters.preparation import prepare_slime_job
from reef.train.slime_backend.signals import TrainingSignal
from reef.train.step_scheduling import StepScheduling
from reef.train.types import JobData


class ExampleObjective(SftAlgorithm):
    """Another name for the ``sft`` loss, whose jobs train nothing."""

    name = "test-example-objective"

    def prepare_job(self, batch: JobData, state: Mapping[str, object]) -> TrainingSignal:
        return TrainingSignal("skip", {**state, "skipped": True}, metrics={"reason": "no signal"})


class NamelessObjective(SlimeAlgorithm):
    loss_type = "sft_loss"

    def validate_specific_args(self, args, source):
        pass


class TextEpochsObjective(ExampleObjective):
    supports_multiple_epochs = "yes"  # type: ignore[assignment]


def plain_preparation(batch, state):
    return TrainingSignal("skip", state)


def test_a_built_in_name_resolves_to_its_algorithm_class():
    assert set(BUILTIN_ALGORITHMS) == {
        "sft",
        "slime_dataset",
        "sao",
        "sdft",
        "opd",
        "opsd",
        "sdpo",
        "tttd",
        "openclawrl",
    }
    sft = resolve_objective("sft")
    assert type(sft) is SftAlgorithm and sft.loss_family == "sft"
    # Each resolution builds a new instance, which prepares the job.
    assert resolve_objective("sft") is not sft
    assert BUILTIN_ALGORITHMS["sft"] == BUILTIN_LOSS_FAMILIES["sft"]


def test_slime_dataset_is_the_slime_family_and_prepares_no_job():
    dataset = resolve_objective("slime_dataset")
    assert type(dataset) is SlimeNativeAlgorithm
    assert dataset.loss_family == "slime" and dataset.objective_name() == "slime_dataset"
    with pytest.raises(RuntimeError, match="a dataset job trains on Slime's own rollouts"):
        dataset.prepare_job(JobData("d", ()), {})
    with pytest.raises(ValueError, match="'slime_dataset' does not support 2 epochs per job"):
        dataset.validate_scheduling(StepScheduling(epochs=2))


@pytest.mark.parametrize("family", ["importance_sampling", "slime"])
def test_a_loss_family_that_no_built_in_name_gives_is_no_job_name(family):
    assert family in BUILTIN_LOSS_FAMILIES
    with pytest.raises(ValueError, match=f"unknown Slime objective '{family}'"):
        resolve_objective(family)


def test_a_class_reference_resolves_without_any_table():
    objective = resolve_objective(f"{__name__}:ExampleObjective")
    assert isinstance(objective, ExampleObjective) and objective.loss_family == "sft"
    assert type(resolve_objective("reef.train.slime_backend.objectives.tttd.algorithm:TttdAlgorithm")) is TttdAlgorithm
    # A reference makes no name: the objective's own name stays unknown to the next resolution.
    with pytest.raises(ValueError, match="unknown Slime objective"):
        resolve_objective(ExampleObjective.name)


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("plain_preparation", "must name a class that inherits SlimeAlgorithm"),
        ("TrainingSignal", "must name a class that inherits SlimeAlgorithm"),
        ("MissingObjective", "cannot import Slime objective"),
        ("SlimeAlgorithm", "names an abstract class"),
        ("NamelessObjective", "non-empty name"),
        ("TextEpochsObjective", "supports_multiple_epochs as a bool"),
    ],
)
def test_a_reference_to_no_valid_objective_is_refused(reference, message):
    with pytest.raises(ValueError, match=message):
        resolve_objective(f"{__name__}:{reference}")


def test_an_unknown_name_lists_the_built_in_names():
    with pytest.raises(
        ValueError,
        match=(
            r"unknown Slime objective 'missing': the built-in ones are opd, openclawrl, opsd, sao, sdft, sdpo, sft, slime_dataset, tttd; "
            r"or name a 'package\.module:WeightAlgorithm' class"
        ),
    ):
        resolve_objective("missing")
    with pytest.raises(PluginConfigError, match=r"must be 'package\.module:ClassName'"):
        resolve_objective(":ExampleObjective")
    with pytest.raises(PluginConfigError, match="cannot import Slime objective"):
        resolve_objective("no_such_package.module:Objective")


def test_a_tinker_algorithm_is_no_slime_algorithm():
    with pytest.raises(ValueError, match="must name a class that inherits SlimeAlgorithm"):
        resolve_objective("reef.train.tinker_backend.objectives.tttd:TttdTinkerAlgorithm")


def test_the_workers_import_a_class_family_by_the_reference_of_the_jobs_algorithm():
    objective = resolve_objective(SLIME_ALGORITHMS["pg"])
    reference = loss_family_reference(objective)
    assert reference == SLIME_ALGORITHMS["pg"]
    assert type(resolve_loss_family(reference)) is PgAlgorithm
    # The family's name alone names no family: only a built-in family resolves by its name.
    with pytest.raises(RuntimeError, match="unsupported Slime loss family 'pg'"):
        resolve_loss_family("pg")
    # A subclass under another name keeps its base's loss family, and the workers import the subclass itself.
    example = resolve_objective(f"{__name__}:ExampleObjective")
    assert example.loss_family == "sft"
    assert loss_family_reference(example) == f"{__name__}:ExampleObjective"


@pytest.mark.parametrize(
    ("objective", "algorithm_class"),
    [("sdft", SdftAlgorithm), ("opd", OpdAlgorithm), ("opsd", OpsdAlgorithm), ("sdpo", SdpoAlgorithm)],
)
def test_a_distillation_algorithm_is_a_built_in_name(objective, algorithm_class):
    # A job names the algorithm by its short name; the driver stamps the name, and the workers import its family.
    algorithm = resolve_objective(objective)
    assert type(algorithm) is algorithm_class
    assert algorithm.objective_name() == algorithm.loss_family == objective
    assert loss_family_reference(algorithm) == objective
    assert resolve_loss_family(objective) is resolve_loss_family(BUILTIN_ALGORITHMS[objective])
    assert algorithm.worker_function_problems() == []
    # A distillation teacher scores the weights that a job starts with: one pass over the data, and on-policy data.
    assert not algorithm.supports_multiple_epochs
    assert algorithm_class.max_artifact_lag == 0


@pytest.mark.parametrize("objective", ["sft", "slime_dataset", "sdft", "opd", "opsd", "sdpo", "tttd", "openclawrl"])
def test_a_built_in_family_stays_a_name(objective):
    family = resolve_objective(objective)
    assert loss_family_reference(family) == family.loss_family
    assert BUILTIN_LOSS_FAMILIES[family.loss_family] == class_reference(type(family))


def test_a_job_checks_its_schedule_against_its_objective():
    # An objective only says what its loss tolerates: SAO's clipped ratio
    # accepts a second pass, TTTD's unclipped importance sampling does not.
    assert SaoAlgorithm.supports_multiple_epochs is True
    assert TttdAlgorithm.supports_multiple_epochs is False
    resolve_objective(SLIME_ALGORITHMS["sao"]).validate_scheduling(StepScheduling(epochs=2))
    with pytest.raises(ValueError, match="'tttd' does not support 2 epochs per job"):
        resolve_objective("tttd").validate_scheduling(StepScheduling(epochs=2))
    TttdAlgorithm().validate_scheduling(StepScheduling(shuffle=True))


def test_algorithms_keep_each_sample_its_own_rollout_by_default():
    assert SlimeAlgorithm.rollout_unit == "sample"
    assert SaoAlgorithm.rollout_unit == TttdAlgorithm.rollout_unit == "sample"


def test_a_skipped_job_keeps_the_proposed_state_without_resolving_a_loss():
    state = {"steps": 7}
    prepared = prepare_slime_job(
        JobData("empty", ()),
        f"{__name__}:ExampleObjective",
        state,
        StepScheduling(),
        step_size=1,
    )
    assert prepared.action == "skip" and prepared.payload is None
    assert prepared.next_algorithm_state == {"steps": 7, "skipped": True}
    assert state == {"steps": 7}
    assert prepared.metrics == {"reason": "no signal"}


def test_group_advantages_are_computed_before_optimizer_partitioning():
    # One sample per optimizer step: every group is split across steps, yet
    # its advantages come from the whole group because prepare ran first.
    rewards = (0.0, 2.0, 1.0, 3.0, 1.0, 0.0)
    batch = JobData(
        "two-groups",
        tuple(
            replace(policy_trajectory(str(index), (10, 11), (1,), (-0.1,), reward), group_id=str(index // 3))
            for index, reward in enumerate(rewards)
        ),
    )
    state = {"steps": 4}
    expected = tuple(
        advantage for group in (rewards[:3], rewards[3:]) for advantage in adaptive_entropic_advantages(list(group))[0]
    )
    prepared = prepare_slime_job(batch, "tttd", state, StepScheduling(), step_size=1)
    assert prepared.payload["loss"] == "tttd"
    assert prepared.payload["advantages"] == pytest.approx(expected)
    assert prepared.payload["external_step_sizes"] == [1] * 6
    assert prepared.next_algorithm_state == {"steps": 5}
    assert state == {"steps": 4}
    assert len(prepared.metrics["adaptive_betas"]) == 2


def test_a_recipe_objective_resolves_in_a_process_that_imports_only_the_recipe_class():
    # The process imports the recipe class that the config names, and nothing that registers an objective. A recipe
    # names its algorithm classes or a built-in name, and the backend imports the class. No torch, Ray or Slime loads.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from reef.control.recipe.registry import recipe_class_for\n"
                "coral = recipe_class_for('recipes.beta.coral.recipe:CoralRecipe')\n"
                "recipes = [coral] + [recipe_class_for(f'recipes.{name}.recipe:{cls}') for name, cls in (\n"
                "    ('tttd', 'TTTDRecipe'), ('openclawrl', 'OpenClawRLRecipe'))]\n"
                "from reef.train.slime_backend.objectives.loss_families import loss_family_reference, resolve_loss_family\n"
                "from reef.train.slime_backend.objectives import resolve_objective\n"
                "from reef.train.step_scheduling import StepScheduling\n"
                "names = [recipe.default_parameters('slime')['trajectory']['objective'] for recipe in recipes]\n"
                "for name in [*names, 'sao']:\n"
                "    objective = resolve_objective(name)\n"
                "    objective.validate_scheduling(StepScheduling())\n"
                "    family = resolve_loss_family(loss_family_reference(objective))\n"
                "    assert type(family) is type(objective)\n"
                "assert not {'torch', 'ray', 'slime', 'tinker'} & sys.modules.keys()\n"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
