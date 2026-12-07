"""Contract for Tinker's algorithms by a job's ``objective``: their resolution by a built-in name or a reference. The
algorithm is the job's loss."""

import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace

import pytest
from tests.support.objectives import TINKER_ALGORITHMS
from tests.support.trajectories import policy_trajectory

from recipes.beta.autoenvscaling.tinker import AutoEnvScalingAlgorithm
from recipes.tttd.advantages import adaptive_entropic_advantages
from recipes.tttd.tinker import TttdTinkerAlgorithm
from reef.core.plugins import PluginConfigError
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS, resolve_objective
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm
from reef.train.tinker_backend.objectives.losses import CrossEntropyLoss, ImportanceSamplingLoss
from reef.train.tinker_backend.preparation import prepare_tinker_job
from reef.train.tinker_backend.signals import TrainingSignal
from reef.train.types import JobData


class ExampleObjective(ImportanceSamplingLoss):
    """Another name for the ``importance_sampling`` loss, whose jobs train nothing."""

    name = "test-example-objective"

    def prepare_job(self, batch: JobData, state: Mapping[str, object]) -> TrainingSignal:
        return TrainingSignal("skip", {**state, "skipped": True}, metrics={"reason": "no signal"})


class NamelessLoss(TinkerAlgorithm):
    def inputs(self, rows, base_logprobs, *, kl_coef):
        return []


class TextEpochsObjective(ExampleObjective):
    supports_multiple_epochs = "yes"  # type: ignore[assignment]


def plain_preparation(batch, state):
    return TrainingSignal("skip", state)


def test_tinker_owns_its_built_in_name_sft_and_importance_sampling_is_no_job_name():
    assert set(BUILTIN_ALGORITHMS) == {"sft"}
    sft = resolve_objective("sft")
    assert type(sft) is CrossEntropyLoss and sft.loss_family == "sft"
    with pytest.raises(ValueError, match="unknown Tinker objective 'importance_sampling'"):
        resolve_objective("importance_sampling")


def test_a_class_reference_resolves_without_any_table():
    assert isinstance(resolve_objective(f"{__name__}:ExampleObjective"), ExampleObjective)
    # A reference makes no name: the objective's own name stays unknown to the next resolution.
    with pytest.raises(ValueError, match="unknown Tinker objective"):
        resolve_objective(ExampleObjective.name)
    # The name that deployment files and stored jobs give for autoenvscaling.
    stored = resolve_objective("recipes.beta.autoenvscaling.tinker:AutoEnvScalingTinkerObjective")
    assert type(stored) is AutoEnvScalingAlgorithm and stored.loss_family == "importance_sampling"
    # An algorithm with its own loss resolves by reference too: the algorithm is its loss.
    assert type(resolve_objective("recipes.tttd.tinker:TttdTinkerAlgorithm")) is TttdTinkerAlgorithm


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("plain_preparation", "must name a class that inherits TinkerAlgorithm"),
        ("TrainingSignal", "must name a class that inherits TinkerAlgorithm"),
        ("MissingObjective", "cannot import Tinker objective"),
        ("TinkerAlgorithm", "names an abstract class"),
        ("NamelessLoss", "non-empty name"),
        ("TextEpochsObjective", "supports_multiple_epochs as a bool"),
    ],
)
def test_a_reference_to_no_valid_algorithm_is_refused(reference, message):
    with pytest.raises(ValueError, match=message):
        resolve_objective(f"{__name__}:{reference}")


def test_a_slime_algorithm_is_no_tinker_algorithm():
    with pytest.raises(ValueError, match="must name a class that inherits TinkerAlgorithm"):
        resolve_objective("recipes.tttd.slime.algorithm:TttdAlgorithm")


def test_an_unknown_name_lists_the_built_in_names():
    with pytest.raises(
        ValueError,
        match=(
            r"unknown Tinker objective 'missing': the built-in ones are sft; "
            r"or name a 'package\.module:WeightAlgorithm' class"
        ),
    ):
        resolve_objective("missing")
    with pytest.raises(ValueError, match="unknown Tinker objective 'slime_dataset'"):
        resolve_objective("slime_dataset")
    # A recipe's algorithm is no built-in name: a job names its class by reference.
    with pytest.raises(ValueError, match="unknown Tinker objective 'tttd'"):
        resolve_objective("tttd")
    with pytest.raises(PluginConfigError, match=r"must be 'package\.module:ClassName'"):
        resolve_objective(":ExampleObjective")


def test_a_recipes_algorithm_resolves_by_its_reference_and_is_its_loss():
    assert isinstance(resolve_objective(TINKER_ALGORITHMS["tttd"]), TttdTinkerAlgorithm)


def test_a_skipped_job_keeps_the_proposed_state_without_resolving_a_loss():
    state = {"steps": 7}
    steps = prepare_tinker_job(
        JobData("empty", ()),
        f"{__name__}:ExampleObjective",
        state,
        StepScheduling(),
        batch_size=1,
        kl_coef=0.0,
        score_centering=None,
    )
    assert steps.loss is None and steps.steps == ()
    assert steps.next_algorithm_state == {"steps": 7, "skipped": True}
    assert state == {"steps": 7}
    assert steps.metrics == {"reason": "no signal"}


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
    steps = prepare_tinker_job(
        batch, TINKER_ALGORITHMS["tttd"], state, StepScheduling(), batch_size=1, kl_coef=0.0, score_centering=None
    )
    assert type(steps.loss) is TttdTinkerAlgorithm
    assert [rows[0].advantage for rows in steps.steps] == pytest.approx(expected)
    assert len(steps.steps) == 6
    assert steps.next_algorithm_state == {"steps": 5}
    assert state == {"steps": 4}
    assert len(steps.metrics["adaptive_betas"]) == 2


def test_a_recipe_objective_resolves_in_a_process_that_imports_only_the_recipe_class():
    # A recipe names its algorithm classes, so the recipe's import loads their modules. They load no SDK and no torch.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from reef.control.recipe.registry import recipe_class_for\n"
                "recipe = recipe_class_for('recipes.tttd.recipe:TTTDRecipe')\n"
                "from reef.train.tinker_backend.objectives import resolve_objective\n"
                "from reef.train.step_scheduling import StepScheduling\n"
                "algorithm = resolve_objective(recipe.default_parameters('tinker')['trajectory']['objective'])\n"
                "algorithm.validate_scheduling(StepScheduling())\n"
                "assert type(algorithm).__name__ == 'TttdTinkerAlgorithm'\n"
                "assert not {'torch', 'ray', 'slime', 'tinker'} & sys.modules.keys()\n"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
