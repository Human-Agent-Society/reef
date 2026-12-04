"""Contract for Tinker's algorithms by a job's ``objective``: their resolution through the recipe's declaration and
the built-in names. The algorithm is the job's loss."""

import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace

import pytest
from tests.support.trajectories import policy_trajectory

from recipes.beta.autoenvscaling.tinker import AutoEnvScalingAlgorithm
from recipes.tttd.advantages import adaptive_entropic_advantages
from recipes.tttd.recipe import TTTDRecipe
from recipes.tttd.tinker import TttdTinkerAlgorithm
from reef.core.plugins import PluginConfigError
from reef.train.objectives import NO_RECIPE_OBJECTIVES, RecipeObjectives
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS, resolve_objective
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm
from reef.train.tinker_backend.objectives.losses import CrossEntropyLoss, ImportanceSamplingLoss
from reef.train.tinker_backend.preparation import prepare_tinker_job
from reef.train.tinker_backend.schedule import StepScheduling
from reef.train.tinker_backend.signals import TrainingSignal
from reef.train.types import JobData


class ExampleObjective(ImportanceSamplingLoss):
    """Another name for the ``importance_sampling`` loss, whose jobs train nothing."""

    name = "test-example-objective"

    def prepare_job(self, batch: JobData, state: Mapping[str, object]) -> TrainingSignal:
        return TrainingSignal("skip", {**state, "skipped": True}, metrics={"reason": "no signal"})


class MisnamedObjective(ExampleObjective):
    name = "test-another-name"


class NamelessLoss(TinkerAlgorithm):
    def inputs(self, rows, base_logprobs, *, kl_coef):
        return []


class TextEpochsObjective(ExampleObjective):
    supports_multiple_epochs = "yes"  # type: ignore[assignment]


def plain_preparation(batch, state):
    return TrainingSignal("skip", state)


EXAMPLE = RecipeObjectives({ExampleObjective.name: f"{__name__}:ExampleObjective"})


def test_a_name_that_the_recipe_provides_resolves_to_its_class():
    assert isinstance(resolve_objective(ExampleObjective.name, EXAMPLE), ExampleObjective)
    misnamed = RecipeObjectives({ExampleObjective.name: f"{__name__}:MisnamedObjective"})
    with pytest.raises(ValueError, match="whose name is 'test-another-name'"):
        resolve_objective(ExampleObjective.name, misnamed)
    # The recipe's name comes first: a recipe may provide a built-in name.
    shadowing = RecipeObjectives({"sft": f"{__name__}:ExampleObjective"})
    with pytest.raises(ValueError, match="provides objective 'sft' as a class whose name is 'test-example-objective'"):
        resolve_objective("sft", shadowing)


def test_tinker_owns_its_built_in_name_sft_and_importance_sampling_is_no_job_name():
    assert set(BUILTIN_ALGORITHMS) == {"sft"}
    sft = resolve_objective("sft", EXAMPLE)
    assert type(sft) is CrossEntropyLoss and sft.loss_family == "sft"
    with pytest.raises(ValueError, match="unknown Tinker objective 'importance_sampling'"):
        resolve_objective("importance_sampling", NO_RECIPE_OBJECTIVES)


def test_a_class_reference_resolves_without_a_recipe_declaration():
    assert isinstance(resolve_objective(f"{__name__}:ExampleObjective", NO_RECIPE_OBJECTIVES), ExampleObjective)
    # A reference makes no name: the objective's own name stays unknown to the next resolution.
    with pytest.raises(ValueError, match="unknown Tinker objective"):
        resolve_objective(ExampleObjective.name, NO_RECIPE_OBJECTIVES)
    # The name that deployment files and stored jobs give for autoenvscaling.
    stored = resolve_objective(
        "recipes.beta.autoenvscaling.tinker:AutoEnvScalingTinkerObjective", NO_RECIPE_OBJECTIVES
    )
    assert type(stored) is AutoEnvScalingAlgorithm and stored.loss_family == "importance_sampling"
    # An algorithm with its own loss resolves by reference too: the algorithm is its loss.
    assert (
        type(resolve_objective("recipes.tttd.tinker:TttdTinkerAlgorithm", NO_RECIPE_OBJECTIVES)) is TttdTinkerAlgorithm
    )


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
        resolve_objective(f"{__name__}:{reference}", NO_RECIPE_OBJECTIVES)


def test_a_slime_algorithm_is_no_tinker_algorithm():
    with pytest.raises(ValueError, match="must name a class that inherits TinkerAlgorithm"):
        resolve_objective("recipes.tttd.slime.algorithm:TttdAlgorithm", NO_RECIPE_OBJECTIVES)


def test_an_unknown_name_lists_the_names_of_the_recipe_and_the_built_ins():
    with pytest.raises(
        ValueError,
        match=(
            r"unknown Tinker objective 'missing': the recipe provides test-example-objective; "
            r"the built-in ones are sft; or name a 'package\.module:WeightAlgorithm' class"
        ),
    ):
        resolve_objective("missing", EXAMPLE)
    with pytest.raises(ValueError, match="unknown Tinker objective 'slime_dataset': the recipe provides none"):
        resolve_objective("slime_dataset", NO_RECIPE_OBJECTIVES)
    with pytest.raises(PluginConfigError, match=r"must be 'package\.module:ClassName'"):
        resolve_objective(":ExampleObjective", NO_RECIPE_OBJECTIVES)


def test_a_recipe_provides_its_algorithm_which_is_its_loss():
    assert isinstance(resolve_objective("tttd", TTTDRecipe.objectives["tinker"]), TttdTinkerAlgorithm)


def test_a_skipped_job_keeps_the_proposed_state_without_resolving_a_loss():
    state = {"steps": 7}
    steps = prepare_tinker_job(
        JobData("empty", ()),
        ExampleObjective.name,
        state,
        StepScheduling(),
        batch_size=1,
        kl_coef=0.0,
        score_centering=None,
        objectives=EXAMPLE,
    )
    assert steps.loss is None and steps.steps == ()
    assert steps.next_algorithm_state == {"steps": 7, "skipped": True}
    assert state == {"steps": 7}
    assert steps.metrics == {"reason": "no signal"}


def test_group_advantages_are_computed_before_optimizer_partitioning():
    # One sample per optimizer step: every group is split across steps, yet
    # its advantages come from the whole group because prepare ran first.
    rewards = (0.0, 2.0, 3.0, 1.0)
    batch = JobData(
        "two-groups",
        tuple(
            replace(policy_trajectory(str(index), (10, 11), (1,), (-0.1,), reward), group_id=str(index // 2))
            for index, reward in enumerate(rewards)
        ),
    )
    state = {"steps": 4}
    expected = tuple(
        advantage for group in (rewards[:2], rewards[2:]) for advantage in adaptive_entropic_advantages(list(group))[0]
    )
    recipe = TTTDRecipe.objectives["tinker"]
    steps = prepare_tinker_job(
        batch, "tttd", state, StepScheduling(), batch_size=1, kl_coef=0.0, score_centering=None, objectives=recipe
    )
    assert type(steps.loss) is TttdTinkerAlgorithm
    assert [rows[0].advantage for rows in steps.steps] == pytest.approx(expected)
    assert len(steps.steps) == 4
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
                "from reef.recipe.registry import recipe_class_for\n"
                "recipe = recipe_class_for('recipes.tttd.recipe:TTTDRecipe')\n"
                "from reef.train.tinker_backend.objectives import resolve_objective\n"
                "from reef.train.tinker_backend.schedule import StepScheduling\n"
                "declared = recipe.objectives['tinker']\n"
                "algorithm = resolve_objective(recipe.default_parameters()['trajectory']['objective'], declared)\n"
                "algorithm.validate_scheduling(StepScheduling())\n"
                "assert type(algorithm).__name__ == 'TttdTinkerAlgorithm'\n"
                "assert not {'torch', 'ray', 'slime', 'tinker'} & sys.modules.keys()\n"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
