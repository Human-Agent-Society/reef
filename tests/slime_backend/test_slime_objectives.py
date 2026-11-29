"""Contract for Slime's objectives: their resolution through the recipe, and the loss family that each selects."""

import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace

import pytest
from tests.support.objectives import SLIME_OBJECTIVES
from tests.support.trajectories import policy_trajectory

from recipes.sao.slime import SaoObjective
from recipes.tttd.objective import adaptive_entropic_advantages
from recipes.tttd.recipe import TTTDRecipe
from recipes.tttd.slime import TttdObjective
from reef.core.plugins import PluginConfigError
from reef.train.objectives import NO_RECIPE_OBJECTIVES, RecipeObjectives
from reef.train.slime_backend.loss_families import loss_family_reference, resolve_loss_family
from reef.train.slime_backend.objectives import BUILTIN_OBJECTIVES, SftObjective, SlimeObjective, resolve_objective
from reef.train.slime_backend.reef_adapters.preparation import prepare_slime_job
from reef.train.slime_backend.schedule import StepScheduling
from reef.train.slime_backend.signals import TrainingSignal
from reef.train.types import JobData


class ExampleObjective(SlimeObjective):
    name = "test-example-objective"
    loss_family = "sft"

    def prepare(self, batch: JobData, state: Mapping[str, object]) -> TrainingSignal:
        return TrainingSignal("skip", {**state, "skipped": True}, metrics={"reason": "no signal"})


class MisnamedObjective(ExampleObjective):
    name = "test-another-name"


class NoFamilyObjective(ExampleObjective):
    loss_family = ""


class TextEpochsObjective(ExampleObjective):
    supports_multiple_epochs = "yes"  # type: ignore[assignment]


def plain_preparation(batch, state):
    return TrainingSignal("skip", state)


EXAMPLE = RecipeObjectives({ExampleObjective.name: f"{__name__}:ExampleObjective"})


def test_a_name_that_the_recipe_provides_resolves_to_its_class():
    objective = resolve_objective(ExampleObjective.name, EXAMPLE)
    assert isinstance(objective, ExampleObjective)
    # The recipe's name comes first: a recipe may provide a built-in name.
    shadowing = RecipeObjectives({"sft": f"{__name__}:ExampleObjective"})
    with pytest.raises(ValueError, match="provides objective 'sft' as a class whose name is 'test-example-objective'"):
        resolve_objective("sft", shadowing)
    misnamed = RecipeObjectives({ExampleObjective.name: f"{__name__}:MisnamedObjective"})
    with pytest.raises(ValueError, match="whose name is 'test-another-name'"):
        resolve_objective(ExampleObjective.name, misnamed)


def test_a_built_in_name_resolves_without_a_recipe_declaration():
    assert set(BUILTIN_OBJECTIVES) == {"sft", "slime_dataset"}
    assert isinstance(resolve_objective("sft", NO_RECIPE_OBJECTIVES), SftObjective)
    assert resolve_objective("sft", EXAMPLE) is BUILTIN_OBJECTIVES["sft"]
    assert resolve_objective("slime_dataset", NO_RECIPE_OBJECTIVES).loss_family == "slime"


def test_a_class_reference_resolves_without_a_recipe_declaration():
    objective = resolve_objective(f"{__name__}:ExampleObjective", NO_RECIPE_OBJECTIVES)
    assert isinstance(objective, ExampleObjective)
    # A reference makes no name: the objective's own name stays unknown to the next resolution.
    with pytest.raises(ValueError, match="unknown Slime objective"):
        resolve_objective(ExampleObjective.name, NO_RECIPE_OBJECTIVES)


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("plain_preparation", "must name a class that inherits SlimeObjective"),
        ("TrainingSignal", "must name a class that inherits SlimeObjective"),
        ("MissingObjective", "cannot import Slime objective"),
        ("SlimeObjective", "names an abstract class"),
        ("NoFamilyObjective", "non-empty loss_family"),
        ("TextEpochsObjective", "supports_multiple_epochs as a bool"),
    ],
)
def test_a_reference_to_no_valid_objective_is_refused(reference, message):
    with pytest.raises(ValueError, match=message):
        resolve_objective(f"{__name__}:{reference}", NO_RECIPE_OBJECTIVES)


def test_an_unknown_name_lists_the_names_of_the_recipe_and_the_built_ins():
    with pytest.raises(
        ValueError,
        match=(
            r"unknown Slime objective 'missing': the recipe provides test-example-objective; "
            r"the built-in ones are sft, slime_dataset; or name a 'package\.module:Objective' class"
        ),
    ):
        resolve_objective("missing", EXAMPLE)
    with pytest.raises(ValueError, match="the recipe provides none"):
        resolve_objective("tttd", NO_RECIPE_OBJECTIVES)
    with pytest.raises(PluginConfigError, match=r"must be 'package\.module:ClassName'"):
        resolve_objective(":ExampleObjective", NO_RECIPE_OBJECTIVES)
    with pytest.raises(PluginConfigError, match="cannot import Slime objective"):
        resolve_objective("no_such_package.module:Objective", NO_RECIPE_OBJECTIVES)


def test_a_recipe_declaration_holds_names_and_class_references():
    with pytest.raises(ValueError, match=r"must be a 'package\.module:Name' reference"):
        RecipeObjectives({"x": "no_colon"})
    with pytest.raises(ValueError, match="a name is non-empty and has no ':'"):
        RecipeObjectives({"a:b": f"{__name__}:ExampleObjective"})
    with pytest.raises(ValueError, match="take no keys"):
        RecipeObjectives.from_json({"objective": {}})
    assert RecipeObjectives.from_json(SLIME_OBJECTIVES.to_json()) == SLIME_OBJECTIVES


def test_a_recipe_provides_its_loss_family_with_its_objective():
    recipe = TTTDRecipe.objectives["slime"]
    objective = resolve_objective("tttd", recipe)
    assert resolve_loss_family(objective.loss_family, recipe).loss_family == "tttd"
    # The worker process imports the family by the reference that the driver stamps.
    assert loss_family_reference("tttd", recipe) == "recipes.tttd.slime:TttdAlgorithm"
    assert loss_family_reference("tttd") is None


def test_a_job_checks_its_schedule_against_its_objective():
    # An objective only says what its loss tolerates: SAO's clipped ratio
    # accepts a second pass, TTTD's unclipped importance sampling does not.
    assert SaoObjective.supports_multiple_epochs is True
    assert TttdObjective.supports_multiple_epochs is False
    resolve_objective("sao", SLIME_OBJECTIVES).validate_scheduling(StepScheduling(epochs=2))
    with pytest.raises(ValueError, match="'tttd' does not support 2 epochs per job"):
        resolve_objective("tttd", SLIME_OBJECTIVES).validate_scheduling(StepScheduling(epochs=2))
    TttdObjective().validate_scheduling(StepScheduling(shuffle=True))


def test_objectives_keep_each_sample_its_own_rollout_by_default():
    assert SlimeObjective.rollout_unit == "sample"
    assert SaoObjective.rollout_unit == TttdObjective.rollout_unit == "sample"


def test_a_skipped_job_keeps_the_proposed_state_without_resolving_a_loss():
    state = {"steps": 7}
    prepared = prepare_slime_job(
        JobData("empty", ()),
        f"{__name__}:ExampleObjective",
        state,
        StepScheduling(),
        step_size=1,
        objectives=NO_RECIPE_OBJECTIVES,
    )
    assert prepared.action == "skip" and prepared.payload is None
    assert prepared.next_algorithm_state == {"steps": 7, "skipped": True}
    assert state == {"steps": 7}
    assert prepared.metrics == {"reason": "no signal"}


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
    prepared = prepare_slime_job(
        batch, "tttd", state, StepScheduling(), step_size=1, objectives=TTTDRecipe.objectives["slime"]
    )
    assert prepared.payload["loss"] == "tttd"
    assert prepared.payload["advantages"] == pytest.approx(expected)
    assert prepared.payload["external_step_sizes"] == [1, 1, 1, 1]
    assert prepared.next_algorithm_state == {"steps": 5}
    assert state == {"steps": 4}
    assert len(prepared.metrics["adaptive_betas"]) == 2


def test_a_recipe_objective_resolves_in_a_process_that_imports_only_the_recipe_class():
    # The process imports the recipe class that the config names, and nothing that registers an objective. CORAL
    # names TTTD's classes in its declaration, so no module of recipes.tttd loads before the resolution.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from reef.recipe.registry import recipe_class_for\n"
                "coral = recipe_class_for('recipes.beta.coral.recipe:CoralRecipe')\n"
                "assert not {name for name in sys.modules if name.startswith('recipes.tttd')}\n"
                "recipes = [coral] + [recipe_class_for(f'recipes.{name}.recipe:{cls}') for name, cls in (\n"
                "    ('tttd', 'TTTDRecipe'), ('sao', 'SAORecipe'), ('openclawrl', 'OpenClawRLRecipe'))]\n"
                "assert not {'recipes.tttd.slime', 'recipes.tttd.tinker', 'recipes.sao.slime'} & sys.modules.keys()\n"
                "from reef.train.slime_backend.loss_families import loss_family_reference, resolve_loss_family\n"
                "from reef.train.slime_backend.objectives import resolve_objective\n"
                "from reef.train.slime_backend.schedule import StepScheduling\n"
                "for recipe in recipes:\n"
                "    declared = recipe.objectives['slime']\n"
                "    objective = resolve_objective(recipe.default_parameters()['trajectory']['objective'], declared)\n"
                "    objective.validate_scheduling(StepScheduling())\n"
                "    family = resolve_loss_family(objective.loss_family, declared)\n"
                "    assert loss_family_reference(family.loss_family, declared).endswith(':' + type(family).__name__)\n"
                "assert not {'torch', 'ray', 'slime', 'tinker'} & sys.modules.keys()\n"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
