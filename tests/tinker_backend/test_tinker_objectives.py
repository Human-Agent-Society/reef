"""Contract for Tinker's algorithms by a job's ``objective``: their resolution by a built-in name or a reference. The
algorithm is the job's loss."""

import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace

import pytest
from tests.support.trajectories import policy_trajectory

from recipes.beta.autoenvscaling.tinker import AutoEnvScalingAlgorithm
from reef.core.plugins import PluginConfigError
from reef.protocol.training.job_data import JobData
from reef.train.entropic_advantages import adaptive_entropic_advantages
from reef.train.objectives import TrainingSignal
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS, resolve_objective
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm
from reef.train.tinker_backend.objectives.group_mean_baseline import GroupMeanBaselineAlgorithm
from reef.train.tinker_backend.objectives.losses import CrossEntropyLoss, ImportanceSamplingLoss
from reef.train.tinker_backend.objectives.tttd import TttdTinkerAlgorithm
from reef.train.tinker_backend.preparation import prepare_tinker_job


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


def test_tinker_owns_its_built_in_names_and_importance_sampling_is_no_job_name():
    assert set(BUILTIN_ALGORITHMS) == {"sft", "group_mean_baseline", "tttd"}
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
    # A built-in algorithm with its own loss resolves by reference too: the algorithm is its loss.
    assert (
        type(resolve_objective("reef.train.tinker_backend.objectives.tttd:TttdTinkerAlgorithm")) is TttdTinkerAlgorithm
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
        resolve_objective(f"{__name__}:{reference}")


@pytest.mark.parametrize("attributes", [{"name": "mine"}, {"loss_family": "mine"}, {"name": "mine", "loss_fn": ""}])
def test_a_named_algorithm_without_a_loss_fn_is_refused_at_its_definition(attributes):
    with pytest.raises(TypeError, match="Mine sets no loss_fn: a named Tinker algorithm names the Tinker loss"):
        type("Mine", (NamelessLoss,), attributes)


def test_a_named_algorithm_sets_its_loss_fn_or_inherits_it():
    own = type("Own", (NamelessLoss,), {"name": "own", "loss_fn": "cispo"})
    inherited = type("Inherited", (own,), {"name": "inherited"})
    assert (own.loss_fn, inherited.loss_fn, ExampleObjective.loss_fn) == ("cispo", "cispo", "importance_sampling")


def test_a_slime_algorithm_is_no_tinker_algorithm():
    with pytest.raises(ValueError, match="must name a class that inherits TinkerAlgorithm"):
        resolve_objective("reef.train.slime_backend.objectives.tttd.algorithm:TttdAlgorithm")


def test_an_unknown_name_lists_the_built_in_names():
    with pytest.raises(
        ValueError,
        match=(
            r"unknown Tinker objective 'missing': the built-in ones are group_mean_baseline, sft, tttd; "
            r"or name a 'package\.module:WeightAlgorithm' class"
        ),
    ):
        resolve_objective("missing")
    with pytest.raises(ValueError, match="unknown Tinker objective 'slime_dataset'"):
        resolve_objective("slime_dataset")
    # A Slime built-in that Tinker does not hold is no Tinker name.
    with pytest.raises(ValueError, match="unknown Tinker objective 'openclawrl'"):
        resolve_objective("openclawrl")
    with pytest.raises(PluginConfigError, match=r"must be 'package\.module:ClassName'"):
        resolve_objective(":ExampleObjective")


def test_the_tttd_algorithm_is_a_built_in_and_is_its_loss():
    assert BUILTIN_ALGORITHMS["tttd"] == "reef.train.tinker_backend.objectives.tttd:TttdTinkerAlgorithm"
    assert type(resolve_objective("tttd")) is TttdTinkerAlgorithm


def grouped_data(groups: Mapping[str, Sequence[float]]) -> JobData:
    """A job's data with one trajectory for each reward of ``groups``, by group ID."""
    return JobData(
        "grouped",
        tuple(
            replace(policy_trajectory(f"{group}-{index}", (10, 11, 12), (1, 0), (-0.1, -0.2), reward), group_id=group)
            for group, rewards in groups.items()
            for index, reward in enumerate(rewards)
        ),
    )


@pytest.mark.parametrize(
    ("groups", "advantages"),
    [
        # The mean of a group is its own, and nothing divides by the spread of its rewards.
        ({"a": (1.0, 0.0), "b": (4.0, 0.0, 2.0)}, (0.5, -0.5, 2.0, -2.0, 0.0)),
        ({"a": (1.0, 0.9)}, (0.05, -0.05)),
        # A group of equal rewards, or of one trajectory, has exactly no advantage.
        ({"a": (0.1, 0.1, 0.1), "b": (0.7,), "c": (1.0, 0.0, 0.0, 1.0)}, (0.0, 0.0, 0.0, 0.0, 0.5, -0.5, -0.5, 0.5)),
    ],
)
def test_the_group_mean_baseline_is_the_reward_minus_the_group_mean(groups, advantages):
    algorithm = resolve_objective("group_mean_baseline")
    assert type(algorithm) is GroupMeanBaselineAlgorithm
    assert (algorithm.loss_family, algorithm.loss_fn) == ("importance_sampling", "importance_sampling")
    data = grouped_data(groups)
    signal = algorithm.prepare_job(data, {"steps": 2})
    assert (signal.action, signal.next_algorithm_state) == ("train", {"steps": 3})
    assert signal.advantages == pytest.approx(advantages)
    # AutoEnvScaling's algorithm is the same method under its own name.
    assert AutoEnvScalingAlgorithm().prepare_job(data, {"steps": 2}) == signal


def test_a_job_of_constant_groups_trains_nothing_with_the_group_mean_baseline():
    data = grouped_data({"a": (1.0, 1.0), "b": (0.0, 0.0)})
    signal = resolve_objective("group_mean_baseline").prepare_job(data, {"steps": 2})
    assert (signal.action, signal.next_algorithm_state) == ("skip", {"steps": 2})
    assert signal.metrics == {"constant_groups": 2, "skipped": "every group is constant"}


def test_the_group_mean_baseline_trains_the_masked_tokens_of_a_job():
    job = prepare_tinker_job(
        grouped_data({"a": (1.0, 0.0)}),
        "group_mean_baseline",
        {},
        StepScheduling(),
        batch_size=2,
        kl_coef=0.0,
        score_centering=None,
    )
    assert job.loss is not None and job.metrics["constant_groups"] == 0
    [step] = job.steps
    # The row is a prompt token and two response tokens, and the mask selects the first response token.
    assert [row["advantages"] for row in job.loss.inputs(step, (), kl_coef=0.0)] == [[0.5, 0.0], [-0.5, 0.0]]
    with pytest.raises(ValueError, match="does not implement a KL penalty"):
        prepare_tinker_job(
            grouped_data({"a": (1.0, 0.0)}),
            "group_mean_baseline",
            {},
            StepScheduling(),
            batch_size=2,
            kl_coef=0.1,
            score_centering=None,
        )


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
    steps = prepare_tinker_job(batch, "tttd", state, StepScheduling(), batch_size=1, kl_coef=0.0, score_centering=None)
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
                "recipe = recipe_class_for('tests.support.step_recipe:StepRecipe')\n"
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
