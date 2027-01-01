"""Contract for Tinker's algorithms by a job's ``objective``: their resolution by a built-in name or a reference. The
algorithm is the job's loss."""

import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.trajectories import policy_trajectory

from reef.core.plugins import PluginConfigError
from reef.core.trajectory.rendering import rendered_job_data
from reef.protocol.samples import TrajectorySample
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


def test_an_unknown_name_lists_the_built_in_names():
    with pytest.raises(
        ValueError,
        match=(
            r"unknown Tinker objective 'missing': the built-in ones are group_mean_baseline, sft, tttd; "
            r"or name a 'package\.module:WeightAlgorithm' class"
        ),
    ):
        resolve_objective("missing")
    # A Slime built-in that Tinker does not hold is no Tinker name.
    with pytest.raises(ValueError, match="unknown Tinker objective 'openclawrl'"):
        resolve_objective("openclawrl")
    with pytest.raises(PluginConfigError, match=r"must be 'package\.module:ClassName'"):
        resolve_objective(":ExampleObjective")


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


def test_a_built_in_objective_resolves_in_a_process_without_the_sdk_and_torch():
    # Control resolves the objective of a job, and has no SDK and no torch.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from reef.train.tinker_backend.objectives import resolve_objective\n"
                "from reef.train.step_scheduling import StepScheduling\n"
                "algorithm = resolve_objective('tttd')\n"
                "algorithm.validate_scheduling(StepScheduling())\n"
                "assert type(algorithm).__name__ == 'TttdTinkerAlgorithm'\n"
                "assert not {'torch', 'ray', 'slime', 'tinker'} & sys.modules.keys()\n"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def rendered_attempt(name: str, reward: float, turns: int, group: str = "task") -> TrajectorySample:
    """One scored ATIF attempt of ``turns`` user/agent exchanges for reasoning-dropping rendering."""
    steps = []
    for turn in range(turns):
        steps.append({"step_id": 2 * turn + 1, "source": "user", "message": f"q{turn}"})
        steps.append({"step_id": 2 * turn + 2, "source": "agent", "message": f"a{turn}"})
    document = {
        "schema_version": "ATIF-v1.7",
        "agent": {"name": "a"},
        "steps": steps,
        "extra": {"reef": {"reward": reward, "source_agent_record_id": name}},
    }
    return TrajectorySample(document, group_id=group)


def test_group_mean_baseline_counts_multi_segment_attempt_once():
    # A 3-turn attempt (3 segments, reward 1.0) paired with a 1-turn attempt (1 segment, reward 0.0)
    # must give 50/50 weighting (+0.5 / -0.5), matching two unsegmented attempts.
    data, left_out = rendered_job_data(
        JobData("job", (rendered_attempt("a", 1.0, 3), rendered_attempt("b", 0.0, 1))),
        CharTemplate(drop_history=True),
    )
    assert left_out == ()
    assert [sample.training["segment"] for sample in data.samples[:3]] == [
        {"index": 0, "count": 3},
        {"index": 1, "count": 3},
        {"index": 2, "count": 3},
    ]
    prepared = prepare_tinker_job(
        data, "group_mean_baseline", {}, StepScheduling(), batch_size=8, kl_coef=0.0, score_centering=None
    )
    assert prepared.metrics["advantages"] == pytest.approx((0.5, 0.5, 0.5, -0.5))
    assert [row.advantage for row in prepared.steps[0]] == pytest.approx([0.5, 0.5, 0.5, -0.5])

    # A single multi-segment attempt forms a constant group and is skipped when alone.
    solo, left_out = rendered_job_data(
        JobData("solo", (rendered_attempt("solo", 1.0, 3, group="solo"),)),
        CharTemplate(drop_history=True),
    )
    assert left_out == ()
    skipped = prepare_tinker_job(
        solo, "group_mean_baseline", {"steps": 4}, StepScheduling(), batch_size=8, kl_coef=0.0, score_centering=None
    )
    assert (skipped.loss, skipped.next_algorithm_state) == (None, {"steps": 4})
    assert skipped.metrics["constant_groups"] == 1

    mixed = JobData("mixed", (*solo.samples, *data.samples))
    prepared_mixed = prepare_tinker_job(
        mixed, "group_mean_baseline", {}, StepScheduling(), batch_size=8, kl_coef=0.0, score_centering=None
    )
    assert prepared_mixed.metrics["constant_groups"] == 1
    assert prepared_mixed.metrics["advantages"] == pytest.approx((0.0, 0.0, 0.0, 0.5, 0.5, 0.5, -0.5))


def test_group_mean_baseline_rejects_mismatched_segment_reward():
    first = replace(policy_trajectory("a", (10, 11), (1,), (-0.1,), 1.0), group_id="g").with_training(
        segment={"index": 0, "count": 2}
    )
    second = replace(policy_trajectory("a", (10, 11), (1,), (-0.1,), 0.0), group_id="g").with_training(
        segment={"index": 1, "count": 2}
    )
    with pytest.raises(ValueError, match="share the same reward"):
        resolve_objective("group_mean_baseline").prepare_job(JobData("bad", (first, second)), {})


def test_tinker_tttd_counts_multi_segment_attempts_once():
    attempts = (
        rendered_attempt("p0", 1.0, 1, group="pair"),
        rendered_attempt("p1", 0.0, 2, group="pair"),
        rendered_attempt("a", 1.0, 4, group="main"),
        rendered_attempt("b", 0.5, 1, group="main"),
        rendered_attempt("c", 0.0, 1, group="main"),
        rendered_attempt("d", 0.0, 1, group="main"),
    )
    data, left_out = rendered_job_data(JobData("tttd", attempts), CharTemplate(drop_history=True))
    assert left_out == ()
    expected, beta = adaptive_entropic_advantages([1.0, 0.5, 0.0, 0.0])
    prepared = prepare_tinker_job(data, "tttd", {}, StepScheduling(), batch_size=16, kl_coef=0.0, score_centering=None)
    assert prepared.metrics["advantages"] == pytest.approx((0.0, 0.0, 0.0, *([expected[0]] * 4), *expected[1:]))
    assert prepared.metrics["adaptive_betas"] == pytest.approx((0.0, beta))
    assert prepared.metrics["small_groups"] == 1
