from __future__ import annotations

import math

import pytest
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT

from recipes.tttd import TTTDGroupedRolloutReport, TTTDJobData, TTTDRecipe, TTTDSamples, TTTDSettings
from recipes.tttd.samples import TTTDGrouping
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import Trainer
from reef.core.plugins import PluginConfigError
from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError
from reef.protocol.training.job_data import trajectory_groups
from reef.samples.base import NoSamples
from reef.samples.context import PipelineContext
from reef.train.jobs.base import JobsSettings
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling

#: The built-in name of the TTT-Discover algorithm: each job's objective on Slime and on Tinker.
TTTD = "tttd"


class _ExperimentLogger:
    def __init__(self) -> None:
        self.events = []

    def log(self, metrics, *, namespace):
        self.events.append((namespace, dict(metrics)))


def _inference(
    agent_record_id: str,
    token: int,
    *,
    artifact_id: str | None = None,
) -> AgentRecord:
    return AgentRecord.create(
        scenario="discovery",
        request_type=RequestType.INFERENCE,
        agent_record_id=agent_record_id,
        artifact_id=artifact_id,
        payload={
            "input_ids": [10, 11],
            "response": {
                "training": {
                    "tokens": [10, 11, token],
                    "loss_mask": [1],
                    "rollout_log_probs": [-0.2],
                }
            },
        },
    )


def _report(step: int, group: int, rollout: int, score: float) -> AgentRecord:
    reference = f"i-{step}-{group}-{rollout}"
    return AgentRecord.create(
        scenario="discovery",
        request_type=RequestType.REPORT,
        agent_record_id=f"r-{step}-{group}-{rollout}",
        references=(reference,),
        payload={
            "score": score,
            "references": [reference],
            "metadata": {
                "algorithm": "ttt-discover",
                "comparison_set": f"tttd-step-{step}-group-{group}",
                "step": step,
                "group": group,
                "rollout": rollout,
                "groups_per_step": 2,
                "rollouts_per_group": 3,
            },
        },
    )


def _processor(experiment_logger=None, job_samples=None, stores: PipelineStores | None = None) -> TrainingPipeline:
    # A test asks for job data of the grid's six rollouts, so one job's data is one step.
    context = PipelineContext(
        "discovery",
        report_type=TTTDGroupedRolloutReport,
        experiment_logger=experiment_logger or _ExperimentLogger(),
    )
    samples = TTTDSamples(context, TTTDSettings(groups_per_step=2, rollouts_per_group=3))
    return TrainingPipeline(
        context,
        stores=stores,
        samples=samples,
        jobs=TTTDJobData(context, samples, None, job_samples),
    )


def _recipe(config: dict) -> TTTDRecipe:
    recipe = load_recipe(TTTDRecipe, {"model": {"path": "Qwen/Qwen3-8B"}, **config}, {})
    assert isinstance(recipe, TTTDRecipe)
    return recipe


@pytest.mark.unit
def test_tttd_recipe_names_one_class_for_each_service() -> None:
    from reef.train.slime_backend.objectives import resolve_objective as slime_objective
    from reef.train.slime_backend.objectives.tttd.algorithm import TttdAlgorithm
    from reef.train.tinker_backend.objectives import resolve_objective as tinker_objective
    from reef.train.tinker_backend.objectives.tttd import TttdTinkerAlgorithm

    # control: the report type. samples and control: the two stages.
    recipe = _recipe({"data": {}})
    assert recipe.report_type is TTTDGroupedRolloutReport
    assert TTTDRecipe.pipeline_spec() == PipelineSpec(samples=TTTDSamples, jobs=TTTDJobData)
    # training: each job names the built-in tttd algorithm, which both backends resolve to their own class.
    for backend in ("slime", "tinker"):
        assert TTTDRecipe.default_parameters(backend) == {
            "trajectory": {"objective": TTTD},
            "task": {"objective": TTTD},
        }
        assert recipe.parameters_by_kind(backend)["trajectory"]["objective"] == TTTD
    assert type(slime_objective(TTTD)) is TttdAlgorithm
    assert type(tinker_objective(TTTD)) is TttdTinkerAlgorithm
    # The bound of the algorithm classes that the recipe named before: on-policy data only.
    assert recipe.max_artifact_lag == 0


@pytest.mark.unit
def test_tttd_pipeline_section_sets_the_grid_once_for_every_stage() -> None:
    recipe = _recipe(
        {
            "data": {},
            "pipeline": {
                "samples": {
                    "config": {"groups_per_step": 2, "rollouts_per_group": 3, "accept_multi_turn_policy_samples": True}
                },
            },
        }
    )

    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("discovery", report_type=recipe.report_type))

    classic = pipeline.classic_recipe
    assert isinstance(classic.samples, TTTDSamples)
    assert isinstance(classic.jobs, TTTDJobData)
    grouping = classic.samples.grouping
    assert isinstance(grouping, TTTDGrouping)
    assert (grouping.groups_per_step, grouping.rollouts_per_group) == (2, 3)
    assert (classic.jobs.groups_per_step, classic.jobs.rollouts_per_group) == (2, 3)
    assert classic.samples.exclusive_sources, "each report owns its inference record"
    assert classic.samples.settings.accept_multi_turn_policy_samples
    assert pipeline.facts.max_job_samples == 6
    # Each stage keeps its parsed settings.
    assert classic.samples.settings == TTTDSettings(
        groups_per_step=2, rollouts_per_group=3, accept_multi_turn_policy_samples=True
    )
    assert classic.jobs.settings == JobsSettings()


@pytest.mark.unit
def test_tttd_default_grid_is_the_paper_grid() -> None:
    pipeline = TrainingPipeline.of(_recipe({"data": {}}).stages(), PipelineContext("discovery"))

    classic = pipeline.classic_recipe
    assert isinstance(classic.jobs, TTTDJobData)
    assert (classic.jobs.groups_per_step, classic.jobs.rollouts_per_group) == (8, 64)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["groups_per_step", "rollouts-per-group"])
def test_tttd_refuses_the_grid_in_the_recipe_config(key: str) -> None:
    with pytest.raises(RecipeConfigError, match="does not consume"):
        _recipe({"data": {key: 2}})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        ({"samples": {"config": {"groups_per_step": 0}}}, "groups_per_step must be positive"),
        ({"samples": {"config": {"rollouts_per_group": 1}}}, "rollouts_per_group must be at least three"),
        ({"samples": {"config": {"rollouts_per_group": 2}}}, "rollouts_per_group must be at least three"),
        ({"jobs": {"config": {"groups_per_step": 2}}}, "groups_per_step"),
        ({"jobs": {"config": {"batch_size": 2}}}, "TTTDJobData: unknown config fields: batch_size"),
    ],
)
def test_tttd_refuses_a_bad_stage_config_when_the_pipeline_builds(pipeline: dict, message: str) -> None:
    recipe = _recipe({"data": {}, "pipeline": pipeline})
    with pytest.raises(PluginConfigError, match=message):
        TrainingPipeline.of(recipe.stages(), PipelineContext("discovery", report_type=recipe.report_type))


@pytest.mark.unit
def test_grid_settings_require_integer_dimensions() -> None:
    with pytest.raises(ValueError, match="groups_per_step"):
        TTTDSettings(groups_per_step=True)
    with pytest.raises(ValueError, match="rollouts_per_group"):
        TTTDSettings(rollouts_per_group=3.5)


@pytest.mark.unit
def test_the_trainer_refuses_tttd_job_samples_above_one_grid() -> None:
    def build(job_samples: int) -> Trainer:
        return Trainer.build(
            "discovery",
            memory_records("discovery"),
            pipeline_factory=lambda context, stores: _processor(job_samples=job_samples, stores=stores),
            root=STUB_ROOT,
        )

    build(6).close()
    with pytest.raises(
        PluginConfigError, match="TTTDJobData holds at most 6 samples in one job's data, not job_samples 7"
    ):
        build(7)


@pytest.mark.unit
def test_tttd_job_data_needs_the_tttd_sample_stage() -> None:
    with pytest.raises(PluginConfigError, match="TTTDJobData needs TTTDSamples"):
        TTTDJobData.from_config({}, context=PipelineContext("discovery"), samples=NoSamples(), environ={})


@pytest.mark.unit
def test_tttd_waits_for_every_rollout_in_one_policy_step() -> None:
    processor = _processor()
    for group in range(2):
        for rollout in range(3):
            processor.push(_inference(f"i-0-{group}-{rollout}", 100 + group * 3 + rollout))
            if (group, rollout) != (1, 2):
                processor.push(_report(0, group, rollout, float(group + rollout)))

    assert not processor.ready(6)

    processor.push(_report(0, 1, 2, 3.0))

    assert processor.ready(6)
    batch = processor.build_job_data(6)
    assert batch.data_id == "discovery:data:1"
    assert len(trajectory_groups(batch)) == 2
    assert [[trajectory_reward(sample) for sample in group] for group in trajectory_groups(batch)] == [
        [0.0, 1.0, 2.0],
        [1.0, 2.0, 3.0],
    ]


@pytest.mark.unit
def test_tttd_does_not_mix_complete_groups_from_different_steps() -> None:
    processor = _processor()
    for step, group in ((0, 0), (1, 1)):
        for rollout in range(3):
            processor.push(_inference(f"i-{step}-{group}-{rollout}", 100 + rollout))
            processor.push(_report(step, group, rollout, float(rollout)))

    assert not processor.ready(6)


@pytest.mark.unit
def test_tttd_accepts_one_artifact_id() -> None:
    processor = _processor()
    artifact_id = "checkpoint-1"
    for group in range(2):
        for rollout in range(3):
            processor.push(
                _inference(
                    f"i-0-{group}-{rollout}",
                    100 + group * 3 + rollout,
                    artifact_id=artifact_id,
                )
            )
            processor.push(_report(0, group, rollout, float(group + rollout)))

    assert processor.ready(6)


@pytest.mark.unit
def test_tttd_rejects_and_releases_a_step_spanning_artifact_ids(caplog) -> None:
    processor = _processor()
    with caplog.at_level("WARNING", logger="recipes.tttd.samples"):
        for group in range(2):
            for rollout in range(3):
                version = "checkpoint-1" if (group, rollout) != (1, 2) else "checkpoint-2"
                processor.push(
                    _inference(
                        f"i-0-{group}-{rollout}",
                        100 + group * 3 + rollout,
                        artifact_id=version,
                    )
                )
                processor.push(_report(0, group, rollout, float(group + rollout)))

    assert not processor.ready(6)
    assert "span artifacts" in caplog.text
    assert processor.status()["failed_steps"] == [
        {
            "step": 0,
            "reason": "mixed_artifact_ids",
            "artifact_ids": ["checkpoint-1", "checkpoint-2"],
        }
    ]
    retention = processor.classic_recipe.stage.releasable_record_ids()
    expected_ids = {
        f"{prefix}-0-{group}-{rollout}" for prefix in ("i", "r") for group in range(2) for rollout in range(3)
    }
    assert expected_ids <= retention


@pytest.mark.unit
def test_tttd_caches_policy_samples_at_push(monkeypatch) -> None:
    from reef.samples import recorded as reported_module

    calls = 0
    make_trajectory = reported_module.make_trajectory

    def counted_make_trajectory(*args, **kwargs):
        nonlocal calls
        calls += 1
        return make_trajectory(*args, **kwargs)

    monkeypatch.setattr(reported_module, "make_trajectory", counted_make_trajectory)
    processor = _processor()
    for group in range(2):
        for rollout in range(3):
            processor.push(_inference(f"i-0-{group}-{rollout}", 100 + group * 3 + rollout))
            processor.push(_report(0, group, rollout, float(group + rollout)))
            processor.ready(6)

    for _ in range(5):
        assert processor.ready(6)
    assert calls == 6


@pytest.mark.unit
def test_tttd_refuses_reports_before_their_inferences() -> None:
    processor = _processor()
    for group in range(2):
        for rollout in range(3):
            with pytest.raises(ReportValidationError, match="unavailable"):
                processor.push(_report(0, group, rollout, float(group + rollout)))
            processor.push(_inference(f"i-0-{group}-{rollout}", 100 + group * 3 + rollout))
    assert not processor.ready(6)
    for group in range(2):
        for rollout in range(3):
            processor.push(_report(0, group, rollout, float(group + rollout)))
    assert [
        [trajectory_reward(sample) for sample in group] for group in trajectory_groups(processor.build_job_data(6))
    ] == [
        [0.0, 1.0, 2.0],
        [1.0, 2.0, 3.0],
    ]


@pytest.mark.unit
def test_tttd_invalid_single_report_does_not_wait_for_missing_inference() -> None:
    processor = _processor()
    with pytest.raises(ReportValidationError):
        processor.push(_report(0, processor.classic_recipe.samples.settings.groups_per_step, 0, 1.0))
    assert not processor.ready(6)


@pytest.mark.unit
def test_tttd_filters_constant_groups_after_step_barrier() -> None:
    processor = _processor()
    rewards = ((1.0, 1.0, 1.0), (1.0, 2.0, 3.0))
    for group in range(2):
        for rollout in range(3):
            processor.push(_inference(f"i-0-{group}-{rollout}", 100 + group * 3 + rollout))
            processor.push(_report(0, group, rollout, rewards[group][rollout]))

    batch = processor.build_job_data(6)

    assert len(trajectory_groups(batch)) == 1
    assert [trajectory_reward(sample) for sample in trajectory_groups(batch)[0]] == [1.0, 2.0, 3.0]


@pytest.mark.unit
def test_tttd_logs_full_grid_reward_and_filter_metrics() -> None:
    experiment_logger = _ExperimentLogger()
    processor = _processor(experiment_logger)
    rewards = ((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
    for group in range(2):
        for rollout in range(3):
            processor.push(_inference(f"i-0-{group}-{rollout}", 100 + group * 3 + rollout))
            processor.push(_report(0, group, rollout, rewards[group][rollout]))

    processor.build_job_data(6)

    assert len(experiment_logger.events) == 1
    namespace, metrics = experiment_logger.events[0]
    assert namespace == "tttd"
    assert metrics == {
        "step": 0,
        "grid_groups": 2,
        "grid_rollouts": 6,
        "reward_min": 0.0,
        "reward_max": 3.0,
        "reward_mean": 1.0,
        "reward_std": pytest.approx(math.sqrt(4 / 3)),
        "reward_zero_fraction": 0.5,
        "constant_groups": 1,
        "constant_groups_removed": 1,
        "training_groups": 1,
        "training_rollouts": 3,
    }


@pytest.mark.unit
def test_tttd_keeps_one_group_when_all_rewards_are_constant() -> None:
    processor = _processor()
    for group in range(2):
        for rollout in range(3):
            processor.push(_inference(f"i-0-{group}-{rollout}", 100 + group * 3 + rollout))
            processor.push(_report(0, group, rollout, 1.0))

    batch = processor.build_job_data(6)
    result = prepare_slime_job(batch, TTTD, {}, StepScheduling(), step_size=6)

    assert len(trajectory_groups(batch)) == 1
    assert result.payload is not None
    assert result.payload["advantages"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-10)
    assert result.payload["loss"] == "tttd"
    assert result.payload["rollout_ids"] == [0, 1, 2]
    assert result.payload["external_step_sizes"] == [3]
