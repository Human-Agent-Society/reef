from __future__ import annotations

import math
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.trajectories import policy_trajectory

from recipes.tttd import TTTDGroupedRolloutReport, TTTDJobData, TTTDRecipe, TTTDSamples, TTTDSettings
from recipes.tttd.advantages import adaptive_entropic_advantages
from recipes.tttd.samples import TTTDGrouping
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import Trainer
from reef.core import AgentRecord, RequestType
from reef.core.plugins import PluginConfigError
from reef.core.reports import ReportValidationError
from reef.core.trajectory.atif import trajectory_reward
from reef.recipe.config import RecipeConfigError
from reef.recipe.loading import load_recipe
from reef.recipe.stages import PipelineSpec
from reef.samples import NoSamples
from reef.train import PipelineContext
from reef.train.objectives import RecipeObjectives
from reef.train.sample2job import JobsSettings
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.reef_adapters.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from reef.train.types import TrajectorySample, trajectory_groups

#: The objectives and loss families that the TTT-Discover recipe provides on Slime.
TTTD = TTTDRecipe.objectives["slime"]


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


def _processor(experiment_logger=None, job_samples=None) -> TrainingPipeline:
    # A test asks for job data of the grid's six rollouts, so one job's data is one step.
    context = PipelineContext(
        "discovery",
        report_type=TTTDGroupedRolloutReport,
        experiment_logger=experiment_logger or _ExperimentLogger(),
    )
    record2sample = TTTDSamples(context, TTTDSettings(groups_per_step=2, rollouts_per_group=3))
    return TrainingPipeline(
        context,
        samples=record2sample,
        sample2job=TTTDJobData(context, record2sample, None, job_samples),
    )


def _recipe(config: dict) -> TTTDRecipe:
    recipe = load_recipe(TTTDRecipe, {"model": {"path": "Qwen/Qwen3-8B"}, **config}, {})
    assert isinstance(recipe, TTTDRecipe)
    return recipe


@pytest.mark.unit
def test_tttd_recipe_names_one_class_for_each_service() -> None:
    from recipes.tttd.slime.algorithm import TttdAlgorithm
    from recipes.tttd.tinker import TttdTinkerAlgorithm

    # control: the report type. samples and control: the two stages.
    assert _recipe({"data": {}}).report_type is TTTDGroupedRolloutReport
    assert TTTDRecipe.pipeline_spec() == PipelineSpec(samples=TTTDSamples, sample2job=TTTDJobData)
    # training: each job names the algorithm as its objective, and each backend imports its class by reference.
    assert TTTDRecipe.default_parameters() == {"trajectory": {"objective": "tttd"}, "task": {"objective": "tttd"}}
    slime, tinker = "recipes.tttd.slime.algorithm:TttdAlgorithm", "recipes.tttd.tinker:TttdTinkerAlgorithm"
    assert TTTDRecipe.objectives == {
        "slime": RecipeObjectives({"tttd": slime}, {"tttd": slime}),
        "tinker": RecipeObjectives({"tttd": tinker}, {"tttd": tinker}),
    }
    assert (TttdAlgorithm.loss_family, TttdTinkerAlgorithm.loss_family) == ("tttd", "tttd")
    assert TttdAlgorithm.worker_functions() == {
        "token_advantages": "recipes.tttd.slime.worker:tttd_advantages",
        "loss": "recipes.tttd.slime.worker:tttd_loss",
    }


@pytest.mark.unit
def test_tttd_pipeline_section_sets_the_grid_once_for_every_stage() -> None:
    recipe = _recipe(
        {
            "data": {},
            "pipeline": {
                "record2sample": {
                    "config": {"groups_per_step": 2, "rollouts_per_group": 3, "accept_multi_turn_policy_samples": True}
                },
            },
        }
    )

    pipeline = TrainingPipeline.of(recipe.stages(), PipelineContext("discovery", report_type=recipe.report_type))

    assert isinstance(pipeline.samples, TTTDSamples)
    assert isinstance(pipeline.sample2job, TTTDJobData)
    grouping = pipeline.samples.grouping
    assert isinstance(grouping, TTTDGrouping)
    assert (grouping.groups_per_step, grouping.rollouts_per_group) == (2, 3)
    assert (pipeline.sample2job.groups_per_step, pipeline.sample2job.rollouts_per_group) == (2, 3)
    assert pipeline.samples.exclusive_sources, "each report owns its inference record"
    assert pipeline.samples.settings.accept_multi_turn_policy_samples
    assert pipeline.sample2job.max_job_samples == 6
    # Each stage keeps its parsed settings.
    assert pipeline.samples.settings == TTTDSettings(
        groups_per_step=2, rollouts_per_group=3, accept_multi_turn_policy_samples=True
    )
    assert pipeline.sample2job.settings == JobsSettings()


@pytest.mark.unit
def test_tttd_default_grid_is_the_paper_grid() -> None:
    pipeline = TrainingPipeline.of(_recipe({"data": {}}).stages(), PipelineContext("discovery"))

    assert isinstance(pipeline.sample2job, TTTDJobData)
    assert (pipeline.sample2job.groups_per_step, pipeline.sample2job.rollouts_per_group) == (8, 64)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["groups_per_step", "rollouts-per-group"])
def test_tttd_refuses_the_grid_in_the_recipe_config(key: str) -> None:
    with pytest.raises(RecipeConfigError, match="does not consume"):
        _recipe({"data": {key: 2}})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        ({"record2sample": {"config": {"groups_per_step": 0}}}, "groups_per_step must be positive"),
        ({"record2sample": {"config": {"rollouts_per_group": 1}}}, "rollouts_per_group must be at least three"),
        ({"record2sample": {"config": {"rollouts_per_group": 2}}}, "rollouts_per_group must be at least three"),
        ({"sample2job": {"config": {"groups_per_step": 2}}}, "groups_per_step"),
        ({"sample2job": {"config": {"batch_size": 2}}}, "TTTDJobData: unknown config fields: batch_size"),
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
            pipeline_factory=lambda context: _processor(job_samples=job_samples),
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
        TTTDJobData.from_config({}, context=PipelineContext("discovery"), record2sample=NoSamples(), environ={})


@pytest.mark.unit
def test_tttd_backend_contract_owns_its_dynamic_function_paths() -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.loss_families import resolve_objective_paths

    args = SimpleNamespace(
        loss_family="tttd",
        # The driver stamps the family's reference, which a worker imports.
        loss_family_ref=TTTD.loss_families["tttd"],
        compute_advantages_and_returns=True,
        kl_coef=0.1,
    )

    resolve_objective_paths(args)

    assert args.custom_loss_function_path.endswith("recipes.tttd.slime.worker.tttd_loss")
    assert args.custom_advantage_function_path.endswith("recipes.tttd.slime.worker.tttd_advantages")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"compute_advantages_and_returns": False}, "advantage computation"),
        ({"kl_coef": 0.0}, "kl-coef"),
        ({"kl_coef": -0.1}, "kl-coef"),
        ({"kl_coef": float("nan")}, "kl-coef"),
        ({"kl_coef": float("inf")}, "kl-coef"),
        ({"kl_coef": float("-inf")}, "kl-coef"),
        ({"kl_coef": True}, "kl-coef"),
        ({"kl_coef": None}, "kl-coef"),
    ],
)
def test_tttd_backend_contract_rejects_objective_drift(overrides, message) -> None:
    tttd = resolve_loss_family("tttd", TTTD)
    values = {
        "compute_advantages_and_returns": True,
        "kl_coef": 0.1,
    }
    values.update(overrides)

    with pytest.raises(RuntimeError, match=message):
        tttd.validate_specific_args(SimpleNamespace(**values), "reef.recipe=tttd")


@pytest.mark.unit
def test_tttd_accepts_any_positive_kl_coef() -> None:
    # The paper's 0.1 is a default, not an invariant: any positive coefficient
    # keeps the reference-model group alive and scales the KL correction.
    tttd = resolve_loss_family("tttd", TTTD)
    tttd.validate_specific_args(
        SimpleNamespace(compute_advantages_and_returns=True, kl_coef=0.2),
        "reef.recipe=tttd",
    )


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
    retention = processor.stage.releasable_record_ids()
    expected_ids = {
        f"{prefix}-0-{group}-{rollout}" for prefix in ("i", "r") for group in range(2) for rollout in range(3)
    }
    assert expected_ids <= retention


@pytest.mark.unit
def test_tttd_caches_policy_samples_at_push(monkeypatch) -> None:
    from reef.samples import assembly as reported_module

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
        processor.push(_report(0, processor.samples.settings.groups_per_step, 0, 1.0))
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
    result = prepare_slime_job(batch, "tttd", {}, StepScheduling(), step_size=6, objectives=TTTD)

    assert len(trajectory_groups(batch)) == 1
    assert result.payload is not None
    assert result.payload["advantages"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-10)
    assert result.payload["loss"] == "tttd"
    assert result.payload["rollout_ids"] == [0, 1, 2]
    assert result.payload["external_step_sizes"] == [3]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        (
            [1.0, 2.0, 3.0, 4.0],
            [-0.9696331024169922, -0.8666980266571045, -0.338700532913208, 8.865418434143066],
        ),
        (
            [0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0],
            [
                -0.8313751220703125,
                -0.7453605532646179,
                -0.8313751220703125,
                -0.7453605532646179,
                -0.6131024360656738,
                -0.4065307378768921,
                0.47480976581573486,
                8.595550537109375,
            ],
        ),
    ],
)
def test_adaptive_entropic_advantages_match_pinned_reference(rewards, expected) -> None:
    advantages, beta = adaptive_entropic_advantages(rewards)

    # Pinned from the original float32 torch implementation; the pure-math
    # port uses float64 so values match well within this tolerance.
    assert advantages == pytest.approx(expected, rel=1e-6, abs=1e-7)
    assert math.isfinite(beta)


@pytest.mark.unit
def test_adaptive_entropic_advantages_refuse_a_group_of_two() -> None:
    # The KL of two rollouts never reaches log(2), so the winner's advantage approaches 1 / epsilon = 1e12.
    with pytest.raises(ValueError, match="at least three"):
        adaptive_entropic_advantages([1.0, 0.0])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ([1.0, 0.0, 0.0], [16.257184585763422, -0.8904540844965134, -0.8904540844965134]),
        ([1.0, 1.0, 0.0, 0.0], [2.0, 2.0, -1.0, -1.0]),
        ([1.0, 1.0, 1.0, 0.0], [0.5, 0.5, 0.5, -1.0]),
    ],
)
def test_adaptive_entropic_advantages_are_bounded_for_three_rollouts_and_ties(rewards, expected) -> None:
    advantages, _ = adaptive_entropic_advantages(rewards)

    assert advantages == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.unit
def test_importance_sampling_surrogate_is_unclipped() -> None:
    torch = pytest.importorskip("torch")
    from recipes.tttd.slime.worker import importance_sampling_surrogate

    current = torch.tensor([0.0, math.log(4.0)], requires_grad=True)
    rollout = torch.zeros(2)
    advantages = torch.tensor([2.0, -3.0])

    loss = importance_sampling_surrogate(current, rollout, advantages)

    assert loss.tolist() == pytest.approx([-2.0, 12.0])
    loss.sum().backward()
    assert current.grad is not None
    assert current.grad.tolist() == pytest.approx([-2.0, 12.0])


@pytest.mark.unit
def test_tttd_custom_loss_uses_rollout_log_probs_without_clipping(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from recipes.tttd.slime.worker import tttd_loss

    module_name = "slime.backends.megatron_utils.loss"
    fake_loss_module = ModuleType(module_name)
    fake_loss_module.get_log_probs_and_entropy = lambda logits, **_: (
        torch.empty(0),
        {"log_probs": [logits.reshape(-1)]},
    )
    fake_loss_module.get_rollout_top_p_logprob_kwargs = lambda *_: {}
    monkeypatch.setitem(sys.modules, module_name, fake_loss_module)

    logits = torch.tensor([0.0, math.log(4.0)], requires_grad=True)
    batch = {
        "log_probs": [torch.zeros(2)],
        "advantages": [torch.tensor([2.0, -3.0])],
        "unconcat_tokens": [torch.tensor([1, 2, 3])],
        "total_lengths": [3],
        "response_lengths": [2],
        # The reference removes this mask before applying policy loss. A
        # forced two-phase prefill token therefore still contributes.
        "loss_masks": [torch.tensor([1.0, 0.0])],
        "step_global_batch_size": 1,
    }

    loss, metrics = tttd_loss(
        SimpleNamespace(use_rollout_logprobs=False),
        batch,
        logits,
        torch.mean,
    )

    # Tinker's built-in importance_sampling primitive sum-reduces tokens.
    assert loss.item() == pytest.approx(10.0)
    assert metrics["importance_ratio"].item() == pytest.approx(2.5)
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.tolist() == pytest.approx([-2.0, 12.0])


@pytest.mark.unit
def test_tttd_custom_loss_cancels_slime_dynamic_batch_normalization(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from recipes.tttd.slime.worker import tttd_loss

    module_name = "slime.backends.megatron_utils.loss"
    fake_loss_module = ModuleType(module_name)
    fake_loss_module.get_log_probs_and_entropy = lambda logits, **_: (
        torch.empty(0),
        {"log_probs": [logits.reshape(-1)]},
    )
    fake_loss_module.get_rollout_top_p_logprob_kwargs = lambda *_: {}
    monkeypatch.setitem(sys.modules, module_name, fake_loss_module)

    logits = torch.zeros(2, requires_grad=True)
    batch = {
        "log_probs": [torch.zeros(2)],
        "advantages": [torch.tensor([1.0, 1.0])],
        "unconcat_tokens": [torch.tensor([1, 2, 3])],
        "total_lengths": [3],
        "response_lengths": [2],
        "step_global_batch_size": 7,
    }

    scaled_loss, _ = tttd_loss(
        SimpleNamespace(use_rollout_logprobs=False),
        batch,
        logits,
        torch.mean,
    )

    # Slime's outer adapter divides by this dynamic value. The quotient is the
    # exact Tinker token sum (-2), independent of configured/sampled batch size.
    assert (scaled_loss / batch["step_global_batch_size"]).item() == pytest.approx(-2.0)


@pytest.mark.unit
def test_tttd_frozen_base_kl_executes_and_centers_masked_tokens(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from recipes.tttd.slime.worker import tttd_advantages

    core = ModuleType("megatron.core")
    core.mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        is_pipeline_last_stage=lambda: True,
        get_data_parallel_group=lambda: None,
    )
    megatron = ModuleType("megatron")
    megatron.core = core
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)

    rollout_data = {
        "advantages": [torch.tensor([1.0, 2.0]), torch.tensor([3.0])],
        "log_probs": [torch.tensor([-0.2, -0.5]), torch.tensor([-0.3])],
        "ref_log_probs": [torch.tensor([-0.4, -0.1]), torch.tensor([-0.2])],
        "loss_masks": [torch.tensor([1.0, 0.0]), torch.tensor([1.0])],
    }

    tttd_advantages(SimpleNamespace(kl_coef=0.1), rollout_data)

    # Masked differences are [0.2, -0.1], whose distributed mean is 0.05.
    assert rollout_data["advantages"][0].tolist() == pytest.approx([0.985, 2.0])
    assert rollout_data["advantages"][1].tolist() == pytest.approx([3.015])
    assert rollout_data["returns"][0].tolist() == pytest.approx([0.985, 2.0])
    assert rollout_data["tttd_base_logp_diff"][0].tolist() == pytest.approx([0.05, 0.05])


def test_tttd_objective_flags_a_batch_of_constant_groups() -> None:
    # The processor keeps one constant-reward group when every group is
    # constant; the objective reports that batch, whose advantages carry no
    # signal, through constant_groups_retained.
    from reef.train.slime_backend.objectives import resolve_objective
    from reef.train.types import JobData

    def sample(record_id: str, reward: float) -> TrajectorySample:
        return policy_trajectory(record_id, (5, 1), (1,), (-0.1,), reward)

    algorithm = resolve_objective("tttd", TTTD)
    constant = JobData(
        "b",
        tuple(
            replace(sample, group_id=str(index))
            for index, group in enumerate(((sample("a", 1.0), sample("b", 1.0), sample("c", 1.0)),))
            for sample in group
        ),
    )
    mixed = JobData(
        "b",
        tuple(
            replace(sample, group_id=str(index))
            for index, group in enumerate(((sample("a", 1.0), sample("b", 0.0), sample("c", 0.0)),))
            for sample in group
        ),
    )

    assert algorithm.prepare_job(constant, {}).metrics["constant_groups_retained"] == 1
    assert algorithm.prepare_job(mixed, {}).metrics["constant_groups_retained"] == 0
