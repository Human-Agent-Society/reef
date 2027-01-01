"""The built-in ``tttd`` algorithm on Slime: its registration, its checks of Slime's arguments, and its worker
functions on CPU torch."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.trajectories import policy_trajectory

from reef.core.trajectory.rendering import rendered_job_data
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.entropic_advantages import adaptive_entropic_advantages
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling

#: The built-in name of the TTT-Discover algorithm on Slime: each job's objective, and the workers' loss family.
TTTD = "tttd"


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
    tttd = resolve_loss_family(TTTD)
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
    tttd = resolve_loss_family(TTTD)
    tttd.validate_specific_args(
        SimpleNamespace(compute_advantages_and_returns=True, kl_coef=0.2),
        "reef.recipe=tttd",
    )


@pytest.mark.unit
def test_tttd_custom_loss_uses_rollout_log_probs_without_clipping(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_loss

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
        "step_global_batch_size": 7,
    }

    loss, metrics = tttd_loss(
        SimpleNamespace(use_rollout_logprobs=False),
        batch,
        logits,
        torch.mean,
    )

    # Slime's outer adapter divides by the dynamic batch size, so the loss is multiplied by it. The quotient is
    # the token sum of Tinker's built-in importance_sampling primitive.
    assert loss.item() / 7 == pytest.approx(10.0)
    assert metrics["importance_ratio"].item() == pytest.approx(2.5)
    loss.backward()
    assert logits.grad is not None
    assert (logits.grad / 7).tolist() == pytest.approx([-2.0, 12.0])


@pytest.mark.unit
def test_tttd_frozen_base_kl_executes_and_centers_masked_tokens(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_advantages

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


@pytest.mark.parametrize(("rewards", "constant_groups"), [((1.0, 1.0, 1.0), 1), ((1.0, 0.0, 0.0), 0)])
def test_tttd_objective_flags_a_batch_of_constant_groups(rewards: tuple[float, ...], constant_groups: int) -> None:
    # The processor keeps one constant-reward group when every group is constant; the objective reports that
    # batch, whose advantages carry no signal, through constant_groups_retained.
    job = JobData(
        "b",
        tuple(
            replace(policy_trajectory(f"r{index}", (5, 1), (1,), (-0.1,), reward), group_id="g")
            for index, reward in enumerate(rewards)
        ),
    )
    assert resolve_objective(TTTD).prepare_job(job, {}).metrics["constant_groups_retained"] == constant_groups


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


@pytest.mark.unit
def test_slime_tttd_counts_multi_segment_attempts_once() -> None:
    attempts = (
        rendered_attempt("p0", 1.0, 3, group="pair"),
        rendered_attempt("p1", 0.0, 1, group="pair"),
        rendered_attempt("a", 1.0, 4, group="main"),
        rendered_attempt("b", 0.5, 1, group="main"),
        rendered_attempt("c", 0.0, 1, group="main"),
        rendered_attempt("d", 0.0, 1, group="main"),
    )
    data, left_out = rendered_job_data(JobData("tttd", attempts), CharTemplate(drop_history=True))
    assert left_out == ()
    expected, beta = adaptive_entropic_advantages([1.0, 0.5, 0.0, 0.0])
    wanted = (0.0, 0.0, 0.0, 0.0, *([expected[0]] * 4), *expected[1:])
    prepared = prepare_slime_job(data, TTTD, {}, StepScheduling(), step_size=16)
    assert prepared.payload is not None
    assert prepared.payload["advantages"] == pytest.approx(wanted)
    assert prepared.metrics["advantages"] == pytest.approx(wanted)
    assert prepared.metrics["adaptive_betas"] == pytest.approx((0.0, beta))
    assert prepared.metrics["small_groups"] == 1


@pytest.mark.unit
def test_slime_tttd_rejects_malformed_segments_and_mismatched_rewards() -> None:
    seg0 = replace(policy_trajectory("a", (5, 1), (1,), (-0.1,), 1.0), group_id="g").with_training(
        segment={"index": 0, "count": 2}
    )
    seg1_wrong_reward = replace(policy_trajectory("a", (5, 1), (1,), (-0.1,), 0.0), group_id="g").with_training(
        segment={"index": 1, "count": 2}
    )
    other = replace(policy_trajectory("b", (5, 1), (1,), (-0.1,), 0.0), group_id="g")
    third = replace(policy_trajectory("c", (5, 1), (1,), (-0.1,), 0.0), group_id="g")
    with pytest.raises(ValueError, match="share the same reward"):
        prepare_slime_job(
            JobData("bad-reward", (seg0, seg1_wrong_reward, other, third)), TTTD, {}, StepScheduling(), step_size=8
        )
    with pytest.raises(ValueError, match="expected segment 1 of 2"):
        prepare_slime_job(JobData("bad-run", (seg0, other, third)), TTTD, {}, StepScheduling(), step_size=8)
