"""Run Slime's pinned REINFORCE++ dispatch on CPU with the Reef image patch."""

import ast
import importlib.util
import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from reef.train.slime_backend.rollout_state import RolloutFields, SampleFields, apply_rollout

torch = pytest.importorskip("torch")


def slime_dispatch(patched_slime, monkeypatch):
    from slime.utils.distributed_utils import distributed_masked_whiten

    # Supply single-rank Megatron state and keep Slime's return and whitening math.
    mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda: True,
        get_context_parallel_world_size=lambda: 1,
        get_data_parallel_group=lambda *, with_context_parallel: None,
    )
    megatron_core = ModuleType("megatron.core")
    megatron_core.mpu = mpu
    monkeypatch.setitem(sys.modules, "megatron.core", megatron_core)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, *, group: None)

    utility_path = patched_slime / "slime/utils/ppo_utils.py"
    spec = importlib.util.spec_from_file_location("slime_ppo_utils", utility_path)
    utility = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utility)
    # The rest of the loss module imports the GPU training stack.
    loss_path = patched_slime / "slime/backends/megatron_utils/loss.py"
    tree = ast.parse(loss_path.read_text())
    dispatch = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "compute_advantages_and_returns"
    )
    namespace = {
        "Namespace": Namespace,
        "RolloutBatch": dict,
        "torch": torch,
        "mpu": mpu,
        "compute_approx_kl": utility.compute_approx_kl,
        "get_grpo_returns": utility.get_grpo_returns,
        "get_reinforce_plus_plus_returns": utility.get_reinforce_plus_plus_returns,
        "get_reinforce_plus_plus_baseline_advantages": utility.get_reinforce_plus_plus_baseline_advantages,
        "distributed_masked_whiten": distributed_masked_whiten,
    }
    exec(compile(ast.Module(body=[dispatch], type_ignores=[]), str(loss_path), "exec"), namespace)

    return namespace["compute_advantages_and_returns"], utility, mpu


@pytest.mark.integration
def test_only_harbor_jobs_enable_action_discount(patched_slime, monkeypatch, without_torch_compile):
    from reef.train.slime_backend import arguments
    from reef.train.slime_backend.objectives.native import SlimeNativeAlgorithm
    from reef.train.slime_backend.parameters import SlimeJobParameters
    from reef.train.slime_backend.settings import SlimeSettings

    monkeypatch.setattr(
        arguments,
        "prepare_slime_arguments",
        lambda flags, *, execution: (Namespace(rollout_function_path=None, rollout_num_gpus=0), None),
    )
    monkeypatch.setattr(arguments, "loss_family_arguments", lambda args, family, flags: (args, None))
    deployment = SlimeSettings((), {}, "auto", "test")
    dispatch, utility, _ = slime_dispatch(patched_slime, monkeypatch)
    for inputs in ({"harbor": {}}, {"dataset": {"path": "/prompts.jsonl"}}, {"harbor": {}}):
        parameters = SlimeJobParameters.from_parameters(
            {"objective": "slime_dataset", "options": {"gamma": 0.99}, **inputs}
        )
        args, _, _ = arguments.job_slime_arguments(deployment, SlimeNativeAlgorithm(), parameters)
        assert args.reef_harbor_task == ("harbor" in inputs)
        returns, _, _ = policy_step(dispatch, utility, 3, 0.99, harbor=args.reef_harbor_task)
        assert returns[0].item() == pytest.approx(0.99 if "harbor" in inputs else 0.99**4)


@pytest.fixture
def dispatch_returns(patched_slime, monkeypatch):
    dispatch, _, _ = slime_dispatch(patched_slime, monkeypatch)
    args = Namespace(
        advantage_estimator="reinforce_plus_plus",
        custom_advantage_function_path=None,
        gamma=1.0,
        kl_coef=0.0,
        normalize_advantages=True,
        use_opd=False,
        use_rollout_logprobs=False,
    )
    return dispatch, args


@pytest.mark.integration
def test_masked_replies_leave_whitening_unchanged_under_permutation_and_reward_shifts(dispatch_returns):
    compute, args = dispatch_returns
    for scores in ([1.0, 0.0], [1.0, -3.0, 2.0, -7.0], [-2.0, -2.0, 1.0]):
        observed = torch.tensor(scores)
        expected = (observed - observed.mean()) / observed.std()
        for place in range(len(scores) + 1):
            for hidden, shift in ((9.0, 0.0), (-10000.0, 3.0)):
                active = [1] * len(scores)
                active.insert(place, 0)
                rewards = [s + shift for s in scores]
                rewards.insert(place, hidden)
                batch = {
                    "rewards": rewards,
                    "response_lengths": [1] * len(active),
                    "total_lengths": [2] * len(active),
                    "log_probs": [torch.zeros(1) for _ in active],
                    "loss_masks": [torch.tensor([x]) for x in active],
                }
                compute(args, batch)
                weights = torch.tensor(active, dtype=torch.bool)
                values = torch.cat(batch["returns"])
                advantages = torch.cat(batch["advantages"])
                assert values[place] == advantages[place] == 0
                torch.testing.assert_close(values[weights], observed + shift)
                torch.testing.assert_close(advantages[weights], expected)
                assert torch.cat(batch["loss_masks"]).tolist() == active


@pytest.mark.integration
@pytest.mark.parametrize("estimator", ["grpo", "gspo", "cispo", "reinforce_plus_plus", "reinforce_plus_plus_baseline"])
def test_a_job_may_set_kl_coef_exactly_when_slimes_estimator_reads_it(dispatch_returns, estimator):
    from reef.train.slime_backend.objectives.native import SlimeNativeAlgorithm

    compute, args = dispatch_returns
    vars(args).update(advantage_estimator=estimator, normalize_advantages=False, kl_loss_type="k1")
    advantages = {}
    for args.kl_coef in (0.0, 0.5):
        batch = {
            "rewards": [1.0],
            "response_lengths": [2],
            "total_lengths": [3],
            "log_probs": [torch.tensor([-0.5, -1.0])],
            "ref_log_probs": [torch.tensor([-2.0, -3.0])],
            "loss_masks": [torch.ones(2, dtype=torch.long)],
        }
        compute(args, batch)
        advantages[args.kl_coef] = batch["advantages"][0]
    is_read = not torch.equal(advantages[0.0], advantages[0.5])
    assert is_read == ("kl-coef" in SlimeNativeAlgorithm().trained_loss_terms(args))


def policy_step(dispatch, utility, gap, gamma, *, harbor):
    """Two scored two-action trials and a removed trial. Only the first observation length varies."""
    args = Namespace(
        advantage_estimator="reinforce_plus_plus",
        custom_advantage_function_path=None,
        gamma=gamma,
        reef_harbor_task=harbor,
        kl_coef=0.0,
        normalize_advantages=True,
        use_opd=False,
        use_rollout_logprobs=False,
    )
    masks = [torch.tensor([1, *([0] * gap), 1, 0]), torch.tensor([1, 1]), torch.tensor([0, 0])]
    batch = {
        "rewards": [1.0, 0.95, 9.0],
        "response_lengths": [len(mask) for mask in masks],
        "total_lengths": [2 + len(mask) for mask in masks],
        "log_probs": [torch.zeros(len(mask)) for mask in masks],
        "loss_masks": masks,
    }
    dispatch(args, batch)
    active = torch.cat(masks).bool()
    advantages = torch.cat(batch["advantages"])
    assert not advantages[~active].any()
    logits = torch.zeros(len(active), requires_grad=True)
    policy = torch.nn.functional.logsigmoid(logits)
    loss, _ = utility.compute_policy_loss(policy.detach() - policy, advantages, 0.2, 0.2)
    loss[active].sum().backward()
    assert not logits.grad[~active].any()
    return torch.cat(batch["returns"])[active], advantages[active], logits.grad[active]


@pytest.mark.property
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    masks=st.lists(st.lists(st.integers(0, 1), min_size=1, max_size=6).filter(any), min_size=1, max_size=4),
    gamma=st.sampled_from([0.0, 0.5, 0.99, 1.0]),
)
@example(masks=[[1, 1], [0, 1], [1, 1, 0]], gamma=0.5)
def test_a_split_rollout_has_the_returns_of_one_row(dispatch_returns, without_torch_compile, masks, gamma):
    types = pytest.importorskip("slime.utils.types", reason="requires the Slime runtime")
    compute, defaults = dispatch_returns
    args = Namespace(**{**vars(defaults), "gamma": gamma, "reef_harbor_task": True, "normalize_advantages": False})

    def returns(rows):
        fields = RolloutFields(
            tuple(
                SampleFields((1, *row), len(row), tuple(row), (0.0,) * len(row), 2.0, "completed", False)
                for row in rows
            )
        )
        samples = apply_rollout(types.Sample(index=0, metadata={}), fields, action_discount=gamma)
        assert all(sample.metadata.get("raw_reward", sample.reward) == 2.0 for sample in samples)
        batch = {
            "rewards": [sample.reward for sample in samples],
            "response_lengths": [sample.response_length for sample in samples],
            "total_lengths": [len(sample.tokens) for sample in samples],
            "log_probs": [torch.zeros(sample.response_length) for sample in samples],
            "loss_masks": [torch.tensor(sample.loss_mask) for sample in samples],
        }
        compute(args, batch)
        active = torch.cat(batch["loss_masks"]).bool()
        return torch.cat(batch["returns"])[active]

    torch.testing.assert_close(returns(masks), returns([[value for mask in masks for value in mask]]))


@pytest.mark.property
@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.99, 1.0])
def test_harbor_observation_length_cannot_change_active_returns_or_policy_gradients(
    patched_slime, monkeypatch, without_torch_compile, gamma
):
    dispatch, utility, _ = slime_dispatch(patched_slime, monkeypatch)
    short = policy_step(dispatch, utility, 0, gamma, harbor=True)
    torch.testing.assert_close(short[0], torch.tensor([gamma, 1.0, gamma * 0.95, 0.95]))
    assert short[2].abs().sum() > 0
    for gap in (1, 8, 128):
        long = policy_step(dispatch, utility, gap, gamma, harbor=True)
        torch.testing.assert_close(long[0], short[0])
        # A different reduction order in float32 whitening amplifies roundoff for nearly equal returns.
        for actual, expected in zip(long[1:], short[1:], strict=True):
            if gap == 128:
                torch.testing.assert_close(actual, expected)
            else:
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-6)
    ordinary = policy_step(dispatch, utility, 128, gamma, harbor=False)
    assert ordinary[0][0].item() == pytest.approx(gamma**129, abs=1e-6)
    if gamma == 1.0:
        for actual, expected in zip(ordinary, short, strict=True):
            torch.testing.assert_close(actual, expected)


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(
    mask=st.lists(st.integers(0, 1), min_size=1, max_size=40),
    gamma=st.sampled_from([0.0, 0.5, 0.99, 1.0]),
)
@example(mask=[0, 0], gamma=0.99)
@example(mask=[0, 1, 0, 0, 1, 1, 0], gamma=0.5)
def test_action_discount_includes_only_active_kl_and_one_terminal_reward(patched_slime, mask, gamma):
    with pytest.MonkeyPatch.context() as patch:
        _, utility, _ = slime_dispatch(patched_slime, patch)
        kl = torch.arange(1, len(mask) + 1, dtype=torch.float32) / 10
        (returns,) = utility.get_reinforce_plus_plus_returns(
            torch.tensor([2.0]),
            [kl],
            [torch.tensor(mask)],
            [len(mask)],
            [len(mask) + 1],
            0.1,
            gamma,
            discount_actions=True,
        )
        expected = torch.zeros_like(kl)
        remaining = None
        for index in reversed(range(len(mask))):
            if mask[index]:
                remaining = (2.0 if remaining is None else gamma * remaining) - 0.1 * kl[index]
                expected[index] = remaining
        assert not returns[torch.tensor(mask) == 0].any()
        torch.testing.assert_close(returns, expected)
        noisy = kl.masked_fill(torch.tensor(mask) == 0, 10000.0)
        (perturbed,) = utility.get_reinforce_plus_plus_returns(
            torch.tensor([2.0]),
            [noisy],
            [torch.tensor(mask)],
            [len(mask)],
            [len(mask) + 1],
            0.1,
            gamma,
            discount_actions=True,
        )
        torch.testing.assert_close(perturbed, returns)


@pytest.mark.property
@pytest.mark.parametrize("pattern", [[0, 1, 0, 1, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0, 0, 1], [1] * 8])
def test_harbor_discount_restores_response_positions_before_context_slicing(patched_slime, monkeypatch, pattern):
    _, utility, mpu = slime_dispatch(patched_slime, monkeypatch)
    path = patched_slime / "slime/backends/megatron_utils/cp_utils.py"
    spec = importlib.util.spec_from_file_location("slime.backends.megatron_utils.cp_utils", path)
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    monkeypatch.setitem(sys.modules, spec.name, cp)
    mask = torch.tensor(pattern)
    kl = torch.arange(8, dtype=torch.float32)
    (full,) = utility.get_reinforce_plus_plus_returns(
        torch.tensor([2.0]), [kl], [mask], [8], [11], 0.1, 0.99, discount_actions=True
    )
    mpu.get_context_parallel_world_size = lambda: 2

    def gather(chunk, total, response):
        torch.testing.assert_close(chunk, cp.slice_log_prob_with_cp(kl, total, response))
        return kl

    monkeypatch.setattr(cp, "all_gather_with_cp", gather)
    for rank in (0, 1):
        mpu.get_context_parallel_rank = lambda rank=rank: rank
        local = cp.slice_log_prob_with_cp(kl, 11, 8)
        (sliced,) = utility.get_reinforce_plus_plus_returns(
            torch.tensor([2.0]), [local], [mask], [8], [11], 0.1, 0.99, discount_actions=True
        )
        torch.testing.assert_close(sliced, cp.slice_log_prob_with_cp(full, 11, 8))
