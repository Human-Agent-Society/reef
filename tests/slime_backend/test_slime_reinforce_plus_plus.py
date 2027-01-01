"""Run Slime's pinned REINFORCE++ dispatch on CPU with the Reef image patch."""

import ast
import importlib.util
import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def dispatch_returns(patched_slime, monkeypatch):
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
        "get_reinforce_plus_plus_returns": utility.get_reinforce_plus_plus_returns,
        "distributed_masked_whiten": distributed_masked_whiten,
    }
    exec(compile(ast.Module(body=[dispatch], type_ignores=[]), str(loss_path), "exec"), namespace)

    args = Namespace(
        advantage_estimator="reinforce_plus_plus",
        custom_advantage_function_path=None,
        gamma=1.0,
        kl_coef=0.0,
        normalize_advantages=True,
        use_opd=False,
        use_rollout_logprobs=False,
    )
    return namespace["compute_advantages_and_returns"], args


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
