"""Check the pinned Slime policy loss with mismatch diagnostics, IcePop, and a TIS function that rejects tokens."""

import ast
import math
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def policy_functions(patched_slime):
    from slime.utils.ppo_utils import compute_policy_loss, get_pg_loss_type, importance_weights

    source = patched_slime / "slime/backends/megatron_utils"
    target = source / "loss.py"

    def score(logits, **kwargs):
        return None, {"log_probs": [logits.log_softmax(-1)[:, 0]], "entropy": [logits.new_zeros(2)]}

    namespace = {
        "torch": torch,
        "Namespace": Namespace,
        "RolloutBatch": dict,
        "Callable": Callable,
        "Any": Any,
        "mpu": SimpleNamespace(get_context_parallel_world_size=lambda: 1),
        "get_log_probs_and_entropy": score,
        "_maybe_capture_log_probs": lambda batch, log_probs: None,
        "get_rollout_top_p_logprob_kwargs": lambda args, batch: {},
        "compute_policy_loss": compute_policy_loss.__wrapped__,
        "get_pg_loss_type": get_pg_loss_type,
        "importance_weights": importance_weights,
    }
    namespace["load_function"] = lambda path: namespace[path]
    # Execute the native policy loss, IcePop, and mask reducer without GPU imports.
    for path, names in (
        (source / "cp_utils.py", {"get_sum_of_sample_mean"}),
        (target, {"icepop_function", "policy_loss_function"}),
    ):
        definitions = [
            node
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)

    def reject_every_token(pg_loss, loss_masks, **kwargs):
        # A TIS function that rejects tokens through the masks, which a custom reducer then reads.
        metrics = {"tis": torch.full_like(pg_loss, 4.0), "tis_clipfrac": torch.ones_like(pg_loss)}
        return pg_loss, [torch.zeros_like(mask) for mask in loss_masks], metrics

    def reduce_with_masks(total_lengths, response_lengths, loss_masks, calculate_per_token_loss):
        return namespace["get_sum_of_sample_mean"](total_lengths, response_lengths, loss_masks)

    namespace.update(reject_every_token=reject_every_token, reduce_with_masks=reduce_with_masks)
    return namespace


# Fixes: 0c0a9aff7, db334c2a9
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    gap=st.floats(min_value=0.0, max_value=3.0),
    active=st.sampled_from([[1, 0], [0, 1], [1, 1]]),
    advantage=st.integers(-4, 4),
)
@example(gap=math.log(4), active=[1, 0], advantage=1)
@example(gap=1e-6, active=[1, 0], advantage=1)
def test_mismatch_metrics_keep_the_policy_gradient_without_tis(policy_functions, gap, active, advantage):
    """The reported gap is a measurement with no fixed tolerance. Diagnostics do not change the update."""
    readme = (Path(__file__).resolve().parents[2] / "docker/README.md").read_text()
    assert "train/train_rollout_logprob_abs_diff" in readme
    explanation = readme.split("train/train_rollout_logprob_abs_diff", 1)[1].split("\n\n", 1)[0]
    assert "1e-5" not in explanation.lower()

    namespace = policy_functions
    cases = [
        (tis_function, reducer_path, diagnostics, use_tis)
        for tis_function, reducer_path in (("icepop_function", None), ("reject_every_token", "reduce_with_masks"))
        for diagnostics, use_tis in ((False, False), (True, False), (False, True), (True, True))
    ]
    for tis_function, reducer_path, diagnostics, use_tis in cases:
        if use_tis and gap < 1.0:
            continue  # Compare rejection only well above the IcePop ratio of 2.
        args = Namespace(
            advantage_estimator="grpo",
            use_rollout_logprobs=False,
            use_opsm=False,
            eps_clip=0.2,
            eps_clip_high=0.2,
            eps_clip_c=None,
            get_mismatch_metrics=diagnostics,
            use_tis=use_tis,
            use_kl_loss=False,
            custom_tis_function_path=tis_function,
            custom_pg_loss_reducer_function_path=reducer_path,
            calculate_per_token_loss=False,
            entropy_coef=0.0,
            tis_clip_low=0.5,
            tis_clip=2.0,
        )
        batch = {
            "advantages": [torch.full((2,), float(advantage))],
            "log_probs": [torch.full((2,), -torch.log(torch.tensor(2.0)))],
            "rollout_log_probs": [torch.full((2,), -math.log(2.0) - gap)],
            "response_lengths": [2],
            "total_lengths": [3],
            "unconcat_tokens": [torch.tensor([0, 0, 0])],
            "loss_masks": [torch.tensor(active)],
            "rollout_mask_sums": [torch.tensor(sum(active))],
        }
        logits = torch.zeros((2, 2), requires_grad=True)
        reducer = namespace["get_sum_of_sample_mean"]([3], [2], batch["loss_masks"])
        loss, metrics = namespace["policy_loss_function"](args, batch, logits, reducer)
        loss.backward()

        expected_gradient = (
            torch.zeros((2, 2))
            if use_tis
            else advantage * torch.tensor(active)[:, None] * torch.tensor([-0.5, 0.5]) / sum(active)
        )
        torch.testing.assert_close(logits.grad, expected_gradient)
        assert loss.item() == pytest.approx(0 if use_tis else -advantage)
        assert batch["loss_masks"][0].tolist() == active
        if not use_tis:
            assert metrics["train_rollout_logprob_abs_diff"].item() == pytest.approx(gap, abs=2e-7)
        if diagnostics or use_tis:
            assert metrics["tis"].item() == pytest.approx(math.exp(gap) if tis_function == "icepop_function" else 4)
            if gap >= 1.0:
                assert metrics["tis_clipfrac"].item() == pytest.approx(1)
