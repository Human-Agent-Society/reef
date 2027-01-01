"""Slime's per-token loss divisor counts only the tokens with loss.

``docker/Dockerfile.reef`` applies ``docker/patch/slime_active_token_count.patch`` to Slime's
``slime/backends/megatron_utils/loss.py`` and ``slime/observability/train_metric_utils.py``. These tests read
a copy of the installed Slime with every patch of the image (the ``patched_slime`` fixture). They skip when Slime is
missing.

Both modules import packages that Reef's CI does not install (Megatron, wandb), so the tests run only the patched
statement and function.

Remove these tests with the patch when the Slime pin has a fix.
"""

from __future__ import annotations

import ast
import types
from itertools import product
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.property

LOSS = Path("slime/backends/megatron_utils/loss.py")
METRICS = Path("slime/observability/train_metric_utils.py")


def function_node(path: Path, name: str) -> ast.FunctionDef:
    return next(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_rows_without_a_token_with_loss_add_nothing_to_the_divisor(patched_slime):
    loss_function = function_node(patched_slime / LOSS, "loss_function")
    (statement,) = [
        node
        for node in loss_function.body
        if isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == ["num_tokens"]
    ]
    divisor = compile(ast.Expression(statement.value), str(LOSS), "eval")
    module = ast.Module([function_node(patched_slime / METRICS, "reduce_train_step_metrics")], type_ignores=[])
    namespace = {"dist": types.SimpleNamespace(all_reduce=lambda values, group: None)}
    exec(compile(module, str(METRICS), "exec"), namespace)
    removed = torch.zeros(4, dtype=torch.int)
    for mask in product((0, 1), repeat=4):
        batch = {"loss_masks": [removed, torch.tensor(mask), removed]}
        count = eval(divisor, {"torch": torch}, {"batch": batch})
        assert count == sum(mask)
        # Run the divisor from the loss through the patched reducer, including zero-loss steps.
        losses = [
            {"keys": ["pg_loss", "entropy"], "values": torch.tensor([count, 2 * count, 3 * count], dtype=torch.float)}
        ]
        reduced = namespace["reduce_train_step_metrics"](
            losses, calculate_per_token_loss=True, step_global_batch_size=3, cp_size=1, dp_with_cp_group=None
        )
        assert reduced == {"pg_loss": 2.0 if any(mask) else 0.0, "entropy": 3.0 if any(mask) else 0.0}
