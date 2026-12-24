from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

if importlib.util.find_spec("slime") is None:
    pytest.skip("requires the Slime runtime", allow_module_level=True)


def test_rollout_data_postprocess_callsite_is_stable() -> None:
    spec = importlib.util.find_spec("slime.backends.megatron_utils.actor")
    assert spec is not None and spec.origin is not None
    source = Path(spec.origin).read_text()
    assert "self.rollout_data_postprocess(self.args, rollout_id, rollout_data)" in source
