"""The binding and the tree produce a Harbor Terminus agent with exactly one model route."""

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reef_terminus.runner import agent_spec

from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

pytestmark = pytest.mark.property


# Fixes: fc24da379, 492df62aa
@settings(max_examples=22, deadline=None)
@given(
    st.sampled_from(["", "openai/", "anthropic/", "custom/"]),
    st.from_regex("[a-z][a-z0-9]{1,18}", fullmatch=True),
    st.integers(1, 100),
)
def test_terminus_forwards_the_served_model_through_the_proxy_for_every_model_prefix(prefix, slug, turns):
    adapter = get_adapter("terminus")
    binding = ModelBinding("http://up.invalid", prefix + slug, api_key="sample")
    overlay = binding.config_overlays(adapter)

    def tree(kwargs):
        return HarnessTree({"config/primary.json": json.dumps({"max_turns": turns, "llm_call_kwargs": kwargs})})

    tuning = {"top_k": turns, "extra_body": {"provider": {"sort": "price"}}}
    config = tree(tuning)
    render_tree(config, adapter)
    rendered = render_tree(config, adapter, overlay)
    spec = agent_spec("/run", rendered)
    assert spec["model_name"] == prefix + slug
    assert spec["kwargs"]["max_turns"] == turns
    assert spec["kwargs"]["llm_call_kwargs"] == tuning
    assert spec["kwargs"]["llm_kwargs"] == {"api_key": "sample", "custom_llm_provider": "litellm_proxy"}
    assert spec["kwargs"]["api_base"] == "http://up.invalid/v1"
    for overrides in ((), overlay):
        with pytest.raises(RenderError, match="Reef's model binding"):
            render_tree(tree({"extra_body": {"model": slug + "-other"}}), adapter, overrides)
