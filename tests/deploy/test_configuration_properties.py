"""Configuration value resolution under environment and command line overrides."""

import os
from copy import deepcopy
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.config.layout import translate_layout
from reef.config.loading import interpolate_environment
from reef.config.parsing import service_config_from_mapping
from reef.core.errors import DeployConfigError
from reef.deploy import orchestrator


# Fixes: abb5c6573
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(section=st.sampled_from(["reef", "inference", "training"]), suffix=st.text("abc_-012", min_size=1, max_size=10))
def test_unknown_public_deployment_fields_are_rejected_with_their_spelling(section, suffix):
    """A typo cannot silently fall through to defaults or mutate the source mapping."""
    field = f"unrecognized-{suffix}"
    raw = {section: {field: 1}}
    with pytest.raises(DeployConfigError) as caught:
        translate_layout(raw)
    assert f"{section}.{field}" in str(caught.value)
    assert raw == {section: {field: 1}}
    with patch.dict(os.environ), pytest.raises(DeployConfigError) as cli:
        orchestrator.resolve_config({}, {f"{section}.{field}": "1"}, "serve.yaml")
    assert f"{section}.{field}" in str(cli.value)


# Fixes: abb5c6573, 1b1f90955
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    index=st.integers(0, 500),
    new=st.integers(2, 1000),
    file_key=st.sampled_from(["timeout_s", "timeout-s"]),
    separator=st.sampled_from(["_", "-"]),
)
def test_overrides_fold_only_declared_field_names(index, new, file_key, separator):
    """A flag written with the other spelling replaces one model setting, preserving similarly named siblings."""
    target = f"judge{separator}{index}"
    sibling = f"judge{'_' if separator == '-' else '-'}{index}"
    item = {"model": "m", "url": "http://u", file_key: 1}
    raw = {
        "inference": {"upstream-url": "http://localhost:8000", "models": {target: dict(item), sibling: dict(item)}},
        "harness": {
            "models": {target: dict(item)},
            "model-metadata": {target: {"context-window": 1, "reasoning": True}},
            "agent": {"timeout_s": 1},
            "state-dir": "a",
            "multimodal": {"api-key-env": "A"},
        },
        "observability": {"wandb": {"group-prefix": "a"}, "tracing": {"headers": {target: "a"}}},
        "reef": {"routing-deployment": {"sr-cpus": 1}},
    }
    original = deepcopy(raw)
    flag = "timeout-s" if file_key == "timeout_s" else "timeout_s"
    overrides = {
        f"inference.models.{target}.{flag}": str(new),
        f"harness.models.{target}.{flag}": str(new),
        f"harness.models.{sibling}.url": "http://v",
        f"harness.model_metadata.{target}.context_window": str(new),
        "harness.agent.timeout-s": str(new),
        "harness.state_dir": "b",
        "harness.multimodal.api_key_env": "B",
        "observability.wandb.group_prefix": "b",
        f"observability.tracing.headers.{sibling}": "b",
        "reef.routing-deployment.sr_cpus": "2",
    }
    with patch.dict(os.environ):
        resolved = orchestrator.resolve_config(raw, overrides, "serve.yaml").config
    settings = service_config_from_mapping(resolved)
    updated = {**item, file_key: new}
    assert settings.inference_models == {target: updated, sibling: item}
    assert settings.routing_deployment.sr_cpus == 2
    assert resolved["harness"] == {
        "models": {target: updated, sibling: {"url": "http://v"}},
        "model-metadata": {target: {"context-window": new, "reasoning": True}},
        "agent": {"timeout_s": new},
        "state-dir": "b",
        "multimodal": {"api-key-env": "B"},
    }
    assert resolved["observability"] == {
        "wandb": {"group-prefix": "b"},
        "tracing": {"headers": {target: "a", sibling: "b"}},
    }
    assert raw == original


# Fixes: 9bf526bf5
@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(
    values=st.lists(st.text(" \t", max_size=8) | st.text("0abcd123", min_size=1, max_size=8), min_size=1, max_size=6)
)
def test_required_environment_references_identify_each_missing_location_once(values):
    """Repeat each reference in its field. Whitespace-only values count as absent and populated fields stay intact."""
    env = {f"REEF_PROP_{index}": value for index, value in enumerate(values)}
    raw = {"items": [{"value": ("${" + name + ":?}") * 2} for name in env]}
    before = deepcopy(raw)
    with patch.dict(os.environ, env):
        if all(value.strip() for value in values):
            assert interpolate_environment(raw, "example.yaml") == {
                "items": [{"value": value * 2} for value in values]
            }
        else:
            with pytest.raises(DeployConfigError) as caught:
                interpolate_environment(raw, "example.yaml")
            for index, value in enumerate(values):
                assert str(caught.value).count(f"REEF_PROP_{index} (items[{index}].value)") == int(not value.strip())
    assert raw == before


@pytest.mark.property
@settings(deadline=None)
@given(st.one_of(st.integers(), st.dates(), st.booleans(), st.none(), st.floats(-1000, 1000, width=32)))
def test_yaml_section_names_must_be_strings(key):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    from reef.config.loading import load_config

    with TemporaryDirectory() as root:
        path = Path(root) / "stack.yaml"
        path.write_text(yaml.safe_dump({key: {}}), encoding="utf-8")
        with pytest.raises(DeployConfigError, match="section names"):
            translate_layout(load_config(path))
        path.write_text(yaml.safe_dump({str(key): {}}), encoding="utf-8")
        assert load_config(path) == {str(key): {}}
