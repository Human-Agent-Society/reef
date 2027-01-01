"""The token-native chat handler's serving fields (RFC #1097): a scenario's sampling values are defaults."""

from __future__ import annotations

import pytest

from reef.inference.engines.sglang.chat import SGLangInferenceHandler


def handler() -> SGLangInferenceHandler:
    return SGLangInferenceHandler(
        "http://unused", model_path="model", sampling_defaults={"temperature": 0.7, "max_new_tokens": 64}
    )


@pytest.mark.property
def test_the_client_then_the_scenario_then_the_handler_set_each_sampling_field():
    from itertools import product

    backend = handler()
    overrides = {"temperature": 0, "top_p": 0.9, "top_k": -1}
    explicit = {"temperature": 1.0, "top_p": 0.6, "top_k": 5}
    for enabled in product((True, False), repeat=len(overrides)):
        scenario = {field: overrides[field] for field, active in zip(overrides, enabled, strict=True) if active}
        config = backend.serving_config(scenario)
        assert config == {"temperature": 0.7, **scenario}
        for field, value in explicit.items():
            body = {"model": "m", "messages": [], **dict.fromkeys(overrides), field: value}
            before = dict(body)
            sent = backend.request_payload(body, serving_config={**config, "min_replicas": 1})
            assert sent == {**before, **config, field: value}
            assert body == before


@pytest.mark.property
@pytest.mark.parametrize(
    "override",
    [
        {"max_new_tokens": 128},
        {"min_p": 0.1},
        {"temperature": -0.1},
        {"temperature": True},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_k": 0},
        {"top_k": 2.0},
    ],
)
def test_another_field_or_value_is_refused(override):
    backend = handler()
    for baseline in ({}, {"temperature": 1.0, "top_p": 1.0, "top_k": 1}):
        valid = backend.serving_config(baseline)
        with pytest.raises(ValueError, match=next(iter(override))):
            backend.serving_config({**baseline, **override})
        assert backend.serving_config(baseline) == valid
