"""The deployment's multimodal gateway (``harness.multimodal``): its keys, its address, and the key of a job."""

from __future__ import annotations

import pytest

from reef.train.harness_backend.multimodal import MultimodalSettings

OPENROUTER = "https://openrouter.ai/api"


@pytest.mark.property
def test_the_settings_read_the_preset_the_address_and_the_key() -> None:
    settings = MultimodalSettings.from_config({"api-key": " sk-or "}, {})
    assert (settings.preset.name, settings.base_url, settings.api_key) == ("openrouter", OPENROUTER, "sk-or")
    assert "sk-or" not in repr(settings)
    compatible = {"preset": "openai-compatible", "url": "http://gw.example:4000/", "api_key_env": "MM_KEY"}
    settings = MultimodalSettings.from_config(compatible, {"MM_KEY": " sk-env "})
    assert (settings.preset.name, settings.base_url, settings.api_key) == (
        "openai-compatible",
        "http://gw.example:4000",
        "sk-env",
    )
    # A literal key goes before the variable, which then needs no value; an empty literal is no key.
    assert MultimodalSettings.from_config({"api-key": "sk-lit", "api-key-env": "MM_KEY"}, {}).api_key == "sk-lit"
    for key in ("api_key", "api-key"):
        for variable in ("api_key_env", "api-key-env"):
            for literal in ("", "sk-lit"):
                parsed = MultimodalSettings.from_config({key: literal, variable: "MM_KEY"}, {"MM_KEY": "sk-env"})
                assert parsed.api_key == (literal or "sk-env")
                assert "sk-env" not in repr(parsed) and "sk-lit" not in repr(parsed)


@pytest.mark.integration
def test_without_a_key_the_served_models_key_applies_at_the_same_address_only() -> None:
    keyless = MultimodalSettings.from_config({"api-key": ""}, {})
    provider = keyless.provider(f"{OPENROUTER}/", "sk-upstream")
    assert provider is not None and provider.api_key == "sk-upstream"
    assert keyless.provider("http://127.0.0.1:11434", "ollama") is None
    assert keyless.provider(OPENROUTER, None) is None and keyless.provider(None, None) is None
    own = MultimodalSettings.from_config({"api-key": "sk-own"}, {}).provider(OPENROUTER, "sk-upstream")
    assert own is not None and own.api_key == "sk-own"


@pytest.mark.property
@pytest.mark.parametrize(
    ("section", "message"),
    [
        ("openrouter", "harness.multimodal must be an object"),
        ({"key": "x"}, "harness.multimodal does not take key"),
        ({"api-key": "x", "api_key": "x"}, "harness.multimodal names api-key twice"),
        ({"api-key": 3}, "harness.multimodal.api-key must be a string"),
        ({"preset": "nope"}, "harness.multimodal.preset must be one of openai-compatible, openrouter, not 'nope'"),
        ({"preset": "openai-compatible"}, "harness.multimodal.url is required with the preset openai-compatible"),
        *(
            ({"url": url}, "harness.multimodal.url must be an absolute http or https URL")
            for url in (
                "gw.example",
                "ftp://gw.example",
                "https://",
                "https://u:p@gw.example",
                "https://gw.example?x=1",
                "https://gw.example:port",
                "https://[gw",
            )
        ),
        ({"url": "https://gw.example/v1/"}, "harness.multimodal.url is the gateway's address without /v1"),
        ({"api-key-env": " "}, "harness.multimodal.api-key-env must name an environment variable"),
        ({"api-key-env": "MM_KEY"}, "harness.multimodal.api-key-env names MM_KEY, which has no value"),
    ],
)
def test_a_wrong_section_is_refused_and_the_error_names_the_setting(section: object, message: str) -> None:
    with pytest.raises(ValueError) as refused:
        MultimodalSettings.from_config(section, {"MM_KEY": " "})
    assert str(refused.value).startswith(message)
