"""Configuration text preserves explicit values across serialization and YAML merges."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.config.loading import load_config
from reef.core.config import ConfigArgument
from reef.core.errors import DeployConfigError


@pytest.mark.unit
@given(number=st.floats(allow_nan=False, allow_infinity=False), text=st.text())
@example(number=1e-7, text="🐠")
def test_plugin_json_round_trip(number, text):
    plugin = {"module": "sample", "config": {"number": number, "text": text}}
    for kind, payload in (("plugin", plugin), ("plugins", [plugin]), ("object", plugin)):
        argument = ConfigArgument("sample", ("sample",), kind, False, None, "")
        parsed = argument.parse(json.dumps(payload))
        assert parsed == ((plugin,) if kind == "plugins" else plugin)


@pytest.mark.unit
@given(old=st.integers(), new=st.integers())
@example(old=1, new=2)
def test_yaml_merge_override_is_distinct_from_two_explicit_keys(old, new):
    with TemporaryDirectory() as root:
        path = Path(root) / "reef.yml"
        body = f"defaults: &defaults {{port: {old}}}\nreef:\n  <<: *defaults\n  port: {new}\n"
        path.write_text(body)
        assert load_config(path)["reef"] == {"port": new}
        path.write_text(body + "  port: 3\n")
        with pytest.raises(DeployConfigError, match=r"reef\.port .*lines 4 and 5"):
            load_config(path)


@pytest.mark.unit
@given(value=st.integers(), literal=st.integers())
def test_literal_merge_spelling_is_independent_of_a_merge_directive(value, literal):
    from reef.core.yaml_loading import load_yaml_document

    body = f'config:\n  <<: {{lr: {value}}}\n  "<<": {literal}\n'
    document, repeats = load_yaml_document(body)
    assert document == {"config": {"lr": value, "<<": literal}}
    assert not repeats
    assert load_yaml_document(body + '  "<<": 2\n')[1] == ["config.<< (lines 3 and 4)"]
