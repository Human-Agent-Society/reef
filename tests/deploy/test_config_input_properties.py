"""Configuration text preserves explicit values across serialization and YAML merges."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.loading import load_config
from reef.core.config import ConfigArgument
from reef.core.errors import DeployConfigError
from reef.core.yaml_loading import load_yaml_document


@pytest.mark.property
@given(number=st.floats(allow_nan=False, allow_infinity=False), text=st.text())
@example(number=1e-7, text="🐠")
def test_plugin_values_survive_cli_parsing_and_reserialization_in_both_unicode_encodings(number, text):
    plugin = {"module": "sample", "config": {"number": number, "text": text}}
    for kind, payload in (("plugin", plugin), ("plugins", [plugin]), ("object", plugin)):
        argument = ConfigArgument("sample", ("sample",), kind, False, None, "")
        parser = argparse.ArgumentParser()
        argument.add_to(parser)
        serialized = json.dumps(payload)
        parsed = parser.parse_args(["--sample", serialized]).sample
        assert parsed == ((plugin,) if kind == "plugins" else plugin)
        assert argument.parse(json.dumps(parsed, ensure_ascii=False)) == parsed
        assert json.dumps(parsed) == serialized


@pytest.mark.property
@settings(deadline=None)
@given(st.integers(), st.integers(), st.integers())
@example(1, 2, 3)
def test_merges_distinguish_inherited_keys_and_literal_spellings_and_recover_after_a_duplicate(old, new, literal):
    with TemporaryDirectory() as root:
        path = Path(root) / "reef.yml"
        body = f"defaults: &defaults {{port: {old}}}\nreef:\n  <<: *defaults\n  port: {new}\n"
        path.write_text(body)
        assert load_config(path)["reef"] == {"port": new}
        path.write_text(body + "  port: 3\n")
        with pytest.raises(DeployConfigError, match=r"reef\.port .*lines 4 and 5"):
            load_config(path)
        # Reuse the path with a literal key that has the same spelling as a YAML merge.
        body = f'config:\n  <<: {{lr: {old}}}\n  "<<": {literal}\n'
        document, repeats = load_yaml_document(body)
        assert not repeats and document == {"config": {"lr": old, "<<": literal}}
        path.write_text(body)
        assert load_config(path) == document
        duplicate = body + '  "<<": 2\n'
        assert load_yaml_document(duplicate)[1] == ["config.<< (lines 3 and 4)"]
        path.write_text(duplicate)
        with pytest.raises(DeployConfigError, match=r"config\.<< .*lines 3 and 4"):
            load_config(path)
        path.write_text(body + f"  lr: {new}\n")
        assert load_config(path) == {"config": {"lr": new, "<<": literal}}
