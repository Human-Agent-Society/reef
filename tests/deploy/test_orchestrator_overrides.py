"""``reef serve`` refuses a malformed override with the usage status before it starts a process (issue #142)."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.cli import main


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        (["typo"], "typo"),
        (["-p"], "-p"),
        (["--=value"], "missing a name: '--=value'"),
        (["--"], "missing a name: '--'"),
        # A valid override after the malformed one does not hide it.
        (["typo", "--reef.port", "9000"], "typo"),
        (["--reef.port.foo", "1"], "path 'reef.port' is not a section"),
        (["--reef.tokens.foo", "1"], "path 'reef.tokens' is not a section"),
    ],
)
def test_a_malformed_override_exits_with_the_usage_status_and_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], arguments: list[str], named: str
) -> None:
    config_path = tmp_path / "reef.yaml"
    config_path.write_text("reef:\n  port: 8000\n  tokens: [secret]\n")
    with pytest.raises(SystemExit) as excinfo:
        main(["serve", "--config", str(config_path), *arguments])
    assert excinfo.value.code == 2
    assert named in capsys.readouterr().err
