"""Exercise just the launchers' local setup, before any process starts serving."""

import stat
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example as regression
from hypothesis import given, settings
from hypothesis import strategies as st

RECIPES = Path(__file__).resolve().parents[2] / "recipes"


# Fixes: f555bf3a5, f4e9dd6a5, 8b5bfe063
@pytest.mark.property
@pytest.mark.parametrize(
    ("example", "variable"),
    [
        ("opd/examples/math", "OPD_RUN_DIR"),
        ("sdft/examples/skill_stream", "RUN_DIR"),
        ("sdpo/examples/sciknoweval", "SDPO_RUN_DIR"),
    ],
)
@settings(max_examples=6, deadline=None)
@given(mask=st.integers(0, 0o77), reuse=st.booleans())
@regression(mask=0, reuse=True)
@regression(mask=0o77, reuse=False)
def test_repeated_example_setup_preserves_private_run_files_across_umask_changes(example, variable, mask, reuse):
    lines = (RECIPES / example / "run.sh").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("(umask 077; mkdir") or line == 'REEF_TOKEN="$(')
    setup = "\n".join(lines[start : lines.index("export REEF_TOKEN") + 1])
    with TemporaryDirectory() as directory:
        run = Path(directory) / "run dir"
        token = run / "token"
        if reuse:
            run.mkdir(mode=0o700)
            token.write_text("fixture-only\n")
            token.chmod(0o600)
        for mode in (mask, mask ^ 0o77):
            script = (
                f'umask {mode:o}\n{setup}\n[[ -n "$REEF_TOKEN" && "$REEF_TOKEN" == "$(cat "$'
                + variable
                + '/token")" ]]'
            )
            subprocess.run(
                ["bash", "-euo", "pipefail", "-c", script], cwd=directory, env={variable: str(run)}, check=True
            )
            assert stat.S_IMODE(run.stat().st_mode) == 0o700
            assert stat.S_IMODE(token.stat().st_mode) == 0o600
            assert set(run.iterdir()) == {token}
            if mode == mask:
                created = token.read_bytes()
            else:
                assert token.read_bytes() == created
            if reuse:
                assert token.read_text() == "fixture-only\n"
