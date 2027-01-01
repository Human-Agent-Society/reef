"""Regression checks for OpenTelemetry alignment and Ray startup checks in ``docker/Dockerfile.reef``."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "docker/Dockerfile.reef"


def run_instructions(text: str) -> list[str]:
    """Return each logical ``RUN`` instruction in a Dockerfile with line continuations joined."""
    instructions: list[str] = []
    current: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            if current and not line:
                instructions.append(" ".join(current))
                current = []
            continue
        continued = line.endswith("\\")
        part = line[:-1].strip() if continued else line
        if not current:
            if not part.startswith("RUN "):
                continue
            current.append(part[4:].strip())
        else:
            current.append(part)
        if not continued:
            instructions.append(" ".join(current))
            current = []
    if current:
        instructions.append(" ".join(current))
    return instructions


# Fixes: 09284c0ea
@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(
    st.sets(
        st.sampled_from(
            [
                "opentelemetry-api",
                "opentelemetry-sdk",
                "opentelemetry-exporter-otlp",
                "opentelemetry-semantic-conventions",
                "other-opentelemetry-sdk",
                "ray",
            ]
        )
    ),
    st.integers(0, 7),
)
@example({"opentelemetry-api", "opentelemetry-sdk", "ray"}, 0)
@example({"other-opentelemetry-sdk"}, 2)
@example(set(), 0)
@example({"other-opentelemetry-sdk"}, 5)
@example(set(), 1)
@example(set(), 3)
@example(set(), 4)
@example(set(), 6)
@example(set(), 7)
def test_a_failed_install_or_probe_stops_the_cpu_build_at_that_command(packages, failure):
    """Run the build steps with pip, Python, Ray and cleanup recorded instead of changing the host."""
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    steps = run_instructions(DOCKERFILE.read_text())
    [install] = [s for s in steps if "pip install" in s and " -e ." in s]
    [help_step] = [s for s in steps if s == "reef serve --help > /dev/null"]
    [verify] = [s for s in steps if "ray.dashboard.agent" in s]
    assert steps.index(install) < steps.index(help_step) < steps.index(verify)
    assert "pip list --format=freeze" in install
    assert "opentelemetry-api==" not in install
    # Only awk needs a real executable. The other commands are shell functions, and PATH is empty.
    harness = r"""
    pip() {
        if [ "$1" = list ]; then printf '%s' "$FREEZE"
        elif [ "$1" = install ]; then trace "$PIP_CONSTRAINT|$*"
        fi
    }
    reef() { trace reef "$@" >&3; }
    exec 3>&1
    awk() { "$AWK" "$@"; }
    trace() {
        n=$((n+1))
        printf '%s\n' "$*"
        [ "$n" -ne "$FAIL" ]
    }
    python() { trace python "$@"; }
    ray() { trace ray "$@"; }
    rm() { trace cleanup "$@"; }
    n=0
    """
    with TemporaryDirectory() as directory:
        run = subprocess.run(
            ["/bin/sh", "-c", harness + " && ".join((install, help_step, verify))],
            cwd=directory,
            env={
                "PATH": directory,
                "AWK": shutil.which("awk"),
                "PIP_CONSTRAINT": "constraints.txt",
                "FREEZE": "".join(f"{name}==1.2.3\n" for name in sorted(packages)),
                "FAIL": str(failure),
            },
            text=True,
            capture_output=True,
        )
    telemetry = sorted(name for name in packages if name.startswith("opentelemetry-"))
    editable = ["install", "--no-cache-dir", *(["--upgrade"] if telemetry else []), "-e", ".", *telemetry]
    expected = [
        "|install --no-cache-dir --no-deps --group runtime",
        "constraints.txt|" + " ".join(editable),
        "reef serve --help",
        "python -c import ray.dashboard.agent, opentelemetry.sdk.metrics._internal.instrument",
        "ray start --head --num-cpus=1 --num-gpus=0 --disable-usage-stats",
        "ray stop",
        "cleanup -rf /tmp/ray",
    ]
    assert run.stdout.splitlines() == expected[: failure or len(expected)]
    assert (run.returncode == 0) == (failure == 0), run.stderr
