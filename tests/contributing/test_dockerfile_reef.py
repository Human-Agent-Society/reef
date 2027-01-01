"""Regression checks for OpenTelemetry alignment and Ray startup checks in ``docker/Dockerfile.reef``."""

from __future__ import annotations

import re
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


@pytest.mark.unit
def test_editable_install_upgrades_installed_opentelemetry_packages() -> None:
    steps = run_instructions(DOCKERFILE.read_text(encoding="utf-8"))
    install_steps = [step for step in steps if "pip install --no-cache-dir" in step and " -e ." in step]
    assert len(install_steps) == 1, f"expected one editable Reef install step, found: {install_steps}"
    step = install_steps[0]

    assert "opentelemetry-api==" not in step
    capture = re.search(
        r"([A-Z_]+)=\$\(pip list --format=freeze \| awk -F'==' '/\^opentelemetry-[^']*/\{print \$1\}'\)",
        step,
    )
    assert capture is not None, f"missing installed opentelemetry-* package discovery in: {step}"
    pkg_var = capture.group(1)

    editable_cmds = [
        segment.strip()
        for segment in re.split(r"&&|;|\bthen\b|\belse\b|\bfi\b", step)
        if "pip install" in segment and "-e ." in segment
    ]
    assert editable_cmds, f"no pip install -e . command found in: {step}"
    for cmd in editable_cmds:
        assert "PIP_CONSTRAINT=" not in cmd, f"editable install must keep PIP_CONSTRAINT active: {cmd}"
    assert any("--upgrade" in cmd and f"${pkg_var}" in cmd for cmd in editable_cmds), (
        f"expected editable install to upgrade ${pkg_var} in lockstep: {editable_cmds}"
    )


@pytest.mark.unit
def test_build_verifies_ray_dashboard_agent_and_startup() -> None:
    steps = run_instructions(DOCKERFILE.read_text(encoding="utf-8"))
    help_indices = [idx for idx, step in enumerate(steps) if step == "reef serve --help > /dev/null"]
    assert len(help_indices) == 1, f"expected one reef serve --help check, found indices: {help_indices}"
    help_idx = help_indices[0]

    ray_indices = [
        idx for idx, step in enumerate(steps) if "ray.dashboard.agent" in step and "ray start --head" in step
    ]
    assert len(ray_indices) == 1, f"expected one Ray verification RUN step, found indices: {ray_indices}"
    assert ray_indices[0] > help_idx, "Ray verification must run after reef serve --help"

    step = steps[ray_indices[0]]
    assert "opentelemetry.sdk.metrics._internal.instrument" in step
    start = re.search(r"ray start --head --num-cpus=1 --num-gpus=0(?:\s+--[a-z-]+)*\s*&&", step)
    assert start is not None, f"missing single-node CPU-only ray start command in: {step}"
    stop_pos = step.find("&& ray stop", start.end() - 2)
    assert stop_pos != -1, f"ray stop must run after ray start in: {step}"
    cleanup_pos = step.find("&& rm -rf /tmp/ray", stop_pos)
    assert cleanup_pos != -1, f"rm -rf /tmp/ray must run after ray stop in: {step}"


# Fixes: 09284c0ea
@pytest.mark.unit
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
    st.integers(0, 4),
)
@example({"opentelemetry-api", "opentelemetry-sdk", "ray"}, 0)
@example({"other-opentelemetry-sdk"}, 2)
def test_telemetry_upgrade_and_ray_probe_follow_the_installed_packages_and_exit_status(packages, failure):
    """Run the build steps with pip, Python, Ray and cleanup recorded instead of changing the host."""
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    steps = run_instructions(DOCKERFILE.read_text())
    [install] = [s for s in steps if "pip install" in s and " -e ." in s]
    [verify] = [s for s in steps if "ray.dashboard.agent" in s]
    # pip is an executable stub so `PIP_CONSTRAINT=` stays scoped to one call in POSIX /bin/sh.
    # Only awk needs a real executable; the remaining commands are shell functions, and PATH holds only the stub.
    harness = r"""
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
        pip_stub = Path(directory) / "pip"
        pip_stub.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = list ]; then printf \'%s\' "$FREEZE"\n'
            'elif [ "$1" = install ]; then printf \'%s|%s\\n\' "$PIP_CONSTRAINT" "$*"\n'
            "fi\n"
        )
        pip_stub.chmod(0o755)
        run = subprocess.run(
            ["/bin/sh", "-c", harness + install + " && " + verify],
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
    runtime, editable, *observed = run.stdout.splitlines()
    assert runtime.startswith("|install ")
    constraints, command = editable.split("|")
    assert constraints == "constraints.txt"
    telemetry = sorted(name for name in packages if name.startswith("opentelemetry-"))
    assert command.split() == [
        "install",
        "--no-cache-dir",
        *(["--upgrade"] if telemetry else []),
        "-e",
        ".",
        *telemetry,
    ]
    expected = [
        "python -c import ray.dashboard.agent, opentelemetry.sdk.metrics._internal.instrument",
        "ray start --head --num-cpus=1 --num-gpus=0 --disable-usage-stats",
        "ray stop",
        "cleanup -rf /tmp/ray",
    ]
    assert observed == expected[: failure or len(expected)]
    assert (run.returncode == 0) == (failure == 0), run.stderr
